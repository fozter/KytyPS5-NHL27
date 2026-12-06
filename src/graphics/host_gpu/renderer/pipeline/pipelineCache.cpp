#include "graphics/guest_gpu/stageStats.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/pageWriteSeq.h"

#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/experiments.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/runtimeFlags.h"
#include "common/threads.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/frameBreakdown.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/pipeline/blendMapping.h"
#include "graphics/host_gpu/renderer/pipeline/resourceMemo.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineRecord.h"
#include "graphics/host_gpu/renderer/pipeline/programStore.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/backend/spirv/spirvHalfLanes.h"
#include "graphics/shader/recompiler/Tessellation.h"
#include "graphics/shader/recompiler/ir/Serialize.h"
#include "graphics/shader/shaderCompiler.h"
#include "kernel/memory.h"
#include "kytyGitVersion.h"
#include "loader/systemContent.h"

#include <xmmintrin.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cctype>
#include <condition_variable>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fmt/format.h>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <spirv-tools/libspirv.hpp>
#include <string_view>
#include <unordered_set>
#include <ranges>
#include <utility>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics {

namespace {

constexpr auto DriverCacheSaveInterval = std::chrono::minutes {1};

uint8_t RemapSourceAlphaFactor(uint8_t factor) {
	switch (static_cast<Prospero::BlendFactor>(factor)) {
		case Prospero::BlendFactor::kSrcAlpha:
			return static_cast<uint8_t>(Prospero::BlendFactor::kSrc1Alpha);
		case Prospero::BlendFactor::kOneMinusSrcAlpha:
			return static_cast<uint8_t>(Prospero::BlendFactor::kOneMinusSrc1Alpha);
		default: return factor;
	}
}

vk::PolygonMode ResolvePolygonMode(const HW::ModeControl& mode, bool cull_front, bool cull_back) {
	// PA_SU_SC_MODE_CNTL.POLY_MODE disables both per-face modes when it is zero.
	if (mode.poly_mode == 0) {
		return vk::PolygonMode::eFill;
	}
	EXIT_NOT_IMPLEMENTED(mode.poly_mode != 1);
	if (cull_front && cull_back) {
		return vk::PolygonMode::eFill;
	}
	if (!cull_front && !cull_back && mode.polymode_front_ptype != mode.polymode_back_ptype) {
		EXIT("Pipeline: different polygon modes for two visible faces are unsupported\n");
	}
	// Vulkan has one polygon mode. A culled face does not constrain that mode.
	const auto polygon_mode = cull_front ? mode.polymode_back_ptype : mode.polymode_front_ptype;
	switch (polygon_mode) {
		case 0: return vk::PolygonMode::ePoint;
		case 1: return vk::PolygonMode::eLine;
		case 2: return vk::PolygonMode::eFill;
		default: EXIT("Pipeline: invalid polygon mode %u\n", polygon_mode);
	}
}

std::string DriverCacheSignature(const vk::PhysicalDeviceProperties& properties) {
	constexpr char hex[] = "0123456789abcdef";
	std::string    uuid(VK_UUID_SIZE * 2, '0');
	for (size_t i = 0; i < VK_UUID_SIZE; i++) {
		uuid[i * 2]     = hex[properties.pipelineCacheUUID[i] >> 4u];
		uuid[i * 2 + 1] = hex[properties.pipelineCacheUUID[i] & 0xfu];
	}
	// The driver validates the data by pipelineCacheUUID and looks pipelines up by content, so
	// data from another emulator build is safe to reuse.
	return fmt::format("KytyPC2:{:08x}:{:08x}:{:08x}:{}\n", properties.vendorID,
	                   properties.deviceID, properties.driverVersion, uuid);
}

std::string PipelineCacheTitleId() {
	std::string title_id;
	if ((!Loader::SystemContentParamSfoGetString("TITLE_ID", &title_id) || title_id.empty()) &&
	    (!Loader::SystemContentParamSfoGetString("CONTENT_ID", &title_id) || title_id.empty())) {
		return {};
	}
	if (!std::ranges::all_of(title_id, [](unsigned char c) {
		    return std::isalnum(c) != 0 || c == '-' || c == '_';
	    })) {
		return {};
	}
	return title_id;
}

template <typename... Args>
void PipelineCacheLog(fmt::format_string<Args...> format, Args&&... args) {
	auto message = fmt::format(format, std::forward<Args>(args)...);
	message += '\n';
	Log::WriteToConsoleAndLog(message);
}

// NHL27SRTREADCB (KYTY_PERF_STATS): calls, words and time of the shader resource-table read
// callbacks (strict = ReadShaderGuestMemory, ordinary = ReadShaderOrdinaryBacking), every 5 s.
// Compare with NHL27MATERIALIZE flat= to see how much of the table refresh is memory reads.
struct ShaderReadProbe {
	std::atomic<uint64_t> calls[2] {};
	std::atomic<uint64_t> words[2] {};
	std::atomic<uint64_t> ns[2] {};
	std::atomic<int64_t>  last_print_ms {0};
};
ShaderReadProbe g_shader_read_probe;

struct ShaderReadTimer {
	int                                   kind;
	size_t                                count;
	bool                                  active = FrameBreakdown::Enabled();
	std::chrono::steady_clock::time_point start {};
	ShaderReadTimer(int k, size_t n): kind(k), count(n) {
		if (active) start = std::chrono::steady_clock::now();
	}
	~ShaderReadTimer() {
		if (!active) return;
		const auto now = std::chrono::steady_clock::now();
		auto&      p   = g_shader_read_probe;
		p.calls[kind].fetch_add(1, std::memory_order_relaxed);
		p.words[kind].fetch_add(count, std::memory_order_relaxed);
		p.ns[kind].fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now - start).count()),
		                     std::memory_order_relaxed);
		if ((p.calls[kind].load(std::memory_order_relaxed) & 4095u) != 0) return;
		const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
		const auto last   = p.last_print_ms.load(std::memory_order_relaxed);
		if (last == 0) {
			p.last_print_ms.store(now_ms, std::memory_order_relaxed);
			return;
		}
		if (now_ms - last < 5000) return;
		p.last_print_ms.store(now_ms, std::memory_order_relaxed);
		uint64_t c[2], w[2], t[2];
		for (int i = 0; i < 2; i++) {
			c[i] = p.calls[i].exchange(0, std::memory_order_relaxed);
			w[i] = p.words[i].exchange(0, std::memory_order_relaxed);
			t[i] = p.ns[i].exchange(0, std::memory_order_relaxed);
		}
		std::printf("NHL27SRTREADCB: window=%.1fs strict_calls=%llu strict_words=%llu strict_ms=%.1f "
		            "ordinary_calls=%llu ordinary_words=%llu ordinary_ms=%.1f\n",
		            static_cast<double>(now_ms - last) / 1000.0, static_cast<unsigned long long>(c[0]),
		            static_cast<unsigned long long>(w[0]), static_cast<double>(t[0]) / 1e6,
		            static_cast<unsigned long long>(c[1]), static_cast<unsigned long long>(w[1]),
		            static_cast<double>(t[1]) / 1e6);
		std::fflush(stdout);
	}
};

bool ReadShaderGuestMemory(void*, uint64_t address, std::span<uint32_t> values) {
	// Scalar and unformatted buffer dependencies use the same backing as native raw loads.
	// Image synchronization belongs to formatted buffer bindings, not these reads.
	ShaderReadTimer probe(0, values.size());
	if (FrameBreakdown::g_spec_collect != nullptr) FrameBreakdown::SpecCollectRead(address, values.size_bytes());
	// Experiment GpuConditionsBothPaths: a branch condition on GPU-written bytes is left undecided.
	if (ShaderRecompiler::IR::ConditionReadsNonBlocking()) {
		return !values.empty() && Libs::LibKernel::Memory::TryReadCleanBufferBacking(
		                              address, values.data(), values.size_bytes());
	}
	// KYTY_DBG_STRICT_READS=1: strict reads of GPU-written bytes (each waits for the GPU's writer):
	// the shader, the address and the words read, at most 400 lines (NHL27STRICT).
	static const bool strict_debug = std::getenv("KYTY_DBG_STRICT_READS") != nullptr;
	const bool        dirty        = strict_debug && !values.empty() &&
	                    Libs::LibKernel::Memory::HasGpuDirtyBytesShared(address, values.size_bytes());
	const bool read = !values.empty() &&
	                  Libs::LibKernel::Memory::TryReadBufferBacking(address, values.data(), values.size_bytes());
	if (dirty) {
		static std::atomic<uint32_t> lines {0};
		if (lines.fetch_add(1, std::memory_order_relaxed) < 400) {
			char words[96] {};
			int  at = 0;
			for (size_t i = 0; i < values.size() && i < 8 && at < 80; i++) {
				at += std::snprintf(words + at, sizeof(words) - at, " %08x", values[i]);
			}
			std::printf("NHL27STRICT: shader=%016llx addr=0x%016llx dwords=%zu ok=%d values:%s\n",
			            static_cast<unsigned long long>(Libs::LibKernel::Memory::ReadContext()),
			            static_cast<unsigned long long>(address), values.size(), read ? 1 : 0, words);
			std::fflush(stdout);
		}
	}
	return read;
}

bool ReadShaderOrdinaryBacking(void*, uint64_t address, std::span<uint32_t> values) {
	// Ordinary scalar loads previously dereferenced the protected guest mapping.
	// Read only the requested bytes through its alias, synchronizing actual GPU
	// writes rather than unrelated bytes sharing the protection page. Non-backed
	// pointers retain the original memcpy/fault behavior; strict reads still fail.
	ShaderReadTimer probe(1, values.size());
	if (FrameBreakdown::g_spec_collect != nullptr) FrameBreakdown::SpecCollectRead(address, values.size_bytes());
	if (!values.empty() && Libs::LibKernel::Memory::TryReadBufferBacking(
	        address, values.data(), values.size_bytes())) {
		return true;
	}
	std::memcpy(values.data(), reinterpret_cast<const void*>(address), values.size_bytes());
	return true;
}

bool PeekShaderCleanSpan(void*, uint64_t address, std::span<uint32_t> values) {
	// This capability declines dirty or unavailable ranges without synchronizing
	// them. The walker then performs its original ordered scalar reads.
	if (FrameBreakdown::g_spec_collect != nullptr) FrameBreakdown::SpecCollectRead(address, values.size_bytes());
	return !values.empty() && Libs::LibKernel::Memory::TryReadCleanBufferBacking(
	    address, values.data(), values.size_bytes());
}

bool ReadShaderNativeSpan(void*, uint64_t address, std::span<uint32_t> values) {
	if (!GuestGpu::IsGpuThread() || values.empty() ||
	    !GuestRange{address, values.size_bytes()}.Valid()) return false;
	// This completes the original ordinary native reads; it does not certify the
	// range clean. Protected GPU-owned bytes follow existing fault/readback handling.
	if (FrameBreakdown::g_spec_collect != nullptr) FrameBreakdown::SpecCollectRead(address, values.size_bytes());
	// After access begins, failures keep native fault behavior rather than returning false.
	std::memcpy(values.data(), reinterpret_cast<const void*>(address), values.size_bytes());
	return true;
}

template <bool strict, bool native = false>
bool CaptureShaderSpan(void* data, uint64_t address, std::span<uint32_t> values) {
	const auto reader = native ? ReadShaderNativeSpan : PeekShaderCleanSpan;
	if (!reader(nullptr, address, values)) return false;
	auto& record = *static_cast<PipelineRecord::Program*>(data);
	auto& reads = strict ? record.reads : record.raw_reads;
	for (size_t index = 0; index < values.size(); ++index) {
		reads.push_back({address + index * sizeof(uint32_t), values[index], 1u});
	}
	return true;
}


bool ReplayRecordedWords(void* data, uint64_t address, std::span<uint32_t> values, bool strict) {
    const auto& record = *static_cast<const PipelineRecord::Program*>(data);
    return PipelineRecord::ReplayWords(record, address, values, strict);
}
bool ReplayRawWords(void* data, uint64_t address, std::span<uint32_t> values) {
    return ReplayRecordedWords(data, address, values, false);
}
bool ReplayCleanWords(void* data, uint64_t address, std::span<uint32_t> values) {
    return ReplayRecordedWords(data, address, values, true);
}
bool CaptureRecordedWords(void* data, uint64_t address, std::span<uint32_t> values, bool strict,
                          bool ordinary_backing = false) {
    auto& record = *static_cast<PipelineRecord::Program*>(data);
    const bool valid = strict ? ReadShaderGuestMemory(nullptr, address, values) : true;
    if (!strict) {
        if (ordinary_backing) ReadShaderOrdinaryBacking(nullptr, address, values);
        else std::memcpy(values.data(), reinterpret_cast<const void*>(address), values.size_bytes());
    }
    auto& reads = strict ? record.reads : record.raw_reads;
    for (size_t index = 0; index < values.size(); ++index)
        reads.push_back({address + index * 4, valid ? values[index] : 0u, valid ? 1u : 0u});
    return valid;
}
bool CaptureRawWords(void* data, uint64_t address, std::span<uint32_t> values) {
    return CaptureRecordedWords(data, address, values, false);
}
bool CaptureOrdinaryBackingWords(void* data, uint64_t address, std::span<uint32_t> values) {
    return CaptureRecordedWords(data, address, values, false, true);
}
bool CaptureCleanWords(void* data, uint64_t address, std::span<uint32_t> values) {
    return CaptureRecordedWords(data, address, values, true);
}

// NHL26 debugging: KYTY_DBG_DUMP_SHADERS=<hex>[,<hex>...] dumps just those shaders.
static bool ForceDumpShader(uint64_t shader_hash) {
	static const std::vector<uint64_t> hashes = [] {
		std::vector<uint64_t> list;
		if (const char* v = std::getenv("KYTY_DBG_DUMP_SHADERS"); v != nullptr) {
			for (const char* p = v; *p != '\0';) {
				char*      end   = nullptr;
				const auto value = std::strtoull(p, &end, 16);
				if (end == p) break;
				list.push_back(value);
				p = (*end == ',') ? end + 1 : end;
			}
		}
		return list;
	}();
	return std::find(hashes.begin(), hashes.end(), shader_hash) != hashes.end();
}
bool ReadAheadPlain(void* userdata, uint64_t address, std::span<uint32_t> values) {
	return !values.empty() && static_cast<GuestReadLog*>(userdata)->Read(
	                              address, values.data(), values.size_bytes(), false);
}

bool ReadAheadStrict(void* userdata, uint64_t address, std::span<uint32_t> values) {
	return !values.empty() && static_cast<GuestReadLog*>(userdata)->Read(address, values.data(),
	                                                                     values.size_bytes(), true);
}

bool ReadAheadShaderState(void* userdata, uint64_t address, void* data, uint64_t size) {
	return static_cast<GuestReadLog*>(userdata)->Read(address, data, size, false);
}

} // namespace

namespace AheadDiag {
// NHL27AHEAD counters (KYTY_PERF_STATS only).
struct Counters {
	std::atomic<uint64_t> ok {0}, fail_plain {0}, fail_strict {0}, fail_other {0};
	std::atomic<uint64_t> used {0}, none {0}, stale_flag {0}, stale_strict_gpu {0},
	    stale_strict_changed {0}, stale_plain {0};
};
Counters                                g;
std::mutex                              mutex;
std::unordered_map<uint64_t, uint64_t> fail_pages, stale_pages; // 4 KiB page -> count
std::atomic<int64_t>                    last_print {0};

void NotePage(std::unordered_map<uint64_t, uint64_t>& pages, uint64_t address) {
	std::scoped_lock lock {mutex};
	if (pages.size() < 4096) ++pages[address >> 12u];
}

void MaybePrint() {
	const int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(
	                        std::chrono::steady_clock::now().time_since_epoch()).count();
	int64_t last = last_print.load(std::memory_order_relaxed);
	if (last == 0) {
		last_print.compare_exchange_strong(last, now);
		return;
	}
	if (now - last < 5000 || !last_print.compare_exchange_strong(last, now)) return;
	const auto take = [](std::atomic<uint64_t>& v) {
		return static_cast<unsigned long long>(v.exchange(0, std::memory_order_relaxed));
	};
	std::printf("NHL27AHEAD: 5s resolved ok=%llu fail_plain_read=%llu fail_strict_read=%llu fail_other=%llu | "
	            "draws used=%llu none=%llu stale: flag=%llu strict_gpu_owned=%llu strict_changed=%llu plain_changed=%llu\n",
	            take(g.ok), take(g.fail_plain), take(g.fail_strict), take(g.fail_other), take(g.used),
	            take(g.none), take(g.stale_flag), take(g.stale_strict_gpu), take(g.stale_strict_changed),
	            take(g.stale_plain));
	std::vector<std::pair<uint64_t, uint64_t>> fails, stales;
	{
		std::scoped_lock lock {mutex};
		fails.assign(fail_pages.begin(), fail_pages.end());
		stales.assign(stale_pages.begin(), stale_pages.end());
		fail_pages.clear();
		stale_pages.clear();
	}
	const auto top = [](const char* what, std::vector<std::pair<uint64_t, uint64_t>>& pages) {
		std::ranges::sort(pages, [](const auto& a, const auto& b) { return a.second > b.second; });
		std::printf("NHL27AHEAD: %s pages:", what);
		for (size_t i = 0; i < std::min<size_t>(8, pages.size()); ++i) {
			std::printf(" 0x%llx=%llu", static_cast<unsigned long long>(pages[i].first << 12u),
			            static_cast<unsigned long long>(pages[i].second));
		}
		std::printf("\n");
	};
	top("fail_read", fails);
	top("stale", stales);
	std::fflush(stdout);
}
} // namespace AheadDiag

void GuestReadLog::NoteResolved(const GuestReadLog& log) {
	if (!FrameBreakdown::Enabled()) return;
	auto& g = AheadDiag::g;
	(!log.m_failed            ? g.ok
	 : log.m_fail_reason == 1 ? g.fail_plain
	 : log.m_fail_reason == 2 ? g.fail_strict
	                          : g.fail_other)
	    .fetch_add(1, std::memory_order_relaxed);
}

void GuestReadLog::NoteNoResolution() {
	if (!FrameBreakdown::Enabled()) return;
	AheadDiag::g.none.fetch_add(1, std::memory_order_relaxed);
	AheadDiag::MaybePrint();
}

bool GuestReadLog::Read(uint64_t address, void* data, uint64_t size, bool strict) {
	if (size == 0 || size > UINT32_MAX ||
	    !Libs::LibKernel::Memory::TryReadBacking(address, data, size)) {
		if (!m_failed) {
			m_fail_reason = strict ? 2 : 1;
			if (FrameBreakdown::Enabled()) AheadDiag::NotePage(AheadDiag::fail_pages, address);
		}
		m_failed = true;
		return false;
	}
	const auto offset = static_cast<uint32_t>(m_bytes.size());
	uint8_t*   dst    = m_bytes.alloc(static_cast<size_t>(size));
	switch (size) {
		case 4: std::memcpy(dst, data, 4); break;
		case 8: std::memcpy(dst, data, 8); break;
		case 12: std::memcpy(dst, data, 12); break;
		case 16: std::memcpy(dst, data, 16); break;
		case 20: std::memcpy(dst, data, 20); break;
		case 24: std::memcpy(dst, data, 24); break;
		case 32: std::memcpy(dst, data, 32); break;
		case 48: std::memcpy(dst, data, 48); break;
		case 64: std::memcpy(dst, data, 64); break;
		default: std::memcpy(dst, data, static_cast<size_t>(size)); break;
	}
	// Bytes the GPU may own (the backing holds older ones) are always checked; see StillValid.
	// Single-page hits use a 1-slot per-log fast path backed by a 256-slot versioned TLS cache.
	bool       unsafe      = !m_base_valid;
	const auto first_page  = address & ~uint64_t {0xfff};
	const bool single_page = first_page == ((address + size - 1) & ~uint64_t {0xfff});
	if (!unsafe && single_page) {
		if (m_last_page == first_page) {
			unsafe = m_last_unsafe;
		} else {
			unsafe        = Libs::LibKernel::Memory::IsGpuPageUnsafeShared(first_page);
			m_last_page   = first_page;
			m_last_unsafe = unsafe;
		}
	} else if (!unsafe) {
		unsafe = Libs::LibKernel::Memory::IsGpuReadProtected(address, size) ||
		         Libs::LibKernel::Memory::HasGpuDirtyBytesShared(address, size);
	}
	// Contiguous reads of the same kind are checked as one (strict reads up to the size the
	// check reads at once).
	if (!m_entries.empty()) {
		auto& last = m_entries.back();
		if (last.strict == strict && last.address + last.size == address &&
		    last.offset + last.size == offset &&
		    (!strict || last.size + size <= StrictCheckBytes)) {
			const uint32_t merged_size   = last.size + static_cast<uint32_t>(size);
			const bool     merged_unsafe = last.unsafe || unsafe;
			last.size                    = merged_size;
			last.unsafe                  = merged_unsafe;
			if (m_run_head != NoRun &&
			    (strict || merged_unsafe ||
			     (last.address >> 12u) != ((last.address + merged_size - 1) >> 12u))) {
				// The run is checked entry by entry from now on.
				m_entries[m_run_head].run_count = 0;
				m_run_head                      = NoRun;
			}
			return true;
		}
	}
	// Compute clean-run state from registers and construct directly in-place to avoid wide/narrow
	// store-to-load forwarding stalls on Entry's trailing bool/uint32_t fields.
	const bool clean     = !strict && !unsafe && single_page;
	uint32_t   run_count = 0;
	if (!clean) {
		m_run_head = NoRun;
	} else if (m_run_head != NoRun &&
	           (m_entries[m_run_head].address & ~uint64_t {0xfff}) == first_page) {
		m_entries[m_run_head].run_count++;
	} else {
		m_run_head = static_cast<uint32_t>(m_entries.size());
		run_count  = 1;
	}
	m_entries.emplace_back(address, static_cast<uint32_t>(size), offset, strict, unsafe, run_count);
	return true;
}

// Most logged reads are a few dwords: compare those without a call.
static bool SameGuestBytes(const void* guest, const uint8_t* recorded, uint32_t size) {
	const auto load = [](const void* address, uint32_t offset, auto value) {
		std::memcpy(&value, static_cast<const uint8_t*>(address) + offset, sizeof(value));
		return value;
	};
	switch (size) {
		case 4: return load(guest, 0, uint32_t {}) == load(recorded, 0, uint32_t {});
		case 8: return load(guest, 0, uint64_t {}) == load(recorded, 0, uint64_t {});
		case 16:
			return ((load(guest, 0, uint64_t {}) ^ load(recorded, 0, uint64_t {})) |
			        (load(guest, 8, uint64_t {}) ^ load(recorded, 8, uint64_t {}))) == 0;
		case 32:
			return ((load(guest, 0, uint64_t {}) ^ load(recorded, 0, uint64_t {})) |
			        (load(guest, 8, uint64_t {}) ^ load(recorded, 8, uint64_t {})) |
			        (load(guest, 16, uint64_t {}) ^ load(recorded, 16, uint64_t {})) |
			        (load(guest, 24, uint64_t {}) ^ load(recorded, 24, uint64_t {}))) == 0;
		default: return std::memcmp(guest, recorded, size) == 0;
	}
}

void GuestReadLog::Prefetch() const {
	const auto lines = [](const void* data, size_t bytes) {
		const auto* p = static_cast<const char*>(data);
		for (size_t at = 0; at < bytes && at < 4096; at += 64) {
			_mm_prefetch(p + at, _MM_HINT_T0);
		}
	};
	lines(m_entries.data(), m_entries.size() * sizeof(Entry));
	lines(m_bytes.data(), m_bytes.size());
}

void ProgramResolution::Prefetch(int step) const {
	if (step == 0) {
		const auto* p = reinterpret_cast<const char*>(this);
		for (size_t at = 0; at < sizeof(ProgramResolution); at += 64) {
			_mm_prefetch(p + at, _MM_HINT_T0);
		}
		return;
	}
	const auto lines = [](const void* data, size_t bytes) {
		const auto* p = static_cast<const char*>(data);
		for (size_t at = 0; at < bytes && at < 2048; at += 64) {
			_mm_prefetch(p + at, _MM_HINT_T0);
		}
	};
	for (uint32_t i = 0; i < stages && i < MaxStages; i++) {
		const auto& snapshot = resources[i];
		lines(snapshot.buffers.data(), snapshot.buffers.size() * sizeof(snapshot.buffers[0]));
		lines(snapshot.images.data(), snapshot.images.size() * sizeof(snapshot.images[0]));
		lines(snapshot.samplers.data(), snapshot.samplers.size() * sizeof(snapshot.samplers[0]));
		lines(snapshot.user_data.data(), snapshot.user_data.size() * sizeof(uint32_t));
		lines(snapshot.flattened_srt.data(), snapshot.flattened_srt.size() * sizeof(uint32_t));
	}
	reads.Prefetch();
}

bool GuestReadLog::StillValid(bool without_faults) const {
	const bool stats = FrameBreakdown::Enabled();
	const auto stale = [&](std::atomic<uint64_t>& counter, uint64_t address) {
		if (stats) {
			counter.fetch_add(1, std::memory_order_relaxed);
			if (address != 0) AheadDiag::NotePage(AheadDiag::stale_pages, address);
			AheadDiag::MaybePrint();
		}
		return false;
	};
	if (m_failed) {
		return stale(AheadDiag::g.stale_flag, 0);
	}
	// Consecutive entries mostly lie on one page: its protection is looked up once.
	uint64_t   protected_page = ~uint64_t {0};
	bool       page_protected = false;
	const auto read_protected = [&](uint64_t address, uint64_t size) {
		const auto page = address & ~uint64_t {0xfff};
		if (page != ((address + size - 1) & ~uint64_t {0xfff})) {
			return Libs::LibKernel::Memory::IsGpuReadProtected(address, size);
		}
		if (page != protected_page) {
			protected_page = page;
			page_protected = Libs::LibKernel::Memory::IsGpuReadProtected(page, 0x1000);
		}
		return page_protected;
	};
	// The GPU-dirty checks of the entries too: once per page (two tree lookups per entry were a
	// third of this check; execution time per dispatch -14% in a paused A/B).
	std::array<uint64_t, 2> clean_page {~uint64_t {0}, ~uint64_t {0}};
	std::array<bool, 2>     page_clean {};
	const auto              known_clean = [&](uint64_t address, uint64_t size, bool gpu_images) {
		const auto page = address & ~uint64_t {0xfff};
		if (page != ((address + size - 1) & ~uint64_t {0xfff})) {
			return false;
		}
		const auto kind = gpu_images ? 1 : 0;
		if (page != clean_page[kind]) {
			clean_page[kind] = page;
			page_clean[kind] = Libs::LibKernel::Memory::IsGpuCleanRange(page, 0x1000, gpu_images);
		}
		return page_clean[kind];
	};
	// Reads that need no check: the resolve thread read them after the execution thread had
	// finished operation m_base, no later operation writes their pages from the emulator's side
	// (PageWriteSeq: noted command-processor writes, GPU-written buffer ranges, GPU data written
	// back), and their bytes were not GPU-owned then. The game itself does not rewrite memory
	// that submitted GPU work still reads before that work signals completion. Checking each
	// read was 12% of the execution thread's time per draw and 26% per dispatch. Specialization
	// (strict) reads are always checked. AbLegacy: every read is checked.
	// KYTY_DBG_VERIFY_SKIPS=1 checks the skipped reads too and reports any that changed.
	static const bool verify_skips = std::getenv("KYTY_DBG_VERIFY_SKIPS") != nullptr;
	const bool        skips        = m_base_valid && !Common::Experiments::Enabled(Common::Experiments::AbLegacy) &&
	                    m_base >= PageWriteSeq::g_floor.load(std::memory_order_acquire);
	// KYTY_DBG_STAGE_STATS: NHL27CHECKS (reads, bytes and page switches per check).
	const bool stage_stats = StageStats::Enabled();
	if (stage_stats) {
		const auto kind = without_faults ? 1 : 0;
		uint64_t   pages = 0, last = ~uint64_t {0};
		for (const auto& entry: m_entries) {
			pages += (entry.address >> 12u) != last ? 1u : 0u;
			last = (entry.address + entry.size - 1) >> 12u;
		}
		StageStats::g_check_calls[kind].fetch_add(1, std::memory_order_relaxed);
		StageStats::g_check_entries[kind].fetch_add(m_entries.size(), std::memory_order_relaxed);
		StageStats::g_check_bytes[kind].fetch_add(m_bytes.size(), std::memory_order_relaxed);
		StageStats::g_check_pages[kind].fetch_add(pages, std::memory_order_relaxed);
	}
	uint64_t   seq_page       = ~uint64_t {0};
	bool       seq_later      = false;
	const auto check_entry = [&](const Entry& entry) {
		const auto* recorded = m_bytes.data() + entry.offset;
		if (entry.strict) {
			// Under the rule of the plain reads below (no operation since the resolution wrote the
			// pages, the bytes were not GPU-owned then) and with no GPU-owned bytes on the page now
			// (image writes are not in PageWriteSeq), the bytes still hold without reading them:
			// the strict checks were most of a dispatch's (2% of the execution thread).
			if (skips && !entry.unsafe &&
			    PageWriteSeq::Last(entry.address, entry.size) <= m_base && known_clean(entry.address, entry.size, true)) {
				if (stage_stats) {
					StageStats::g_check_skipped[without_faults ? 1 : 0].fetch_add(1, std::memory_order_relaxed);
				}
				if (!verify_skips) {
					return true;
				}
				if (!SameGuestBytes(reinterpret_cast<const void*>(entry.address), recorded, entry.size)) {
					static std::atomic<uint32_t> reported {0};
					if (reported.fetch_add(1, std::memory_order_relaxed) < 32) {
						std::printf("NHL27SKIPBAD: strict read 0x%016llx+%u changed after resolve (base %llu, %s)\n",
						            static_cast<unsigned long long>(entry.address), entry.size,
						            static_cast<unsigned long long>(m_base), without_faults ? "dispatch" : "draw");
						std::fflush(stdout);
					}
				}
			}
			// As specialization memory is read on the execution thread: GPU-owned bytes fail.
			std::array<uint8_t, StrictCheckBytes> buffer;
			if (entry.size > buffer.size() ||
			    !(known_clean(entry.address, entry.size, true)
			          ? Libs::LibKernel::Memory::TryReadBacking(entry.address, buffer.data(), entry.size)
			          : Libs::LibKernel::Memory::TryReadGpuCleanBacking(entry.address, buffer.data(),
			                                                            entry.size))) {
				return stale(AheadDiag::g.stale_strict_gpu, entry.address);
			}
			if (std::memcmp(buffer.data(), recorded, entry.size) != 0) {
				return stale(AheadDiag::g.stale_strict_changed, entry.address);
			}
		} else {
			// Consecutive reads mostly lie on one page: its last write is looked up once.
			bool later;
			const auto page = entry.address >> 12u;
			if (page == ((entry.address + entry.size - 1) >> 12u)) {
				if (page != seq_page) {
					seq_page  = page;
					seq_later = PageWriteSeq::Last(entry.address, entry.size) > m_base;
				}
				later = seq_later;
			} else {
				later = PageWriteSeq::Last(entry.address, entry.size) > m_base;
			}
			const bool skippable = skips && !entry.unsafe && !later;
			if (stage_stats) {
				const auto kind = without_faults ? 1 : 0;
				(skippable      ? StageStats::g_check_skipped[kind]
				 : entry.unsafe ? StageStats::g_check_unsafe[kind]
				                : StageStats::g_check_later[kind])
				    .fetch_add(1, std::memory_order_relaxed);
			}
			if (skippable && !verify_skips) {
				return true;
			}
			if (skippable && !SameGuestBytes(reinterpret_cast<const void*>(entry.address), recorded, entry.size)) {
				static std::atomic<uint32_t> reported {0};
				if (reported.fetch_add(1, std::memory_order_relaxed) < 32) {
					std::printf("NHL27SKIPBAD: read 0x%016llx+%u changed after resolve (base %llu, page write %llu, %s)\n",
					            static_cast<unsigned long long>(entry.address), entry.size,
					            static_cast<unsigned long long>(m_base),
					            static_cast<unsigned long long>(PageWriteSeq::Last(entry.address, entry.size)),
					            without_faults ? "dispatch" : "draw");
					std::fflush(stdout);
				}
			}
			// Experiment FaultPageDirect: on a page that faulted before (the GPU wrote other
			// bytes of it), clean bytes are compared in the backing instead of faulting again.
			// Dispatch read-ahead checks never fault: their pages change every frame (ring
			// buffers), so the first read of each faulted (about 5 ms each, 15% of the thread).
			// Draw checks look at the page protection too: their plain loads of such pages took an
			// exception each (2.7% of the execution thread; the 16-page fault cache thrashes).
			if (Common::Experiments::Enabled(Common::Experiments::FaultPageDirect) &&
			    (without_faults || Libs::LibKernel::Memory::IsReadFaultPage(entry.address, entry.size) ||
			     read_protected(entry.address, entry.size))) {
				const auto compare =
				    known_clean(entry.address, entry.size, false)
				        ? Libs::LibKernel::Memory::CompareCleanBacking(entry.address, recorded, entry.size)
				        : Libs::LibKernel::Memory::TryValidateCleanBacking(entry.address, recorded, entry.size);
				if (compare == Libs::LibKernel::Memory::CleanBackingCompare::Equal) {
					return true;
				}
				if (compare == Libs::LibKernel::Memory::CleanBackingCompare::Different ||
				    (without_faults && compare == Libs::LibKernel::Memory::CleanBackingCompare::Dirty)) {
					return stale(AheadDiag::g.stale_plain, entry.address);
				}
			}
			// A plain load, as the execution thread's own resolution reads: GPU-owned pages
			// fault and read the GPU's bytes back.
			if (!SameGuestBytes(reinterpret_cast<const void*>(entry.address), recorded, entry.size)) {
				return stale(AheadDiag::g.stale_plain, entry.address);
			}
		}
		return true;
	};
	// A run of reads on one page that no later operation writes, none strict or possibly
	// GPU-owned, needs no check at all: one lookup instead of a pass over its reads.
	const bool fast_skip = skips && !verify_skips;
	const size_t entry_count = m_entries.size();
	const Entry* entries     = m_entries.data();
	if (fast_skip && !stage_stats) [[likely]] {
		for (size_t i = 0; i < entry_count;) {
			const auto& entry = entries[i];
			if (entry.run_count != 0 &&
			    PageWriteSeq::Last(entry.address & ~uint64_t {0xfff}, 1) <= m_base) {
				i += entry.run_count;
				continue;
			}
			if (!check_entry(entry)) return false;
			i++;
		}
	} else {
		for (size_t i = 0; i < entry_count;) {
			const auto& entry = entries[i];
			if (entry.run_count != 0 && fast_skip &&
			    PageWriteSeq::Last(entry.address & ~uint64_t {0xfff}, 1) <= m_base) {
				if (stage_stats) {
					StageStats::g_check_skipped[without_faults ? 1 : 0].fetch_add(entry.run_count,
					                                                              std::memory_order_relaxed);
				}
				i += entry.run_count;
				continue;
			}
			if (!check_entry(entry)) return false;
			i++;
		}
	}
	if (stats) {
		AheadDiag::g.used.fetch_add(1, std::memory_order_relaxed);
		AheadDiag::MaybePrint();
	}
	return true;
}

namespace {

class ProgramLockGuard {
public:
	explicit ProgramLockGuard(std::atomic_flag& flag): m_flag(flag) {
		if (!m_flag.test_and_set(std::memory_order_acquire)) {
			return;
		}
		const bool stats = StageStats::Enabled();
		const auto start = stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point {};
		do {
			while (m_flag.test(std::memory_order_relaxed)) {
				Common::SpinPause();
			}
		} while (m_flag.test_and_set(std::memory_order_acquire));
		if (stats && StageStats::ProgramLockCounter() != StageStats::CounterCount) {
			StageStats::Add(StageStats::ProgramLockCounter(), start);
		}
	}
	~ProgramLockGuard() { m_flag.clear(std::memory_order_release); }
	ProgramLockGuard(const ProgramLockGuard&)            = delete;
	ProgramLockGuard& operator=(const ProgramLockGuard&) = delete;

private:
	std::atomic_flag& m_flag;
};

void DumpShader(std::span<const uint32_t> words, const std::string& name) {
	if (words.empty()) {
		return;
	}
	const auto path = Config::GetShaderLogFolder() / name;
	Common::File::CreateDirectories(path.parent_path());
	Common::File file(path);
	if (file.IsInvalid()) {
		const auto path_text = Common::PathToString(path);
		LOGF_COLOR(Log::Color::BrightRed, "Can't create file: %s\n", path_text.c_str());
		return;
	}
	file.Write(words.data(), words.size_bytes());
}

void ValidateShaderSpirv(const char* stage, uint64_t shader_hash,
                         const std::vector<uint32_t>& spirv, bool maintenance8_enabled) {
	if (!Config::ShaderValidationEnabled()) {
		return;
	}
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          messages;
	tools.SetMessageConsumer([&messages](spv_message_level_t, const char*,
	                                     const spv_position_t& position, const char* message) {
		messages += fmt::format("{}: {} ({}) {}\n", static_cast<int>(position.line),
		                        static_cast<int>(position.column), static_cast<int>(position.index),
		                        message);
	});
	spvtools::ValidatorOptions validator_options;
	validator_options.SetAllowOffsetTextureOperand(maintenance8_enabled);
	if (tools.Validate(spirv.data(), spirv.size(), validator_options)) {
		return;
	}
	spvtools::SpirvTools disassembler(SPV_ENV_VULKAN_1_2);
	std::string          text;
	disassembler.Disassemble(spirv, &text,
	                         static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_NO_HEADER) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_FRIENDLY_NAMES) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_COMMENT) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_INDENT) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_COLOR));
	LOGF("%s\n", text.c_str());
	EXIT("ShaderRecompiler %s SPIR-V validation failed hash=0x%016" PRIx64 ":\n%s", stage,
	     shader_hash, messages.c_str());
}

template <typename InputInfo>
ShaderRecompiler::CompileOptions
MakeCompileOptions(ShaderType stage, const ShaderParams& params, InputInfo& input_info) {
	const auto user_data = std::span(params.user_data).first(params.user_data_count);
	ShaderStageInputInfo stage_input {};
	if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
		stage_input.vertex = &input_info;
	} else if constexpr (std::is_same_v<InputInfo, ShaderPixelInputInfo>) {
		stage_input.pixel = &input_info;
	} else {
		stage_input.compute = &input_info;
	}
	ShaderRecompiler::CompileOptions options;
	options.stage       = stage;
	options.shader_hash = params.hash;
	options.user_data   = user_data;
	options.back_code   = params.back_code;
	options.dump_ir     = Config::GetShaderLogDirection() != Config::LogDirection::Silent ||
	                      ForceDumpShader(params.hash);
	options.early_dump  = Config::GetShaderLogDirection() != Config::LogDirection::Silent;
	const char* scalar = std::getenv("KYTY_GPU_SCALAR_DATA");
	options.gpu_scalar_data = scalar != nullptr && scalar[0] == '1' && scalar[1] == 0;
	options.emit_debug_info = Config::GraphicsDebugDumpEnabled();
	options.input_info  = stage_input;

	if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
		options.user_data_base = 8;
		options.wave_size      = input_info.wave_size;
		if (stage == ShaderType::Mesh || stage == ShaderType::TessellationControl) {
			options.user_data_base = 0;
			options.wave_size = stage == ShaderType::Mesh ? input_info.mesh.wave_size : input_info.wave_size;
		}
	} else {
		options.wave_size = input_info.wave_size;
	}
	return options;
}


template <typename InputInfo>
ShaderType ProgramStage(const InputInfo& input_info) {
	if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
		return input_info.logical_stage;
	} else if constexpr (std::is_same_v<InputInfo, ShaderPixelInputInfo>) {
		return ShaderType::Pixel;
	} else {
		static_assert(std::is_same_v<InputInfo, ShaderComputeInputInfo>);
		return ShaderType::Compute;
	}
}

constexpr std::size_t MaxStaticKeyWords = 32 + ShaderVertexInputInfo::RES_MAX * 6;

uint32_t PackLegacyWindow(ShaderRecompiler::IR::PushData::Window window) {
	return (window.begin & 0xffffu) | ((window.end & 0xffffu) << 16u);
}

ShaderRecompiler::IR::PushData::Window UnpackLegacyWindow(uint32_t packed) {
	const uint32_t end = packed >> 16u;
	return {.begin = packed & 0xffffu,
	        .end   = end == 0 ? ShaderRecompiler::IR::PushData::DwordCount : end};
}

class PlanFlagGuard {
public:
	explicit PlanFlagGuard(std::atomic_flag& flag): m_flag(flag) {
		while (m_flag.test_and_set(std::memory_order_acquire)) {
			while (m_flag.test(std::memory_order_relaxed)) {
				Common::SpinPause();
			}
		}
	}
	~PlanFlagGuard() { m_flag.clear(std::memory_order_release); }
	PlanFlagGuard(const PlanFlagGuard&)            = delete;
	PlanFlagGuard& operator=(const PlanFlagGuard&) = delete;

private:
	std::atomic_flag& m_flag;
};

} // namespace

ShaderRecompiler::Spirv::Profile SpirvProfile(const GraphicContext& graphics) {
	// AMD GPUs (vendor 0x1002) run NMin/NMax as v_min/v_max, which give the guest's NaN and
	// signed-zero results; GLSL.std.450 alone does not order -0 below +0.
	// Gate upstream robustBufferAccess2 storage-buffer bounds elision on KYTY_ROBUST_LOADS so
	// KYTY_ROBUST_LOADS=0 restores software bounds checks on both loads and stores.
	const bool robust_buffer_access =
	    graphics.robust_buffer_access_enabled && ShaderRobustBufferAccess();
	return {.maintenance8           = graphics.maintenance8_enabled,
	        .native_float_min_max   = graphics.physical_device_properties.vendorID == 0x1002u,
	        .device_clock_period_ps = graphics.device_clock_period_ps,
	        .robust_buffer_access   = robust_buffer_access,
	        .r8_srgb_views          = graphics.r8_srgb_views,
	        .r8g8_srgb_views        = graphics.r8g8_srgb_views,
	        .relaxed_float          = Config::RelaxedShaderFloatEnabled(),
	        .ray_query              = graphics.ray_query_enabled};
}

std::filesystem::path ShaderStorePath() {
	if (KYTY_BUILD != KYTY_BUILD_RELEASE || !Config::ShaderCacheEnabled() ||
	    Config::GraphicsDebugDumpEnabled()) {
		return {};
	}
	const auto title_id = PipelineCacheTitleId();
	if (title_id.empty()) {
		return {};
	}
	return std::filesystem::path("_PipelineCache") / (title_id + ".shaders");
}

bool GraphicsPipelineKey::operator==(const GraphicsPipelineKey& other) const {
	return std::memcmp(this, &other, sizeof(*this)) == 0;
}

std::size_t PipelineCache::GraphicsPipelineKeyHash::operator()(const GraphicsPipelineKey& key) const {
	return XXH3_64bits(&key, sizeof(key));
}

std::span<const uint32_t> PipelineCache::Program::FunctionCode() const {
	return call_source
	    ? std::span<const uint32_t>(call_source->linked->code).subspan(call_source->code.size())
	    : std::span<const uint32_t>{};
}

bool PipelineCache::Program::RefreshCallSource(const ShaderRecompiler::IR::SrtRuntime& runtime) {
	const auto revision = call_source->revision;
	ShaderRecompiler::RefreshShaderSource(*call_source, runtime);
	resource_plan.source_reads = call_source->reads;
	return revision != call_source->revision;
}

template <bool HasCalls>
ShaderModule* PipelineCache::Program::FindModule(const ShaderRecompiler::IR::SrtRuntime& runtime,
                                                 ShaderRecompiler::IR::PushData::Window  push_data) {
	EXIT_IF(!ShaderRecompiler::IR::MaterializeResources(resource_plan, runtime, resources,
	                                                    specialization));
	const auto function_code = HasCalls ? FunctionCode() : std::span<const uint32_t> {};
	for (auto& candidate: modules) {
		const auto& layout = candidate.info.bindings;
		if (layout.push_data_start_dword ==
		        push_data.StartFor(layout.ShaderDataDwords(), candidate.info.stage) &&
		    candidate.specialization == specialization &&
		    (!HasCalls || std::ranges::equal(candidate.function_code, function_code))) {
			return &candidate;
		}
	}
	return nullptr;
}

struct PipelineCache::BackgroundCompiler {
	struct CompileJob {
		ProgramKey                                                  key;
		ShaderType                                                  stage = ShaderType::Vertex;
		ShaderParams                                                params;
		std::unique_ptr<ShaderVertexInputInfo>                      vertex;
		std::unique_ptr<ShaderPixelInputInfo>                       pixel;
		std::unique_ptr<ShaderComputeInputInfo>                     compute;
		ShaderRecompiler::IR::PushData::Window                      push_data;
		std::optional<ShaderRecompiler::IR::ResourceSpecialization> specialization;
		std::vector<uint32_t>                                       code;
		std::vector<uint32_t>                                       back_code;
		bool                                                        stored = false;
	};
	static constexpr uint32_t CompileWorkers = 6;

	explicit BackgroundCompiler(PipelineCache& owner): owner(owner) {}
	~BackgroundCompiler() { StopWorkers(); }

	PipelineCache&                                           owner;
	std::unordered_map<ProgramKey, uint32_t, ProgramKeyHash> in_flight;
	std::mutex                                               job_mutex;
	std::condition_variable                                  job_available;
	std::deque<std::unique_ptr<CompileJob>>                  jobs;
	bool                                                     stopping = false;
	std::vector<std::jthread>                                workers;
	std::unique_ptr<ProgramStore>                            store;
	std::unordered_map<ProgramKey, std::vector<ShaderRecompiler::IR::ResourceSpecialization>,
	                   ProgramKeyHash>
	    store_specializations;

	// Under owner's program lock (resolve thread).
	template <typename InputInfo>
	void QueueCompile(const ProgramKey& key, const ShaderParams& params, const InputInfo& input_info,
	                  ShaderRecompiler::IR::PushData::Window              push_data,
	                  const ShaderRecompiler::IR::ResourceSpecialization* specialization) {
		if (in_flight.contains(key)) {
			return;
		}
		auto job       = std::make_unique<CompileJob>();
		job->key       = key;
		job->stage     = key.stage;
		job->params    = params;
		job->push_data = push_data;
		if (specialization != nullptr) {
			job->specialization = *specialization;
		}
		if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
			job->vertex = std::make_unique<ShaderVertexInputInfo>(input_info);
		} else {
			job->pixel = std::make_unique<ShaderPixelInputInfo>(input_info);
		}
		in_flight[key]++;
		{
			std::lock_guard lock(job_mutex);
			jobs.push_front(std::move(job));
		}
		job_available.notify_one();
	}

	// Execution thread, under owner's program lock.
	bool WaitForCompile(const ProgramKey& key) {
		const auto count = in_flight.find(key);
		if (count == in_flight.end()) {
			return false;
		}
		{
			std::lock_guard lock(job_mutex);
			const auto taken = std::erase_if(jobs, [&](const auto& job) { return job->key == key; });
			count->second -= static_cast<uint32_t>(taken);
		}
		if (count->second == 0) {
			in_flight.erase(count);
			return false;
		}
		const auto saved_key = key;
		do {
			owner.UnlockPrograms();
			GuestGpu::ServiceUrgentCommands();
			std::this_thread::yield();
			owner.LockPrograms();
		} while (in_flight.contains(saved_key));
		return true;
	}

	template <typename InputInfo>
	void RunCompileJob(CompileJob& job, InputInfo& input_info) {
		std::optional<ShaderRecompiler::IR::ResourceSpecialization> stored_specialization;
		std::optional<ShaderModule>                                 module;
		std::optional<ShaderRecompiler::IR::ResourcePlan>           plan;
		std::vector<uint32_t>                                       spirv;
		try {
			Common::SoftExitScope soft_exit(true);
			auto options = MakeCompileOptions(job.stage, job.params, input_info);
			auto source  = ShaderRecompiler::PrepareShaderSource(job.params.code, options);
			if (!source.calls.empty() || source.unsupported_call_pc != UINT32_MAX) {
				throw Common::SoftExitError("SWAPPC program");
			}
			auto translated = ShaderRecompiler::TranslateProgram(source.decoded, options);
			if (translated.build_failed) {
				throw Common::SoftExitError("shader CFG build failed");
			}
			plan                = ShaderRecompiler::IR::ExtractResourcePlan(translated.program);
			auto specialization = job.specialization;
			if (!specialization) {
				GuestReadLog                           reads;
				ShaderRecompiler::IR::ResourceSnapshot resources;
				specialization.emplace();
				const ShaderRecompiler::IR::SrtRuntime runtime {
				    .user_data =
				        std::span(job.params.user_data).first(job.params.user_data_count),
				    .shader_base                = job.params.Base(),
				    .read_memory                = ReadAheadPlain,
				    .userdata                   = &reads,
				    .read_specialization_memory = ReadAheadStrict,
				};
				if (!ShaderRecompiler::IR::MaterializeResources(*plan, runtime, resources,
				                                                *specialization)) {
					specialization.reset();
				}
			}
			if (specialization) {
				module = owner.BuildModule(job.key, options, std::move(translated), *specialization,
				                           job.push_data, {}, spirv);
			}
		} catch (const Common::SoftExitError&) {
			module.reset();
		}
		owner.LockPrograms();
		if (module) {
			auto entry = owner.m_program_cache.find(job.key);
			if (entry == owner.m_program_cache.end()) {
				entry                       = owner.m_program_cache.try_emplace(job.key).first;
				entry->second.resource_plan = std::move(*plan);
			}
			auto&       modules = entry->second.modules;
			const auto& layout  = module->info.bindings;
			const bool  known   = std::ranges::any_of(modules, [&](const ShaderModule& other) {
				return other.specialization == module->specialization &&
				       other.info.bindings.push_data_start_dword == layout.push_data_start_dword;
			});
			if (known) {
				owner.m_graphics.device.destroyShaderModule(module->module, nullptr);
			} else {
				if (store != nullptr && !job.stored) {
					stored_specialization = module->specialization;
				}
				const auto& inserted = modules.emplace_back(std::move(*module));
				owner.m_compiled[static_cast<size_t>(job.key.stage)]++;
				if (entry->second.call_source == nullptr) {
					owner.StoreModule(job.key, entry->second, inserted, spirv);
				}
			}
		}
		if (const auto job_count = in_flight.find(job.key);
		    job_count != in_flight.end() && --job_count->second == 0) {
			in_flight.erase(job_count);
		}
		owner.UnlockPrograms();
		if (stored_specialization) {
			Store(job.key, job.params, input_info, job.push_data, *stored_specialization);
		}
	}

	void CompileWorker(const std::stop_token&) {
		KYTY_PROFILER_THREAD("Thread_ShaderCompile");
		Common::Thread::LowerCurrentPriority();
		for (;;) {
			std::unique_ptr<CompileJob> job;
			{
				std::unique_lock lock(job_mutex);
				job_available.wait(lock, [&] { return stopping || !jobs.empty(); });
				if (stopping) {
					return;
				}
				job = std::move(jobs.front());
				jobs.pop_front();
			}
			if (job->vertex != nullptr) {
				RunCompileJob(*job, *job->vertex);
			} else if (job->pixel != nullptr) {
				RunCompileJob(*job, *job->pixel);
			} else {
				RunCompileJob(*job, *job->compute);
			}
		}
	}

	template <typename InputInfo>
	void Store(const ProgramKey& key, const ShaderParams& params, const InputInfo& input_info,
	           ShaderRecompiler::IR::PushData::Window              push_data,
	           const ShaderRecompiler::IR::ResourceSpecialization& specialization) {
		if (store == nullptr || owner.m_replaying != nullptr) {
			return;
		}
		if (const auto stored = store_specializations.find(key);
		    stored != store_specializations.end() &&
		    std::ranges::find(stored->second, specialization) != stored->second.end()) {
			return;
		}
		StoredProgram program;
		program.stage           = key.stage;
		program.hash            = key.hash;
		program.user_data_count = key.user_data_count;
		program.code_size       = static_cast<uint32_t>(params.code.size());
		program.static_state    = key.static_state;
		program.code.assign(params.code.begin(), params.code.end());
		program.back_code.assign(params.back_code.begin(), params.back_code.end());
		program.user_data        = params.user_data;
		program.push_data_cursor = PackLegacyWindow(push_data);
		program.specialization   = specialization;
		auto info                = input_info;
		info.stage               = {};
		program.input_info.resize(sizeof(info));
		std::memcpy(program.input_info.data(), &info, sizeof(info));
		store->Append(program);
	}

	template <typename InputInfo>
	static std::unique_ptr<InputInfo> LoadInputInfo(const std::vector<uint8_t>& bytes) {
		if (bytes.size() != sizeof(InputInfo)) {
			return nullptr;
		}
		auto info = std::make_unique<InputInfo>();
		std::memcpy(info.get(), bytes.data(), sizeof(InputInfo));
		info->stage = {};
		return info;
	}

	void LoadStore(const std::filesystem::path& path) {
		store         = std::make_unique<ProgramStore>();
		auto programs = store->Open(path);
		size_t queued = 0;
		for (auto& program: programs) {
			auto job   = std::make_unique<CompileJob>();
			job->key   = {.stage           = program.stage,
			              .hash            = program.hash,
			              .user_data_count = program.user_data_count,
			              .static_state    = std::move(program.static_state)};
			job->stage = program.stage;
			switch (program.stage) {
				case ShaderType::Pixel:
					job->pixel = LoadInputInfo<ShaderPixelInputInfo>(program.input_info);
					break;
				case ShaderType::Compute:
					job->compute = LoadInputInfo<ShaderComputeInputInfo>(program.input_info);
					break;
				case ShaderType::Vertex:
				case ShaderType::Mesh:
				case ShaderType::Local:
				case ShaderType::TessellationControl:
				case ShaderType::TessellationEvaluation:
					job->vertex = LoadInputInfo<ShaderVertexInputInfo>(program.input_info);
					break;
				default: break;
			}
			if (job->vertex == nullptr && job->pixel == nullptr && job->compute == nullptr) {
				continue;
			}
			if ((job->vertex != nullptr &&
			     (job->vertex->resources_num < 0 ||
			      job->vertex->resources_num > ShaderVertexInputInfo::RES_MAX ||
			      job->vertex->buffers_num < 0 ||
			      job->vertex->buffers_num > ShaderVertexInputInfo::RES_MAX)) ||
			    (job->pixel != nullptr &&
			     job->pixel->input_num > std::size(job->pixel->interpolator_settings))) {
				continue;
			}
			std::vector<uint32_t> static_state;
			if (job->vertex != nullptr) {
				BuildStageStaticKey(*job->vertex, static_state);
			} else if (job->pixel != nullptr) {
				BuildStageStaticKey(*job->pixel, static_state);
			} else {
				BuildStageStaticKey(*job->compute, static_state);
			}
			if (static_state != job->key.static_state) {
				continue;
			}
			job->code                   = std::move(program.code);
			job->back_code              = std::move(program.back_code);
			job->params.code            = job->code;
			job->params.back_code       = job->back_code;
			job->params.user_data       = program.user_data;
			job->params.user_data_count = program.user_data_count;
			job->params.hash            = program.hash;
			job->push_data              = UnpackLegacyWindow(program.push_data_cursor);
			job->specialization         = std::move(program.specialization);
			job->stored                 = true;
			if (job->specialization.has_value()) {
				store_specializations[job->key].push_back(*job->specialization);
			}
			owner.LockPrograms();
			in_flight[job->key]++;
			owner.UnlockPrograms();
			{
				std::lock_guard lock(job_mutex);
				jobs.push_back(std::move(job));
			}
			queued++;
		}
		job_available.notify_all();
		PipelineCacheLog("Shader program store: {} programs from {} queued for compilation", queued,
		                 Common::PathToString(path));
	}

	void StartWorkers() {
		for (uint32_t i = 0; i < CompileWorkers; i++) {
			workers.emplace_back([this](const std::stop_token& stop) { CompileWorker(stop); });
		}
	}

	void StopWorkers() {
		{
			std::lock_guard lock(job_mutex);
			stopping = true;
		}
		job_available.notify_all();
		workers.clear();
	}
};

ShaderModule PipelineCache::BuildModule(
    const ProgramKey& key, ShaderRecompiler::CompileOptions options,
    ShaderRecompiler::TranslateResult translated,
    const ShaderRecompiler::IR::ResourceSpecialization& specialization,
    ShaderRecompiler::IR::PushData::Window push_data, std::span<const uint32_t> function_code,
    std::vector<uint32_t>& spirv_out) const {
	FrameBreakdown::Timer compile_timer(FrameBreakdown::g_counters.compile_ns);
	FrameBreakdown::Add(FrameBreakdown::g_counters.compile_count);
	Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::ShadersCompiled,
	                                         Common::DebugCounters::Counter::ShaderCompileNs,
	                                         Common::DebugCounters::Peak::ShaderCompileNs);
	const auto profile = SpirvProfile(m_graphics);
	const auto* stage_name = ShaderRecompiler::StageName(key.stage);
	options.profile = &profile;
	auto result = ShaderRecompiler::CompileProgram(std::move(translated), options, specialization,
	                                               push_data);
	// KYTY_DBG_SPIRV_OVERRIDE=<hex hash>=<file.spv>: compile that SPIR-V for the shader instead
	// (a hand-edited or spirv-opt'ed dump of it, to try code-gen changes with isa-bench.ps1).
	if (const char* override_spec = std::getenv("KYTY_DBG_SPIRV_OVERRIDE"); override_spec != nullptr) {
		char*      end  = nullptr;
		const auto hash = std::strtoull(override_spec, &end, 16);
		if (end != override_spec && *end == '=' && hash == options.shader_hash) {
			std::ifstream file(end + 1, std::ios::binary | std::ios::ate);
			const auto    bytes = file ? file.tellg() : std::streampos {0};
			file.seekg(0);
			std::vector<uint32_t> words(bytes > 0 ? static_cast<size_t>(bytes) / sizeof(uint32_t) : 0, 0u);
			file.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(words.size() * 4u));
			if (!words.empty()) {
				std::printf("NHL27SPIRVOVERRIDE hash=%016llx words=%zu\n",
				            static_cast<unsigned long long>(hash), words.size());
				result.spirv = std::move(words);
			}
		}
	}
	if (ShaderRecompiler::Spirv::HalfVectorEnabled()) {
		// KYTY_HALF_VECTOR=1: 16-bit lane reads/writes as f16vec2 operations (experiment).
		ShaderRecompiler::Spirv::HalfLaneStats half_stats;
		const auto rewrites = ShaderRecompiler::Spirv::RewriteHalfLanes(result.spirv, &half_stats);
		static std::atomic<uint32_t> half_shaders {0};
		if (rewrites != 0 && half_shaders.fetch_add(1, std::memory_order_relaxed) < 256u) {
			std::printf("NHL27HALF: %s 0x%016" PRIx64 " reads=%u shuffles=%u writes=%u\n",
			            stage_name, options.shader_hash, half_stats.reads, half_stats.shuffles,
			            half_stats.writes);
		}
	}
	if (ShaderRecompiler::Spirv::LaneRegionsEnabled() && std::strcmp(stage_name, "ps") != 0) {
		// KYTY_LANE_REGIONS=1: exec-guarded runs of work as real if-blocks merged with OpPhi.
		// Not for pixel shaders: the Oct 17 A/B made draw f2e5 ~2x slower with them.
		ShaderRecompiler::Spirv::LaneRegionStats region_stats;
		const auto regions = ShaderRecompiler::Spirv::RewriteLaneRegions(result.spirv, &region_stats);
		static std::atomic<uint32_t> region_shaders {0};
		if (regions != 0 && region_shaders.fetch_add(1, std::memory_order_relaxed) < 256u) {
			std::printf("NHL27REGION: %s 0x%016" PRIx64 " regions=%u moved=%u phis=%u\n", stage_name,
			            options.shader_hash, region_stats.regions, region_stats.moved, region_stats.phis);
		}
	}
	if (ShaderRecompiler::Spirv::LaneDemandEnabled()) {
		// KYTY_LANE_DEMAND=1: drop select(exec, new, old) whose old lanes are never observed.
		ShaderRecompiler::Spirv::LaneDemandStats lane_stats;
		const auto removed = ShaderRecompiler::Spirv::RewriteLaneDemand(result.spirv, &lane_stats);
		static std::atomic<uint32_t> lane_shaders {0};
		if (removed != 0 && lane_shaders.fetch_add(1, std::memory_order_relaxed) < 256u) {
			std::printf("NHL27LANE: %s 0x%016" PRIx64 " selects=%u removed=%u\n", stage_name,
			            options.shader_hash, lane_stats.selects, lane_stats.removed);
		}
	}

	auto info = std::move(result.program).TakeCompiledInfo();
	// The same inputs give the same module id across runs.
	ShaderRecompiler::IR::Writer inputs;
	ShaderRecompiler::IR::IoAll(inputs, key.stage, key.hash, key.user_data_count, key.static_state,
	                            info.bindings.push_data_start_dword, specialization);
	inputs.Raw(function_code.data(), function_code.size_bytes());
	const auto id = XXH3_64bits(inputs.bytes.data(), inputs.bytes.size());

	static const bool all_spirv = std::getenv("KYTY_DBG_DUMP_ALL_SPIRV") != nullptr;
	if (all_spirv || Config::GraphicsDebugDumpEnabled() || ForceDumpShader(key.hash)) {
		DumpShader(result.spirv, fmt::format("{}_{:016x}_{:016x}.spv", stage_name, key.hash, id));
	}
	if (ForceDumpShader(key.hash) && !result.decoded_dump.empty()) {
		const auto path = Config::GetShaderLogFolder() /
		                  fmt::format("ir_{}_{:016x}_{:016x}.txt", stage_name, key.hash, id);
		Common::File::CreateDirectories(path.parent_path());
		Common::File file(path);
		if (!file.IsInvalid()) {
			file.Write(result.decoded_dump.data(), result.decoded_dump.size());
			file.Write(result.ir_dump.data(), result.ir_dump.size());
		}
	}
	ValidateShaderSpirv(stage_name, key.hash, result.spirv, profile.maintenance8);
	spirv_out = std::move(result.spirv);
	ShaderModule module {
	    .id             = id,
	    .info           = std::move(info),
	    .specialization = specialization,
	    .function_code  = {function_code.begin(), function_code.end()},
	};
	CompilePipelineModule(m_graphics, module, spirv_out);
	if (key.stage == ShaderType::Pixel &&
	    options.input_info.pixel->parameter_mode == ShaderPixelParameterMode::Rectangle) {
		module.rect_parameters = RectListParameters(*options.input_info.pixel, module.info);
	} else if (key.stage == ShaderType::Mesh) {
		module.mesh_task = options.input_info.vertex->indirect_draw;
	}
	return module;
}

ShaderModule& PipelineCache::CompileModule(Program& program, const ProgramKey& key,
                                           ShaderRecompiler::CompileOptions options,
                                           ShaderRecompiler::TranslateResult translated,
                                           ShaderRecompiler::IR::PushData::Window push_data) {
	std::vector<uint32_t> spirv;
	auto& module = program.modules.emplace_back(BuildModule(
	    key, options, std::move(translated), program.specialization, push_data,
	    program.FunctionCode(), spirv));
	m_compiled[static_cast<size_t>(key.stage)]++;
	std::printf("Shaders: VS %u | PS %u | CS %u | GS %u | LS %u | HS %u | TES %u\n",
	            m_compiled[static_cast<size_t>(ShaderType::Vertex)],
	            m_compiled[static_cast<size_t>(ShaderType::Pixel)],
	            m_compiled[static_cast<size_t>(ShaderType::Compute)],
	            m_compiled[static_cast<size_t>(ShaderType::Mesh)],
	            m_compiled[static_cast<size_t>(ShaderType::Local)],
	            m_compiled[static_cast<size_t>(ShaderType::TessellationControl)],
	            m_compiled[static_cast<size_t>(ShaderType::TessellationEvaluation)]);
	// Programs with GPU-selected calls depend on their callees' current code.
	if (program.call_source == nullptr) {
		StoreModule(key, program, module, spirv);
	}
	return module;
}

// Resolves a stage ahead of execution: only programs and permutations that exist, into the
// storage of the resolution, reading guest memory through its log.
template <typename InputInfo>
const ShaderModule* PipelineCache::GetProgramAhead(const ShaderParams& params, InputInfo& input_info,
                                                   ShaderRecompiler::IR::PushData::Window& push_data,
                                                   ProgramResolution& ahead) {
	constexpr bool compute = std::is_same_v<InputInfo, ShaderComputeInputInfo>;
	const auto     stage   = ProgramStage(input_info);
	const auto     make_lookup_key = [&] {
		m_lookup_key.stage           = stage;
		m_lookup_key.hash            = params.hash;
		m_lookup_key.user_data_count = params.user_data_count;
		BuildStageStaticKey(input_info, m_lookup_key.static_state);
	};
	make_lookup_key();
	auto&    mru   = m_ahead_sources[static_cast<size_t>(stage)];
	Program* found = nullptr;
	if (mru[0].key != nullptr && *mru[0].key == m_lookup_key) {
		found = mru[0].source;
	} else if (mru[1].key != nullptr && *mru[1].key == m_lookup_key) {
		std::swap(mru[0], mru[1]);
		found = mru[0].source;
	} else if (const auto entry = m_program_cache.find(m_lookup_key); entry != m_program_cache.end()) {
		found  = &entry->second;
		mru[1] = mru[0];
		mru[0] = {&entry->first, found};
	}
	// Compute programs are compiled by the execution thread itself.
	if constexpr (!compute) {
		if (m_compiler && found == nullptr && ahead.stages != ProgramResolution::MaxStages) {
			m_compiler->QueueCompile(m_lookup_key, params, input_info, push_data, nullptr);
		}
	}
	// Experiment DrawResolver: the other draw resolver materializes this program; wait for it
	// without the lock (a busy entry would leave the draw to the execution thread).
	if constexpr (!compute) {
		if (found != nullptr && found->busy.load(std::memory_order_acquire) &&
		    Common::Experiments::Enabled(Common::Experiments::DrawResolver)) {
			const auto& waited = *found;
			UnlockPrograms();
			while (waited.busy.load(std::memory_order_acquire)) {
				Common::SpinPause();
			}
			LockPrograms();
			return GetProgramAhead(params, input_info, push_data, ahead);
		}
	}
	// SWAPPC programs link the functions they call from guest memory: the execution thread
	// resolves them.
	if (found == nullptr || ahead.stages == ProgramResolution::MaxStages ||
	    found->call_source || found->skip_dispatch ||
	    found->busy.load(std::memory_order_acquire)) {
		ahead.reads.Fail();
		return nullptr;
	}
	const auto stage_index    = ahead.stages++;
	auto&      resources      = ahead.resources[stage_index];
	auto&      specialization = ahead.specializations[stage_index];
	auto&      source         = *found;
	ShaderRecompiler::IR::SrtRuntime runtime {
	    .user_data                  = std::span(params.user_data).first(params.user_data_count),
	    .shader_base                = params.Base(),
	    .read_memory                = ReadAheadPlain,
	    .userdata                   = &ahead.reads,
	    .read_specialization_memory = ReadAheadStrict,
	    .specialization_cache       = Common::RuntimeFlags::Current().resource_spec_cache
	                                      ? &source.specialization_cache
	                                      : nullptr,
	};
	if constexpr (compute) {
		runtime.workgroup_counts      = input_info.workgroup_counts;
		runtime.indirect_args_address = input_info.indirect_args_address;
	}
	runtime.batch_reads =
	    m_env_batch_reads || Common::Experiments::Enabled(Common::Experiments::SrtBatchReads);
	bool materialized = false;
	if (Common::Experiments::Enabled(Common::Experiments::AheadUnlocked)) {
		source.busy.store(true, std::memory_order_release);
		UnlockPrograms();
		{
			const PlanFlagGuard plan_guard(source.plan_busy.flag);
			materialized = ShaderRecompiler::IR::MaterializeResources(source.resource_plan, runtime,
			                                                          resources, specialization);
		}
		LockPrograms();
		source.busy.store(false, std::memory_order_release);
	} else {
		const PlanFlagGuard plan_guard(source.plan_busy.flag);
		materialized = ShaderRecompiler::IR::MaterializeResources(source.resource_plan, runtime,
		                                                          resources, specialization);
	}
	if (!materialized) {
		ahead.reads.Fail();
		return nullptr;
	}
	const auto matches = [&](const ShaderModule& candidate) {
		const auto& layout = candidate.info.bindings;
		return layout.push_data_start_dword ==
		           push_data.StartFor(layout.ShaderDataDwords(), candidate.info.stage) &&
		       candidate.specialization == specialization;
	};
	auto permutation = source.modules.end();
	if (source.ahead_module < source.modules.size() &&
	    matches(source.modules[source.ahead_module])) {
		permutation = source.modules.begin() + static_cast<ptrdiff_t>(source.ahead_module);
	} else {
		permutation = std::ranges::find_if(source.modules, matches);
		if (permutation != source.modules.end()) {
			source.ahead_module = static_cast<size_t>(permutation - source.modules.begin());
		}
	}
	if (permutation == source.modules.end()) {
		if constexpr (!compute) {
			if (m_compiler) {
				make_lookup_key();
				m_compiler->QueueCompile(m_lookup_key, params, input_info, push_data,
				                         &specialization);
			}
		}
		ahead.reads.Fail();
		return nullptr;
	}
	input_info.stage = {.module = &*permutation, .resources = &resources};
	permutation->info.bindings.AdvancePushData(push_data, permutation->info.stage);
	return &*permutation;
}

// KYTY_PROGRAM_LOCK_SPLIT: GetProgramAhead that takes the program lock itself and releases it
// while walking shader tables, holding only the program's plan lock.
template <typename InputInfo>
const ShaderModule* PipelineCache::GetProgramAheadUnlocked(
    const ShaderParams& params, InputInfo& input_info,
    ShaderRecompiler::IR::PushData::Window& push_data, ProgramResolution& ahead) {
	const auto stage             = ProgramStage(input_info);
	m_ahead_key.stage            = stage;
	m_ahead_key.hash             = params.hash;
	m_ahead_key.user_data_count  = params.user_data_count;
	BuildStageStaticKey(input_info, m_ahead_key.static_state);
	struct ProgramsScope {
		PipelineCache& cache;
		bool           locked = false;
		void           Lock() {
			cache.LockPrograms();
			locked = true;
		}
		void Unlock() {
			cache.UnlockPrograms();
			locked = false;
		}
		~ProgramsScope() {
			if (locked) Unlock();
		}
	} programs_scope {*this};
	programs_scope.Lock();
	const auto entry = m_program_cache.find(m_ahead_key);
	if (m_compiler && entry == m_program_cache.end() &&
	    ahead.stages != ProgramResolution::MaxStages) {
		m_compiler->QueueCompile(m_ahead_key, params, input_info, push_data, nullptr);
	}
	if (entry == m_program_cache.end() || ahead.stages == ProgramResolution::MaxStages ||
	    entry->second.call_source || entry->second.skip_dispatch ||
	    entry->second.busy.load(std::memory_order_acquire) ||
	    entry->second.plan_busy.flag.test_and_set(std::memory_order_acquire)) {
		ahead.reads.Fail();
		return nullptr;
	}
	Program& source = entry->second;
	programs_scope.Unlock();
	const auto stage_index    = ahead.stages++;
	auto&      resources      = ahead.resources[stage_index];
	auto&      specialization = ahead.specializations[stage_index];
	ShaderRecompiler::IR::SrtRuntime runtime {
	    .user_data                  = std::span(params.user_data).first(params.user_data_count),
	    .shader_base                = params.Base(),
	    .read_memory                = ReadAheadPlain,
	    .userdata                   = &ahead.reads,
	    .read_specialization_memory = ReadAheadStrict,
	    .specialization_cache       = Common::RuntimeFlags::Current().resource_spec_cache
	                                      ? &source.specialization_cache
	                                      : nullptr,
	};
	runtime.batch_reads =
	    m_env_batch_reads || Common::Experiments::Enabled(Common::Experiments::SrtBatchReads);
	bool materialized = false;
	{
		struct PlanRelease {
			std::atomic_flag& flag;
			~PlanRelease() { flag.clear(std::memory_order_release); }
		} plan_release {source.plan_busy.flag};
		materialized = ShaderRecompiler::IR::MaterializeResources(source.resource_plan, runtime,
		                                                          resources, specialization);
	}
	if (!materialized) {
		ahead.reads.Fail();
		return nullptr;
	}
	programs_scope.Lock();
	const auto permutation = std::ranges::find_if(source.modules, [&](const ShaderModule& candidate) {
		const auto& layout = candidate.info.bindings;
		return layout.push_data_start_dword ==
		           push_data.StartFor(layout.ShaderDataDwords(), candidate.info.stage) &&
		       candidate.specialization == specialization;
	});
	if (permutation == source.modules.end()) {
		if (m_compiler) {
			m_compiler->QueueCompile(m_ahead_key, params, input_info, push_data, &specialization);
		}
		ahead.reads.Fail();
		return nullptr;
	}
	input_info.stage = {.module = &*permutation, .resources = &resources};
	permutation->info.bindings.AdvancePushData(push_data, permutation->info.stage);
	return &*permutation;
}

template <typename InputInfo>
const ShaderModule* PipelineCache::GetProgram(const ShaderParams& params, InputInfo& input_info,
                                              ShaderRecompiler::IR::PushData::Window& push_data,
                                              bool                                    lock_held) {
	if (!lock_held) {
		const ProgramLockGuard lock(m_program_lock);
		return GetProgram(params, input_info, push_data, true);
	}
	const auto stage = ProgramStage(input_info);

	// NHL debugging: shaders whose CFG build failed under KYTY_DBG_SKIP_BAD_SHADERS=1.
	if (!m_failed_shaders.empty()) {
		if (const auto failed = m_failed_shaders.find(params.hash); failed != m_failed_shaders.end()) {
			if (failed->second++ < 4u) {
				std::printf("NHL26DBG: skipping use of shader 0x%016" PRIx64
				            " (CFG build failed)\n",
				            params.hash);
				std::fflush(stdout);
			}
			return nullptr;
		}
	}

	ApplyExperiments();
	BufferCache::NoteReadbackShader(params.hash);
	const auto user_data         = std::span(params.user_data).first(params.user_data_count);
	const auto make_lookup_key   = [&] {
		m_lookup_key.stage           = stage;
		m_lookup_key.hash            = params.hash;
		m_lookup_key.user_data_count = params.user_data_count;
		BuildStageStaticKey(input_info, m_lookup_key.static_state);
	};
	// Diagnostics (KYTY_SPECULATE_DIRTY_READS stats): which shader the following guest reads serve.
	Libs::LibKernel::Memory::SetReadContext(params.hash);
	make_lookup_key();
	static const bool reuse_enabled = [] {
		const char* value = std::getenv("KYTY_PROGRAM_RESOURCE_CACHE");
		return value != nullptr && value[0] == '1' && value[1] == 0;
	}();
	++m_lookups;
	auto&    last  = m_last_sources[static_cast<size_t>(stage)];
	Program* entry = nullptr;
	if (reuse_enabled && last.key != nullptr && *last.key == m_lookup_key) {
		entry = last.source;
		++m_source_hits;
	} else if (auto found = m_program_cache.find(m_lookup_key); found != m_program_cache.end()) {
		entry = &found->second;
		last  = {&found->first, entry};
	}
	// Experiments AheadUnlocked / ComputeUnlocked: another thread materializes this entry
	// without the lock; wait without it, then look up again.
	if (entry != nullptr && entry->busy.load(std::memory_order_acquire)) {
		UnlockPrograms();
		while (entry->busy.load(std::memory_order_acquire)) {
			Common::SpinPause();
		}
		LockPrograms();
		return GetProgram(params, input_info, push_data, true);
	}
	const auto                       runtime_flags = Common::RuntimeFlags::Current();
	ShaderRecompiler::IR::SrtRuntime runtime {
	    .user_data                  = user_data,
	    .shader_base                = params.Base(),
	    .read_memory                = runtime_flags.shader_clean_reads ? ReadShaderOrdinaryBacking : nullptr,
	    .read_specialization_memory = ReadShaderGuestMemory,
	    .try_read_memory_span       = runtime_flags.srt_scalar_batch
	                                      ? (runtime_flags.shader_clean_reads ? PeekShaderCleanSpan
	                                                                          : ReadShaderNativeSpan)
	                                      : nullptr,
	    .try_read_specialization_span =
	        runtime_flags.srt_scalar_batch ? PeekShaderCleanSpan : nullptr,
	    .image_heap = m_image_heap,
	};
	if constexpr (std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
		runtime.workgroup_counts      = input_info.workgroup_counts;
		runtime.indirect_args_address = input_info.indirect_args_address;
	}
	if (m_replaying != nullptr) {
		runtime.read_memory                  = ReplayRawWords;
		runtime.read_specialization_memory   = ReplayCleanWords;
		runtime.userdata                     = const_cast<PipelineRecord::Program*>(m_replaying);
		runtime.try_read_memory_span         = nullptr;
		runtime.try_read_specialization_span = nullptr;
	}
	const bool memo_enabled =
	    reuse_enabled && m_replaying == nullptr && !runtime_flags.resource_memo_bypass;
	runtime.batch_reads = m_batch_reads;
	const auto refresh  = [&](Program& source, bool& reused) {
		const PlanFlagGuard plan_guard(source.plan_busy.flag);
		const auto begin = m_resource_timing ? std::chrono::steady_clock::now()
		                                     : std::chrono::steady_clock::time_point {};
		auto observed_runtime                 = runtime;
		observed_runtime.specialization_cache = runtime_flags.resource_spec_cache
		                                            ? &source.specialization_cache
		                                            : nullptr;
		observed_runtime.allow_compiled = m_replaying == nullptr;
		observed_runtime.delta =
		    runtime_flags.srt_compiled && m_replaying == nullptr ? &source.delta : nullptr;
		bool ok = source.resource_memo.Refresh(source.resource_plan, observed_runtime,
		                                       source.resources, source.specialization,
		                                       memo_enabled, reused);
		if (!ok && m_replaying == nullptr) {
			auto reference                 = runtime;
			reference.allow_compiled       = false;
			reference.delta                = nullptr;
			reference.specialization_cache = nullptr;
			ok = ShaderRecompiler::IR::MaterializeResources(source.resource_plan, reference,
			                                                source.resources, source.specialization);
			reused = false;
			static std::atomic<uint32_t> logged {0};
			if (logged.fetch_add(1, std::memory_order_relaxed) < 32u) {
				std::printf("NHL27GTAPORT: materialization failed shader=0x%016" PRIx64
				            " stage=%u user_data=%u reference_walker=%s\n",
				            params.hash, static_cast<unsigned>(stage), params.user_data_count,
				            ok ? "ok" : "failed");
				std::fflush(stdout);
			}
		}
		if (m_resource_timing) {
			source.refresh_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
			                         std::chrono::steady_clock::now() - begin)
			                         .count();
			++source.refresh_calls;
			source.refresh_hits += reused;
		}
		if (!ok && m_replaying == nullptr) EXIT("Resource materialization failed\n");
		return ok;
	};
	const auto native_plan_safe = [&](const ShaderRecompiler::IR::ResourcePlan& plan) {
		if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
			if (input_info.native_draw.Enabled()) {
				for (const auto& value: plan.value_storage) {
					if (value.GetOpcode() != ShaderRecompiler::IR::ValueOpcode::GetUserData) continue;
					const auto reg = ShaderRecompiler::IR::RegIndex(value.Arg(0).ScalarRegister());
					if (std::ranges::find(input_info.native_draw.registers, reg) !=
					    input_info.native_draw.registers.end()) {
						return false;
					}
				}
			}
		}
		return true;
	};
	const auto check_native_plan = [&](Program& source) {
		if (reuse_enabled && source.native_plan_checked) return source.native_plan_allowed;
		const bool allowed = native_plan_safe(source.resource_plan);
		if (reuse_enabled) {
			source.native_plan_checked = true;
			source.native_plan_allowed = allowed;
		}
		return allowed;
	};
	const auto permutation_matches = [&](const Program& source, const ShaderModule& candidate) {
		const auto& layout = candidate.info.bindings;
		return layout.push_data_start_dword ==
		           push_data.StartFor(layout.ShaderDataDwords(), candidate.info.stage) &&
		       candidate.specialization == source.specialization &&
		       (!source.call_source ||
		        std::ranges::equal(candidate.function_code, source.FunctionCode()));
	};
	bool source_changed = false;
	if (entry != nullptr && entry->call_source) {
		source_changed = entry->RefreshCallSource(runtime);
	}
	if (entry != nullptr && !source_changed) {
		if (entry->skip_dispatch) return nullptr;
		if (!check_native_plan(*entry)) return nullptr;
		bool reused    = false;
		bool refreshed = false;
		if (std::is_same_v<InputInfo, ShaderComputeInputInfo> && m_replaying == nullptr &&
		    Common::Experiments::Enabled(Common::Experiments::ComputeUnlocked)) {
			entry->busy.store(true, std::memory_order_release);
			UnlockPrograms();
			refreshed = refresh(*entry, reused);
			LockPrograms();
			entry->busy.store(false, std::memory_order_release);
			make_lookup_key();
		} else {
			refreshed = refresh(*entry, reused);
		}
		if (!refreshed) return nullptr;
		m_resource_hits += reused;
		m_materializations += !reused;
		if (memo_enabled && !reused) {
			++m_resource_misses[static_cast<size_t>(entry->resource_memo.LastMiss())];
		}
		if (reuse_enabled && entry->last_module < entry->modules.size()) {
			const auto& candidate = entry->modules[entry->last_module];
			if (permutation_matches(*entry, candidate)) {
				++m_module_hits;
				input_info.stage = {.module = &candidate, .resources = &entry->resources};
				candidate.info.bindings.AdvancePushData(push_data, candidate.info.stage);
				PrintStats(reuse_enabled);
				return &candidate;
			}
		}
		if (const auto permutation = std::ranges::find_if(
		        entry->modules,
		        [&](const ShaderModule& candidate) { return permutation_matches(*entry, candidate); });
		    permutation != entry->modules.end()) {
			entry->last_module = static_cast<size_t>(permutation - entry->modules.begin());
			input_info.stage   = {.module = &*permutation, .resources = &entry->resources};
			permutation->info.bindings.AdvancePushData(push_data, permutation->info.stage);
			PrintStats(reuse_enabled);
			return &*permutation;
		}
	}

	if (m_compiler && m_compiler->WaitForCompile(m_lookup_key)) {
		return GetProgram(params, input_info, push_data, true);
	}
	auto       options         = MakeCompileOptions(stage, params, input_info);
	const auto push_data_start = push_data;
	ShaderRecompiler::ShaderSource source;
	if (entry == nullptr) {
		if (Config::GraphicsDebugDumpEnabled() || ForceDumpShader(params.hash)) {
			DumpShader(params.code,
			           fmt::format("original/{}_{:016x}.bin", ShaderRecompiler::StageName(stage),
			                       params.hash));
		}
		source = ShaderRecompiler::PrepareShaderSource(params.code, options);
		if (source.unsupported_call_pc != UINT32_MAX) {
			PipelineCacheLog("!!! TEMPORARY COMPUTE DISPATCH SKIP !!! shader=0x{:016x} pc=0x{:08x} "
			                 "reason=unsupported GPU-selected callable target; rendering is incomplete",
			                 params.hash, source.unsupported_call_pc);
			m_program_cache.try_emplace(m_lookup_key).first->second.skip_dispatch = true;
			return nullptr;
		}
	}
	auto* current = entry == nullptr ? &source : entry->call_source.get();
	ShaderRecompiler::TranslateResult translated;
	if (current == nullptr) {
		translated = ShaderRecompiler::TranslateProgram(params.code, options);
	} else if (!current->calls.empty()) {
		if (entry == nullptr) ShaderRecompiler::RefreshShaderSource(*current, runtime);
		translated                      = ShaderRecompiler::TranslateProgram(current->linked->decoded, options);
		translated.program.source_reads = current->reads;
	} else {
		translated = ShaderRecompiler::TranslateProgram(current->decoded, options);
	}
	if (translated.build_failed) {
		m_failed_shaders.emplace(params.hash, 0u);
		return nullptr;
	}
	if (entry == nullptr) {
		auto retained = !source.calls.empty()
		                    ? std::make_unique<ShaderRecompiler::ShaderSource>(std::move(source))
		                    : nullptr;
		const auto found            = m_program_cache.try_emplace(m_lookup_key).first;
		entry                       = &found->second;
		entry->call_source          = std::move(retained);
		entry->resource_plan        = ShaderRecompiler::IR::ExtractResourcePlan(translated.program);
		last                        = {&found->first, entry};
		if (!check_native_plan(*entry)) return nullptr;
		bool reused = false;
		if (!refresh(*entry, reused)) return nullptr;
		++m_materializations;
	} else if (source_changed) {
		entry->resource_plan        = ShaderRecompiler::IR::ExtractResourcePlan(translated.program);
		entry->resource_memo        = ResourceMemo {};
		entry->specialization_cache = {};
		entry->delta                = {};
		entry->native_plan_checked  = false;
		entry->last_module          = std::numeric_limits<size_t>::max();
		if (!check_native_plan(*entry)) return nullptr;
		bool reused = false;
		if (!refresh(*entry, reused)) return nullptr;
		++m_materializations;
		if (const auto permutation = std::ranges::find_if(
		        entry->modules,
		        [&](const ShaderModule& candidate) { return permutation_matches(*entry, candidate); });
		    permutation != entry->modules.end()) {
			entry->last_module = static_cast<size_t>(permutation - entry->modules.begin());
			input_info.stage   = {.module = &*permutation, .resources = &entry->resources};
			permutation->info.bindings.AdvancePushData(push_data, permutation->info.stage);
			return &*permutation;
		}
	}

	PipelineRecord::Program recorded;
	bool recording = m_record != nullptr && m_record->IsOpen() && m_replaying == nullptr &&
	                 PipelineRecord::IsRecordableStage(stage) && !entry->call_source;
	if (recording) {
		recorded.stage            = stage;
		recorded.hash             = params.hash;
		recorded.shader_base      = params.Base();
		recorded.push_data_cursor = PackLegacyWindow(push_data);
		recorded.code.assign(params.code.begin(), params.code.end());
		recorded.back_code.assign(params.back_code.begin(), params.back_code.end());
		recorded.user_data.assign(user_data.begin(), user_data.end());
		if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
			recorded.vertex = input_info;
		} else if constexpr (std::is_same_v<InputInfo, ShaderPixelInputInfo>) {
			recorded.pixel = input_info;
		} else {
			recorded.compute = input_info;
		}
		auto capture_runtime                       = runtime;
		capture_runtime.userdata                   = &recorded;
		capture_runtime.read_memory                = runtime.read_memory == ReadShaderOrdinaryBacking
		                                                 ? CaptureOrdinaryBackingWords
		                                                 : CaptureRawWords;
		capture_runtime.read_specialization_memory = CaptureCleanWords;
		capture_runtime.try_read_memory_span       = runtime.try_read_memory_span != nullptr
		                                                 ? (runtime.try_read_memory_span == ReadShaderNativeSpan
		                                                        ? CaptureShaderSpan<false, true>
		                                                        : CaptureShaderSpan<false>)
		                                                 : nullptr;
		capture_runtime.try_read_specialization_span =
		    runtime.try_read_specialization_span != nullptr ? CaptureShaderSpan<true> : nullptr;
		ShaderRecompiler::IR::ResourceSnapshot       captured;
		ShaderRecompiler::IR::ResourceSpecialization captured_specialization;
		const PlanFlagGuard                          plan_guard(entry->plan_busy.flag);
		recording = ShaderRecompiler::IR::MaterializeResources(entry->resource_plan, capture_runtime,
		                                                       captured, captured_specialization) &&
		            captured_specialization == entry->specialization;
	}
	auto& module       = CompileModule(*entry, m_lookup_key, options, std::move(translated), push_data);
	entry->last_module = entry->modules.size() - 1;
	if (recording) {
		m_record_ordinals[module.id] = m_record->AppendProgram(recorded);
	}
	if (m_compiler && !entry->call_source) {
		m_compiler->Store(m_lookup_key, params, input_info, push_data_start, module.specialization);
	}
	input_info.stage = {.module = &module, .resources = &entry->resources};
	module.info.bindings.AdvancePushData(push_data, module.info.stage);
	return &module;
}

uint32_t PipelineCache::RecordOrdinal(uint64_t id) const {
	const auto found = m_record_ordinals.find(id);
	return found == m_record_ordinals.end() ? PipelineRecord::NoProgram : found->second;
}

void PipelineCache::PrintStats(bool enabled) {
	static const bool stats = [] {
		const char* value = std::getenv("KYTY_PERF_STATS");
		return value != nullptr && value[0] == '1';
	}();
	if ((!stats && !m_resource_timing) || (m_lookups & 16383u) != 0) return;
	const auto now = std::chrono::steady_clock::now();
	if (now - m_last_stats < std::chrono::seconds(5)) return;
	if (stats) std::printf("NHL27PROGRAM: cache=%d m_lookups=%llu m_source_hits=%llu m_resource_hits=%llu materialize=%llu perm_hits=%llu\n",
	    enabled, static_cast<unsigned long long>(m_lookups), static_cast<unsigned long long>(m_source_hits),
	    static_cast<unsigned long long>(m_resource_hits), static_cast<unsigned long long>(m_materializations),
	    static_cast<unsigned long long>(m_module_hits));
	if (stats) {
		const auto spec = ShaderRecompiler::IR::GetResourceSpecializationCacheStats();
		std::printf("NHL27SPECCACHE: enabled=%d calls=%llu buffers=%llu/%llu images=%llu/%llu indirect_uncached=%llu\n",
		    Common::RuntimeFlags::Current().resource_spec_cache,
		    static_cast<unsigned long long>(spec.calls),
		    static_cast<unsigned long long>(spec.buffer_hits), static_cast<unsigned long long>(spec.buffer_misses),
		    static_cast<unsigned long long>(spec.image_hits), static_cast<unsigned long long>(spec.image_misses),
		    static_cast<unsigned long long>(spec.indirect_uncached));
	}
	if (stats && enabled) {
		std::printf("NHL27PROGRAMMISS: cold=%llu base=%llu regs=%llu groups=%llu read_failed=%llu memory_changed=%llu\n",
		    static_cast<unsigned long long>(m_resource_misses[static_cast<size_t>(ResourceMemo::Miss::Cold)]),
		    static_cast<unsigned long long>(m_resource_misses[static_cast<size_t>(ResourceMemo::Miss::ShaderBase)]),
		    static_cast<unsigned long long>(m_resource_misses[static_cast<size_t>(ResourceMemo::Miss::Registers)]),
		    static_cast<unsigned long long>(m_resource_misses[static_cast<size_t>(ResourceMemo::Miss::Workgroups)]),
		    static_cast<unsigned long long>(m_resource_misses[static_cast<size_t>(ResourceMemo::Miss::ReadFailed)]),
		    static_cast<unsigned long long>(m_resource_misses[static_cast<size_t>(ResourceMemo::Miss::MemoryChanged)]));
		if (ResourceMissDiag::Enabled()) {
			auto& d = ResourceMissDiag::Get();
			const auto get = [](const std::atomic<uint64_t>& v) {
				return static_cast<unsigned long long>(v.load(std::memory_order_relaxed));
			};
			std::printf("NHL27MISSDIAG: misses=%llu changed=1:%llu,2:%llu,3-4:%llu,5+:%llu same: images=%llu samplers=%llu "
			            "buffers=%llu buffers_ignoring_base=%llu flat_srt=%llu spec=%llu fill=%llu "
			            "all_but_buffer_base=%llu identical=%llu first_reg:",
			    get(d.misses), get(d.changed[0]), get(d.changed[1]), get(d.changed[2]), get(d.changed[3]),
			    get(d.same_images), get(d.same_samplers), get(d.same_buffers), get(d.same_buffers_masked),
			    get(d.same_flat), get(d.same_spec), get(d.same_fill), get(d.all_but_buffer_base), get(d.identical));
			for (size_t i = 0; i < d.first_index.size(); ++i) {
				if (get(d.first_index[i]) != 0) std::printf(" %zu=%llu", i, get(d.first_index[i]));
			}
			std::printf("\n");
		}
		const auto reuse_trace = GetResourceReuseTraceStats();
		if (reuse_trace.checked != 0 || reuse_trace.evictions != 0) {
			std::printf("NHL27REUSETRACE: evictions=%llu checked=%llu register_recur=%llu distance16=%llu distance32=%llu distance64=%llu distance128=%llu\n",
			    static_cast<unsigned long long>(reuse_trace.evictions), static_cast<unsigned long long>(reuse_trace.checked),
			    static_cast<unsigned long long>(reuse_trace.matched), static_cast<unsigned long long>(reuse_trace.distance16),
			    static_cast<unsigned long long>(reuse_trace.distance32), static_cast<unsigned long long>(reuse_trace.distance64),
			    static_cast<unsigned long long>(reuse_trace.distance128));
		}
		const auto tape = ShaderRecompiler::IR::GetSrtTapeStats();
		const auto filter = GetResourceHashFilterStats();
		if (filter.eligible != 0) {
			std::printf("NHL27RESOURCEFILTER: eligible=%llu rejected=%llu hash_match=%llu\n",
			    static_cast<unsigned long long>(filter.eligible),
			    static_cast<unsigned long long>(filter.rejected),
			    static_cast<unsigned long long>(filter.matched));
		}
		std::printf("NHL27SRTTAPE: runs=%llu failed=%llu walker=%llu built=%llu unsupported=%llu ops=%llu cfg_roots=%llu cfg_fallback=%llu cfg_checked=%llu cfg_matched=%llu cfg_mismatch=%llu cfg_inconclusive=%llu trace_hits=%llu trace_misses=%llu trace_recorded=%llu\n",
		    static_cast<unsigned long long>(tape.runs),
		    static_cast<unsigned long long>(tape.failed),
		    static_cast<unsigned long long>(tape.walker),
		    static_cast<unsigned long long>(tape.built),
		    static_cast<unsigned long long>(tape.unsupported),
		    static_cast<unsigned long long>(tape.ops),
		    static_cast<unsigned long long>(tape.cfg_runs),
		    static_cast<unsigned long long>(tape.cfg_fallback),
		    static_cast<unsigned long long>(tape.cfg_checked),
		    static_cast<unsigned long long>(tape.cfg_matched),
		    static_cast<unsigned long long>(tape.cfg_mismatch),
		    static_cast<unsigned long long>(tape.cfg_inconclusive),
		    static_cast<unsigned long long>(tape.cfg_trace_hits),
		    static_cast<unsigned long long>(tape.cfg_trace_misses),
		    static_cast<unsigned long long>(tape.cfg_trace_recorded));
	}
	if (m_resource_timing) {
		std::vector<std::pair<const ProgramKey*, Program*>> measured;
		uint64_t total_ns = 0;
		for (auto& [key, source]: m_program_cache) {
			total_ns += source.refresh_ns;
			if (source.refresh_calls != 0) measured.emplace_back(&key, &source);
		}
		std::ranges::sort(measured, {}, [](const auto& item) {
			return UINT64_MAX - item.second->refresh_ns;
		});
		std::printf("NHL27RESOURCE: window=%.2f s refresh=%.2f ms sources=%zu\n",
		    std::chrono::duration<double>(now - m_last_stats).count(), total_ns / 1e6, measured.size());
		for (size_t i = 0; i < std::min<size_t>(15, measured.size()); ++i) {
			const auto& [key, source] = measured[i];
			const auto& plan = source->resource_plan;
			const auto batches = std::ranges::count_if(plan.srt_batch_counts, [](uint32_t count) { return count > 1; });
			std::printf("NHL27RESOURCE: hash=%016llx stage=%u ms=%.2f n=%llu hits=%llu avg=%.2f us values=%zu srt=%zu sources=%zu flat=%zu batch_starts=%zu\n",
			    static_cast<unsigned long long>(key->hash), static_cast<unsigned>(key->stage),
			    source->refresh_ns / 1e6, static_cast<unsigned long long>(source->refresh_calls),
			    static_cast<unsigned long long>(source->refresh_hits),
			    source->refresh_ns / 1e3 / source->refresh_calls, plan.value_storage.size(),
			    plan.srt_reads.size(), plan.descriptor_sources.size(), source->resources.flattened_srt.size(), static_cast<size_t>(batches));
		}
		for (const auto& item: measured) {
			item.second->refresh_ns = item.second->refresh_calls = item.second->refresh_hits = 0;
		}
		// Diagnostic A/B control runs on the sole cache-owning GPU thread. Changing
		// policy invalidates memo states and retains compiled shaders/pipelines.
		if (!m_cache_control_file.empty()) {
			unsigned capacity = 0;
			std::ifstream control(m_cache_control_file);
			if (control >> capacity && (capacity == 1 || capacity == 16)) {
				if (capacity != m_cache_control_capacity) {
					size_t changed = 0;
					// The merged resource memo keeps one state per shader; capacity is informational.
					m_cache_control_capacity = capacity;
					std::printf("NHL27RESOURCE: cache_capacity=%u changed=%zu\n", capacity, changed);
				}
				unsigned batch = 0;
				if (control >> batch && batch <= 1 && (batch != m_batch_reads || !m_batch_policy_reported)) {
					m_batch_reads = batch != 0;
					m_batch_policy_reported = true;
					std::printf("NHL27RESOURCE: batch_reads=%u\n", batch);
				}
			}
		}
	}
	m_last_stats = now;
	std::fflush(stdout);
}

// Runtime experiment SrtBatchReads (KYTY_EXPERIMENT_FILE) switches scalar read batching inside
// one match; compiled shaders and pipelines are kept.
void PipelineCache::ApplyExperiments() {
	constexpr uint32_t Bits = Common::Experiments::SrtBatchReads;
	const uint32_t mask = static_cast<uint32_t>(Common::Experiments::Mask() & Bits);
	if (mask == m_applied_experiments) return;
	m_applied_experiments = mask;
	m_batch_reads = m_env_batch_reads || (mask & Common::Experiments::SrtBatchReads) != 0;
	std::printf("NHL27RESOURCE: experiments batch_reads=%d\n", m_batch_reads ? 1 : 0);
}

void PipelineCache::LockPrograms() {
	if (!m_program_lock.test_and_set(std::memory_order_acquire)) {
		return;
	}
	const bool stats = StageStats::Enabled();
	const auto start = stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point {};
	do {
		while (m_program_lock.test(std::memory_order_relaxed)) {
			Common::SpinPause();
		}
	} while (m_program_lock.test_and_set(std::memory_order_acquire));
	if (stats && StageStats::ProgramLockCounter() != StageStats::CounterCount) {
		StageStats::Add(StageStats::ProgramLockCounter(), start);
	}
}
void PipelineCache::UnlockPrograms() { m_program_lock.clear(std::memory_order_release); }

PipelineCache::PipelineCache(GraphicContext&                        graphics,
                             ShaderRecompiler::IR::ImageHeapSource* image_heap,
                             const std::filesystem::path&           shader_store)
    : m_graphics(graphics), m_image_heap(image_heap),
      m_next_driver_cache_save(std::chrono::steady_clock::now() + DriverCacheSaveInterval) {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
	m_lookup_key.static_state.reserve(MaxStaticKeyWords);
	m_ahead_key.static_state.reserve(MaxStaticKeyWords);
	const char* timing = std::getenv("KYTY_PERF_RESOURCE_TIMING");
	m_resource_timing  = timing != nullptr && timing[0] == '1';
	const char* batch  = std::getenv("KYTY_SRT_BATCH_READS");
	m_batch_reads      = Common::Experiments::Enabled(Common::Experiments::SrtBatchReads);
	m_env_batch_reads  = batch != nullptr && batch[0] == '1';
	if (m_resource_timing) {
		if (const char* path = std::getenv("KYTY_RESOURCE_CACHE_CONTROL_FILE")) {
			m_cache_control_file = path;
		}
	}
	m_compiler = std::make_unique<BackgroundCompiler>(*this);
	InitializeDriverCache();
	if (!shader_store.empty()) {
		WarmUp(shader_store);
	} else {
		InitializeShaderRecord();
		const char* pregen = std::getenv("KYTY_SHADER_PREGEN");
		if (const auto title_id = PipelineCacheTitleId();
		    !title_id.empty() && KYTY_BUILD == KYTY_BUILD_RELEASE && Config::PreGenEnabled() &&
		    (pregen == nullptr || pregen[0] != '0')) {
			const std::string_view hash   = KYTY_GIT_HASH;
			const std::string_view shared = KYTY_GIT_SHADER_TREE;
			auto build = shared.empty() ? std::string(std::string_view(KYTY_GIT_REVISION).substr(0, 12))
			                            : "s" + std::string(shared.substr(0, 12));
			if (shared.empty() && hash.ends_with("-dirty")) {
				build += fmt::format("-{:08x}", static_cast<uint32_t>(XXH3_64bits(
				                                    __DATE__ __TIME__, sizeof(__DATE__ __TIME__))));
			}
			const auto       directory  = std::filesystem::path("_PipelineCache");
			const auto       name       = fmt::format("{}.{}.programs", title_id, build);
			constexpr size_t KeptStores = 4;
			std::error_code  error;
			std::vector<std::pair<std::filesystem::file_time_type, std::filesystem::path>> stores;
			for (const auto& file: std::filesystem::directory_iterator(directory, error)) {
				const auto other = file.path().filename().string();
				if (other != name && other.starts_with(title_id + ".") &&
				    other.ends_with(".programs")) {
					stores.emplace_back(file.last_write_time(error), file.path());
				}
			}
			if (stores.size() >= KeptStores) {
				std::ranges::sort(stores, std::greater {},
				                  [](const auto& store) { return store.first; });
				for (size_t index = KeptStores - 1; index < stores.size(); index++) {
					std::filesystem::remove(stores[index].second, error);
				}
			}
			m_compiler->LoadStore(directory / name);
		}
	}
	m_compiler->StartWorkers();
}

PipelineCache::~PipelineCache() {
	if (m_compiler) {
		m_compiler->StopWorkers();
	}
	Save();
	auto destroy = [this](const auto& pipelines) {
		for (const auto& pipeline: pipelines | std::views::values) {
			m_graphics.device.destroyPipeline(pipeline.pipeline, nullptr);
			m_graphics.device.destroyPipeline(pipeline.lds_subgroup_pipeline, nullptr);
			m_graphics.device.destroyPipeline(pipeline.lane_demand_pipeline, nullptr);
			m_graphics.device.destroyPipelineLayout(pipeline.pipeline_layout, nullptr);
			m_graphics.device.destroyDescriptorSetLayout(pipeline.descriptor_set_layout, nullptr);
		}
	};
	destroy(m_graphics_pipelines);
	destroy(m_compute_pipelines);
	for (const auto& program: m_program_cache | std::views::values) {
		for (const auto& module: program.modules) {
			m_graphics.device.destroyShaderModule(module.module, nullptr);
		}
	}
	m_graphics.device.destroyPipelineCache(m_driver_cache, nullptr);
}

void PipelineCache::InitializeDriverCache() {
	const auto title_id = PipelineCacheTitleId();
	if (title_id.empty()) {
		return;
	}
	if (KYTY_BUILD != KYTY_BUILD_RELEASE) {
		PipelineCacheLog("Vulkan pipeline cache: disabled (non-Release build)");
		return;
	}

	m_driver_cache_path     = std::filesystem::path("_PipelineCache") / (title_id + ".bin");
	const auto path         = Common::PathToString(m_driver_cache_path);
	const bool cache_exists = Common::File::IsFileExisting(m_driver_cache_path);
	if (cache_exists) {
		PipelineCacheLog("Vulkan pipeline cache: loading {}", path);
	} else {
		PipelineCacheLog("Vulkan pipeline cache: initializing {}", path);
	}
	std::vector<uint8_t> initial_data;
	if (cache_exists) {
		Common::File file(m_driver_cache_path, Common::File::Mode::Read);
		const auto   file_size = file.IsInvalid() ? 0 : file.Size();
		const auto   signature = DriverCacheSignature(m_graphics.GetPhysicalDeviceProperties());
		if (file_size >= signature.size() + sizeof(uint64_t) &&
		    file_size <= 1024ull * 1024ull * 1024ull) {
			std::string cached_signature(signature.size(), '\0');
			uint64_t    payload_hash = 0;
			initial_data.resize(file_size - signature.size() - sizeof(payload_hash));
			uint32_t signature_read = 0;
			uint32_t hash_read      = 0;
			uint32_t payload_read   = 0;
			file.Read(cached_signature.data(), static_cast<uint32_t>(cached_signature.size()),
			          &signature_read);
			file.Read(&payload_hash, sizeof(payload_hash), &hash_read);
			file.Read(initial_data.data(), static_cast<uint32_t>(initial_data.size()),
			          &payload_read);
			file.Close();
			if (signature_read != cached_signature.size() || hash_read != sizeof(payload_hash) ||
			    payload_read != initial_data.size() || cached_signature != signature ||
			    XXH3_64bits(initial_data.data(), initial_data.size()) != payload_hash) {
				initial_data.clear();
				PipelineCacheLog(
				    "Vulkan pipeline cache: invalidating {} (driver or data mismatch)",
				    path);
			}
		} else {
			file.Close();
			PipelineCacheLog("Vulkan pipeline cache: invalidating {} (invalid file size)", path);
		}
	}

	vk::PipelineCacheCreateInfo create {};
	create.initialDataSize = initial_data.size();
	create.pInitialData    = initial_data.empty() ? nullptr : initial_data.data();
	auto result = m_graphics.device.createPipelineCache(&create, nullptr, &m_driver_cache);
	if (result != vk::Result::eSuccess && !initial_data.empty()) {
		PipelineCacheLog("Vulkan pipeline cache: driver rejected {} ({}); starting empty", path,
		                 vk::to_string(result));
		initial_data.clear();
		create.initialDataSize = 0;
		create.pInitialData    = nullptr;
		result = m_graphics.device.createPipelineCache(&create, nullptr, &m_driver_cache);
	}
	if (result != vk::Result::eSuccess) {
		PipelineCacheLog("Vulkan pipeline cache: disabled ({})", vk::to_string(result));
		m_driver_cache = nullptr;
		return;
	}
	if (!initial_data.empty()) {
		PipelineCacheLog("Vulkan pipeline cache: loaded {:.2f} MB from {}",
		                 static_cast<double>(initial_data.size()) / 1'000'000.0, path);
	} else {
		PipelineCacheLog("Vulkan pipeline cache: initialized empty");
	}
}

void PipelineCache::CheckpointDriverCache() {
	if (m_driver_cache == nullptr) {
		return;
	}
	m_driver_cache_dirty = true;
	if (const auto now = std::chrono::steady_clock::now(); now >= m_next_driver_cache_save) {
		m_driver_cache_dirty     = false;
		m_next_driver_cache_save = now + DriverCacheSaveInterval;
		// The cache object is internally synchronized, so pipelines may be created meanwhile.
		m_store.Post([this] { WriteDriverCache(); });
	}
}

void PipelineCache::Save() {
	m_store.Finish();
	if (m_driver_cache_dirty) {
		m_driver_cache_dirty = false;
		WriteDriverCache();
	}
}

void PipelineCache::WriteDriverCache() const {
	size_t               size = 0;
	vk::Result           result;
	std::vector<uint8_t> payload;
	for (uint32_t attempt = 0; attempt < 3; attempt++) {
		size   = 0;
		result = m_graphics.device.getPipelineCacheData(m_driver_cache, &size, nullptr);
		if (result != vk::Result::eSuccess || size == 0 ||
		    size > std::numeric_limits<uint32_t>::max()) {
			break;
		}
		payload.resize(size);
		result = m_graphics.device.getPipelineCacheData(m_driver_cache, &size, payload.data());
		if (result != vk::Result::eIncomplete) {
			break;
		}
	}
	if (result != vk::Result::eSuccess || size == 0 ||
	    size > std::numeric_limits<uint32_t>::max()) {
		PipelineCacheLog("Vulkan pipeline cache: save failed ({}, {:.2f} MB)",
		                 vk::to_string(result), static_cast<double>(size) / 1'000'000.0);
		return;
	}
	payload.resize(size);
	auto       prefix       = DriverCacheSignature(m_graphics.GetPhysicalDeviceProperties());
	const auto payload_hash = XXH3_64bits(payload.data(), payload.size());
	prefix.append(reinterpret_cast<const char*>(&payload_hash), sizeof(payload_hash));
	if (!Common::File::CreateDirectories(m_driver_cache_path.parent_path())) {
		PipelineCacheLog("Vulkan pipeline cache: failed to create cache directory");
		return;
	}
	auto temp_path = m_driver_cache_path;
	temp_path += ".tmp";
	Common::File file;
	uint32_t     prefix_written  = 0;
	uint32_t     payload_written = 0;
	if (file.Create(temp_path)) {
		file.Write(prefix.data(), static_cast<uint32_t>(prefix.size()), &prefix_written);
		file.Write(payload.data(), static_cast<uint32_t>(payload.size()), &payload_written);
	}
	const bool flushed = !file.IsInvalid() && file.Flush();
	file.Close();
	const bool written = prefix_written == prefix.size() && payload_written == payload.size() && flushed;
	std::error_code error;
	if (written) {
		std::filesystem::rename(temp_path, m_driver_cache_path, error);
	}
	if (!written || error) {
		PipelineCacheLog("Vulkan pipeline cache: failed to write {}",
		                 Common::PathToString(m_driver_cache_path));
		return;
	}
	PipelineCacheLog("Vulkan pipeline cache: saved {:.2f} MB to {}",
	                 static_cast<double>(payload.size()) / 1'000'000.0,
	                 Common::PathToString(m_driver_cache_path));
}

void PipelineCache::InitializeShaderRecord() {
	const char* flag = std::getenv("KYTY_SHADER_PREGEN");
	if (!Config::PreGenEnabled() || (flag != nullptr && flag[0] == '0')) {
		PipelineCacheLog("Shader warm-up: disabled (--pre-gen false)");
		return;
	}
	const auto title_id = PipelineCacheTitleId();
	if (title_id.empty()) {
		return;
	}
	const auto              path = std::filesystem::path("_PipelineCache") / (title_id + ".shaders");
	PipelineRecord::Records records;
	m_record = std::make_unique<PipelineRecord::RecordFile>();
	if (!m_record->Open(path, records)) {
		PipelineCacheLog("Shader warm-up: cannot write {}; new shaders are not recorded",
		                 Common::PathToString(path));
	}
	WarmUp(records);
}

void PipelineCache::WarmUp(PipelineRecord::Records& records) {
	if (records.programs.empty()) {
		PipelineCacheLog("Shader warm-up: no records yet; recording during play");
		return;
	}
	const auto        start = std::chrono::steady_clock::now();
	std::vector<bool> wanted;
	if (const char* only = std::getenv("KYTY_WARMUP_ONLY"); only != nullptr) {
		std::unordered_set<uint64_t> hashes;
		for (const char* cursor = only; *cursor != 0;) {
			char*      end  = nullptr;
			const auto hash = std::strtoull(cursor, &end, 16);
			if (end == cursor) break;
			hashes.insert(hash);
			cursor = *end == ',' ? end + 1 : end;
		}
		wanted.assign(records.programs.size(), false);
		const auto listed = [&](uint32_t program) {
			return program < records.programs.size() && hashes.contains(records.programs[program].hash);
		};
		for (const auto& record: records.graphics) {
			const bool ps = record.pixel_program != PipelineRecord::NoProgram;
			if (listed(record.vertex_program) || (ps && listed(record.pixel_program))) {
				wanted[record.vertex_program] = true;
				if (ps) wanted[record.pixel_program] = true;
			}
		}
		for (const auto& record: records.compute) {
			if (listed(record.program)) wanted[record.program] = true;
		}
		for (uint32_t program = 0; program < records.programs.size(); program++) {
			if (listed(program)) wanted[program] = true;
		}
	}
	std::vector<uint64_t> handles(records.programs.size(), 0);
	for (size_t index = 0; index < records.programs.size(); ++index) {
		auto& source = records.programs[index];
		if (!wanted.empty() && !wanted[index]) continue;
		if (source.user_data.size() > ShaderParams {}.user_data.size()) continue;
		if (source.stage == ShaderType::Vertex && source.vertex.native_draw.Enabled() &&
		    !m_graphics.native_draw_parameters_enabled) {
			continue;
		}
		if (source.stage == ShaderType::Pixel) {
			const char* quad               = std::getenv("KYTY_PIXEL_QUAD_CORRECT");
			source.pixel.pixel_quad_correct = m_graphics.pixel_quad_supported &&
			                                  quad != nullptr && quad[0] == '1';
		}
		if (source.stage == ShaderType::Compute) {
			source.compute.host_subgroup_size = m_graphics.SupportsComputeWave64() ? 64u : 32u;
			source.compute.lds_storage =
			    source.compute.lds_size_dwords * 4u >
			    m_graphics.GetPhysicalDeviceProperties().limits.maxComputeSharedMemorySize;
		}
		ShaderParams params;
		params.code            = source.code;
		params.back_code       = source.back_code;
		params.base            = source.shader_base;
		params.hash            = source.hash;
		params.user_data_count = static_cast<uint32_t>(source.user_data.size());
		std::copy(source.user_data.begin(), source.user_data.end(), params.user_data.begin());
		auto                push_data = UnpackLegacyWindow(source.push_data_cursor);
		const ShaderModule* module    = nullptr;
		m_replaying                   = &source;
		switch (source.stage) {
			case ShaderType::Vertex: module = GetProgram(params, source.vertex, push_data); break;
			case ShaderType::Pixel: module = GetProgram(params, source.pixel, push_data); break;
			case ShaderType::Compute: module = GetProgram(params, source.compute, push_data); break;
			default: break;
		}
		m_replaying = nullptr;
		if (module != nullptr) {
			handles[index]               = module->id;
			m_record_ordinals[module->id] = static_cast<uint32_t>(index);
		}
	}
	const auto modules        = MapModules();
	size_t     graphics_count = 0;
	size_t     compute_count  = 0;
	for (auto& record: records.graphics) {
		const auto vertex_id = handles[record.vertex_program];
		const bool ps_active = record.pixel_program != PipelineRecord::NoProgram;
		const auto pixel_id  = ps_active ? handles[record.pixel_program] : uint64_t {0};
		if (vertex_id == 0 || (ps_active && pixel_id == 0)) continue;
		GraphicsPipelineKey key {};
		key.stage_ids[0]  = vertex_id;
		key.stage_ids[3]  = pixel_id;
		key.rendering     = record.rendering;
		key.vertex_input  = record.vertex_input;
		key.static_params = record.static_params;
		auto [iter, inserted] = m_graphics_pipelines.try_emplace(key);
		if (!inserted) continue;
		if (static const bool trace = std::getenv("KYTY_DBG_WARMUP_TRACE") != nullptr; trace) {
			std::printf("NHL27WARMUP: graphics vs=%016llx ps=%016llx\n",
			            static_cast<unsigned long long>(records.programs[record.vertex_program].hash),
			            static_cast<unsigned long long>(
			                ps_active ? records.programs[record.pixel_program].hash : 0));
			std::fflush(stdout);
		}
		if (!CreateGraphicsPipeline(iter->second, key, modules)) {
			m_graphics_pipelines.erase(iter);
			continue;
		}
		++graphics_count;
	}
	for (auto& record: records.compute) {
		const auto program_id = handles[record.program];
		if (program_id == 0) continue;
		const auto found = modules.find(program_id);
		if (found == modules.end() || found->second == nullptr) continue;
		auto [iter, inserted] = m_compute_pipelines.try_emplace(program_id);
		if (!inserted) continue;
		if (static const bool trace = std::getenv("KYTY_DBG_WARMUP_TRACE") != nullptr; trace) {
			std::printf("NHL27WARMUP: compute cs=%016llx\n",
			            static_cast<unsigned long long>(records.programs[record.program].hash));
			std::fflush(stdout);
		}
		CreatePipelineInternal(m_graphics, iter->second, *found->second, m_driver_cache);
		++compute_count;
	}
	if (m_driver_cache != nullptr && wanted.empty()) {
		WriteDriverCache();
	}
	PipelineCacheLog(
	    "Shader warm-up: {} programs, {} graphics and {} compute pipelines in {:.1f}s",
	    std::ranges::count_if(handles, [](uint64_t id) { return id != 0; }), graphics_count,
	    compute_count, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
	if (const char* exit_flag = std::getenv("KYTY_EXIT_AFTER_WARMUP");
	    exit_flag != nullptr && exit_flag[0] == '1') {
		std::printf("NHL27WARMUP_DONE\n");
		std::fflush(stdout);
		std::fflush(stderr);
		std::_Exit(0);
	}
}

void PipelineCache::RecordGraphicsPipeline(const GraphicsPipelineKey&             key,
                                           std::span<const ShaderVertexInputInfo> vertex_info,
                                           const ShaderPixelInputInfo*            ps_input_info) {
	if (m_record == nullptr || !m_record->IsOpen() || vertex_info.size() != 1 ||
	    vertex_info[0].logical_stage != ShaderType::Vertex) {
		return;
	}
	PipelineRecord::GraphicsPipeline record;
	record.vertex_program = RecordOrdinal(key.stage_ids[0]);
	record.pixel_program  = ps_input_info != nullptr ? RecordOrdinal(key.stage_ids[3])
	                                                 : PipelineRecord::NoProgram;
	if (record.vertex_program == PipelineRecord::NoProgram ||
	    (ps_input_info != nullptr && record.pixel_program == PipelineRecord::NoProgram)) {
		return;
	}
	record.rendering     = key.rendering;
	record.vertex_input  = key.vertex_input;
	record.static_params = key.static_params;
	record.vertex        = vertex_info[0];
	if (ps_input_info != nullptr) {
		record.pixel = *ps_input_info;
	}
	m_record->AppendGraphicsPipeline(record);
}

void PipelineCache::GetGraphicsPrograms(const CommandBuffer& command, DrawRenderState& state) {
	GetGraphicsPrograms(command.GetRegisters(), command.GetUserConfig(), command.GetShaders(), state,
	                    nullptr);
}

void PipelineCache::GetGraphicsPrograms(const HW::Context& context,
                                        const HW::UserConfig& user_config,
                                        const HW::Shader& shaders, DrawRenderState& state,
                                        ProgramResolution* ahead) {
	FrameBreakdown::Timer prep_timer(FrameBreakdown::g_counters.prep_graphics_programs_ns,
	                                 FrameBreakdown::DetailEnabled());
	const auto& sh                  = context.GetShaderRegisters();
	const auto& vertex_regs         = shaders.GetVs();
	const auto& pixel_regs          = shaders.GetPs();
	auto&       vertex_info         = state.vertex_info;
	auto&       pixel_info          = state.ps_input_info;
	const bool  object_primitive_id = context.HasObjectPrimitiveIdOutput();
	const auto  write_mask          = context.GetRenderTargetMask() & sh.m_cbShaderMask;
	uint32_t    color_output_mask   = object_primitive_id ? 1u << 7u : 0;
	for (uint32_t index = 0; index < RENDER_COLOR_ATTACHMENTS_MAX; index++) {
		const auto slot = ShaderPixelExportTarget(sh.m_cbShaderMask, index);
		if (slot >= RENDER_COLOR_ATTACHMENTS_MAX) {
			break;
		}
		if (sh.target_output_mode[index] != 0 && render_target_mask_slot(write_mask, slot) != 0) {
			color_output_mask |= 1u << slot;
		}
	}
	const auto& db = sh.db_shader_control;
	// Without color outputs, a pixel shader still runs for its depth or coverage side effects.
	const bool pixel_active =
	    pixel_regs.ps_regs.data_addr != 0 &&
	    (color_output_mask != 0 || db.shader_kill_enable || db.shader_z_export_enable ||
	     db.shader_mask_export_enable || db.shader_dual_export_enable ||
	     db.shader_execute_on_noop || sh.AlphaToMask());
	state.ps_active = pixel_active;
	state.mrt_mask  = 0;
	const bool tess_active = user_config.GetPrimType() == Prospero::PrimitiveType::kPatch;
	if (ahead != nullptr && tess_active) {
		ahead->reads.Fail();
		return;
	}
	// Ahead of execution, the vertex fetch tables are read through the resolution's log.
	const ShaderGuestReaderScope reader(ahead != nullptr ? ReadAheadShaderState : nullptr,
	                                    ahead != nullptr ? &ahead->reads : nullptr);
	std::array<ShaderParams, 3> vertex_params;
	if (tess_active) {
		// Guest geometry shaders run as host mesh shaders, which cannot follow tessellation.
		if ((context.GetShaderStages() & 0x20u) != 0) {
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(
				    "Warning: dropping tessellation draws with a geometry shader.\n");
			}
			return;
		}
		vertex_params = PrepareTessellationPrograms(vertex_regs, context, vertex_info);
		// Reflection decodes both programs; the key also covers the VGT fields in tess.
		const uint64_t layout_key[] = {vertex_params[0].hash, vertex_params[1].hash,
		                               uint64_t {sh.m_vgtLsHsConfig & 0xfff00u} << 32u |
		                                   sh.m_vgtTfParam};
		const auto [layout, inserted] = m_tess_layouts.try_emplace(
		    XXH3_64bits(layout_key, sizeof(layout_key)), vertex_info[0].tess);
		if (inserted) {
			ShaderRecompiler::AnalyzeTessellationPrograms(vertex_params[0].code,
			                                              vertex_params[1].code, layout->second);
			StoreLayout(layout->first, layout->second);
		}
		for (auto& stage: vertex_info) {
			stage.tess = layout->second;
		}
	} else {
		vertex_params[0] = PrepareProgram(vertex_regs, context, user_config, vertex_info[0]);
	}
	if (vertex_info[0].logical_stage == ShaderType::Vertex) {
		vertex_info[0].native_draw = state.native_draw;
	}
	if (ahead != nullptr && ahead->reads.Failed()) {
		return;
	}
	const bool mesh_active = vertex_info[0].logical_stage == ShaderType::Mesh;
	if (!tess_active && !mesh_active) {
		vertex_info[0].indirect_offsets = state.indirect_offsets;
		vertex_info[0].indirect_draw    = state.indirect_draw;
	}
	if (object_primitive_id) {
		// PA_CL_OBJPRIM_ID_CNTL = 2: VGT_OBJECT_ID plus the pipelined 32-bit primitive ID.
		EXIT_NOT_IMPLEMENTED(sh.m_paClObjprimIdCntl != 2u || !pixel_active ||
		                     (sh.m_vgtDrawPayloadCntl & 8u) == 0 ||
		                     (!mesh_active && user_config.GetPrimType() != Prospero::PrimitiveType::kTriList));
		const auto& target = context.GetRenderTarget(7);
		EXIT_NOT_IMPLEMENTED(Prospero::ResolveRenderTargetFormat(target.info.format,
		                                                       target.info.channel_type)
		                         .buffer_format != Prospero::BufferFormat::k32UInt);
	}
	if (mesh_active) {
		EXIT_NOT_IMPLEMENTED(!m_graphics.mesh_shader_enabled);
		auto& mesh              = vertex_info[0].mesh;
		mesh.output_primitive_id = object_primitive_id;
		mesh.host_subgroup_size = m_graphics.subgroup_size;
		const auto& limits      = m_graphics.mesh_shader_properties;
		const auto  logical_threads =
		    mesh.threads_num[0] * mesh.threads_num[1] * mesh.threads_num[2];
		const auto host_threads = ((logical_threads + mesh.wave_size - 1u) / mesh.wave_size) *
		                          std::min(mesh.host_subgroup_size, mesh.wave_size);
		if (host_threads > limits.maxMeshWorkGroupInvocations ||
		    host_threads > limits.maxMeshWorkGroupSize[0] ||
		    mesh.max_vertices > limits.maxMeshOutputVertices ||
		    mesh.max_primitives > limits.maxMeshOutputPrimitives ||
		    mesh.lds_size_dwords * sizeof(uint32_t) > limits.maxMeshSharedMemorySize) {
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(fmt::format(
				    "Warning: dropping mesh draws the host does not support (shader 0x{:016x}).\n",
				    vertex_params[0].hash));
			}
			return;
		}
		// A task shader launches each record's groups and passes its draw parameters in a
		// payload beside the LDS, the allocation pair and the Layer array; without room for
		// it, the CPU reads the records.
		if (state.indirect_draw &&
		    (mesh.lds_size_dwords + 2u + mesh.max_vertices +
		     ShaderRecompiler::IR::PushData::MeshTaskPayloadDwordCount) * sizeof(uint32_t) <=
		        limits.maxMeshPayloadAndSharedMemorySize) {
			vertex_info[0].indirect_offsets = state.indirect_offsets;
			vertex_info[0].indirect_draw    = true;
		}
	}
	ShaderParams pixel_params;
	if (pixel_active) {
		std::array<Prospero::ColorComponentMapping, RENDER_COLOR_ATTACHMENTS_MAX>
		    target_export_mapping {};
		for (uint32_t slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; slot++) {
			const auto& rt = context.GetRenderTarget(slot);
			if ((color_output_mask & (1u << slot)) != 0 && rt.base.addr != 0) {
				target_export_mapping[slot] =
				    TextureGetRenderTargetFormat(m_graphics, rt.info.format, rt.info.channel_type,
				                                 rt.info.channel_order)
				        .export_mapping;
			}
		}
		pixel_params      = PrepareProgram(pixel_regs, sh, target_export_mapping, pixel_info);
		static const bool quad_enabled = [] {
			const char* flag = std::getenv("KYTY_PIXEL_QUAD_CORRECT");
			return flag != nullptr && flag[0] == '1';
		}();
		pixel_info.pixel_quad_correct = quad_enabled && m_graphics.pixel_quad_supported;
		pixel_info.object_primitive_id = object_primitive_id;
		if (ShaderEarlyZReadOnlyDepth() && !pixel_info.ps_early_z &&
		    !m_graphics.occlusion_queries_enabled && db.shader_z_behavior == 1 &&
		    !db.shader_z_export_enable && !db.shader_mask_export_enable && !sh.AlphaToMask()) {
			const auto& z           = context.GetDepthRenderTarget();
			const auto& rc          = context.GetRenderControl();
			const auto& dc          = context.GetDepthControl();
			const auto& sm          = context.GetStencilMask();
			const bool  has_depth   = z.z_info.format != Prospero::DepthFormat::kInvalid;
			const bool  has_stencil = z.stencil_info.format != Prospero::StencilFormat::kInvalid;
			const bool  depth_test  = has_depth && dc.z_enable;
			const bool  depth_write = depth_test && dc.z_write_enable &&
			                          !z.depth_view.depth_write_disable && !rc.depth_clear_enable;
			const bool stencil_test = has_stencil && dc.stencil_enable;
			const bool stencil_ops_disabled =
			    rc.stencil_clear_enable || z.depth_view.stencil_write_disable;
			const bool stencil_write =
			    stencil_test && !stencil_ops_disabled &&
			    (sm.stencil_writemask != 0 ||
			     (dc.backface_enable && sm.stencil_writemask_bf != 0));
			pixel_info.ps_early_z_ro_depth =
			    (depth_test || stencil_test) && !depth_write && !stencil_write;
		}
		for (uint32_t export_index = 0; export_index < 8u; export_index++) {
			const auto slot = ShaderPixelExportTarget(pixel_info.target_shader_mask, export_index);
			if (slot >= 8u || pixel_info.target_output_mode[export_index] == 0u) continue;
			const auto& rt = context.GetRenderTarget(slot);
			const auto target_mask = render_target_mask_slot(context.GetRenderTargetMask(), slot);
			if (rt.base.addr == 0 || target_mask == 0u) continue;
			if (rt.info.channel_type == Prospero::ChannelType::kUInt) {
				pixel_info.target_uint_mask |= 1u << export_index;
			} else if (rt.info.channel_type == Prospero::ChannelType::kSInt) {
				pixel_info.target_sint_mask |= 1u << export_index;
			}
			const auto format = Prospero::ResolveRenderTargetFormat(rt.info.format, rt.info.channel_type);
			if (format.buffer_format != Prospero::BufferFormat::k11_11_10UNorm) continue;
			const auto mapping = pixel_info.target_export_mapping[export_index];
			const auto shader_mask = render_target_mask_slot(pixel_info.target_shader_mask, slot);
			const bool blend = context.GetBlendControl(slot).enable && !rt.info.blend_bypass;
			if (blend || (mapping.ApplyMask(target_mask) & 7u) != 7u ||
			    (mapping.ApplyMask(shader_mask) & 7u) != 7u ||
			    pixel_info.target_output_mode[export_index] != 9u) {
				EXIT("unsupported packed UNorm render-target export: slot=%u export=%u mode=%u "
				     "target_mask=0x%x shader_mask=0x%x mapping=0x%02x blend=%u\n",
				     slot, export_index, pixel_info.target_output_mode[export_index], target_mask,
				     shader_mask, mapping.packed, static_cast<uint32_t>(blend));
			}
			pixel_info.target_packed_unorm_mask |= 1u << export_index;
			pixel_info.target_round_mode |= static_cast<uint8_t>(rt.info.round_mode) << export_index;
		}

		if (!mesh_active && !tess_active && Prospero::IsRectList(user_config.GetPrimType())) {
			pixel_info.parameter_mode = ShaderPixelParameterMode::Rectangle;
		} else if (context.GetModeControl().provoking_vtx_last) {
			pixel_info.parameter_mode = ShaderPixelParameterMode::LastVertex;
		} else {
			pixel_info.parameter_mode = ShaderPixelParameterMode::FirstVertex;
		}
		const auto& blend = context.GetBlendControl(0);
		pixel_info.dual_source_blending =
		    blend.enable && !context.GetRenderTarget(0).info.blend_bypass &&
		    (BlendFactorIsDualSource(blend.color_srcblend) ||
		     BlendFactorIsDualSource(blend.color_destblend) ||
		     (blend.separate_alpha_blend && (BlendFactorIsDualSource(blend.alpha_srcblend) ||
		                                     BlendFactorIsDualSource(blend.alpha_destblend))));
		if (pixel_info.dual_source_blending) {
			// MRT1 supplies the second blend source for target 0; blended targets are not integer.
			pixel_info.target_output_mode[1]    = pixel_info.target_output_mode[0];
			pixel_info.target_export_mapping[1] = pixel_info.target_export_mapping[0];
			pixel_info.target_uint_mask &= ~2u;
			pixel_info.target_sint_mask &= ~2u;
		} else if (blend.enable && !context.GetRenderTarget(0).info.blend_bypass &&
		           pixel_info.target_output_mode[0] != 0 && pixel_info.target_output_mode[0] != 7 &&
		           std::all_of(std::begin(pixel_info.target_output_mode) + 1,
		                       std::end(pixel_info.target_output_mode),
		                       [](uint8_t mode) { return mode == 0; })) {
			switch (ClassifyBlendMapping(blend, pixel_info.target_export_mapping[0])) {
				case BlendMappingSupport::SourceAlpha:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlpha;
					break;
				case BlendMappingSupport::SourceAlphaOne:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlphaOne;
					break;
				case BlendMappingSupport::SourceAlphaZero:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlphaZero;
					break;
				default: break;
			}
			if (pixel_info.alpha_blend_source != ShaderAlphaBlendSource::None) {
				pixel_info.dual_source_blending     = true;
				pixel_info.target_output_mode[1]    = pixel_info.target_output_mode[0];
				pixel_info.target_export_mapping[1] = {};
			}
		}
	}
	auto&       last_stage   = vertex_info[tess_active ? 2u : 0u];
	const auto& clip_control = context.GetClipControl();
	if (clip_control.clip_disable) {
		const auto& viewport = context.GetScreenViewport().viewports[0];
		const auto& limits   = m_graphics.GetPhysicalDeviceProperties().limits;
		auto&       clip     = last_stage.clip_space;
		clip.scale[0]        = viewport.xscale;
		clip.scale[1]        = viewport.yscale;
		clip.offset[0]       = viewport.xoffset;
		clip.offset[1]       = viewport.yoffset;
		clip.half_extent[0] =
		    static_cast<float>(std::min(limits.maxViewportDimensions[0], 16384u)) * 0.5f;
		clip.half_extent[1] =
		    static_cast<float>(std::min(limits.maxViewportDimensions[1], 16384u)) * 0.5f;
		clip.enabled = true;
	} else if (clip_control.user_clip_planes != 0) {
		// CLIP_DISABLE also disables user planes. How they combine with shader clip and cull
		// distances is unverified; draw push constants only reach VS/mesh and PS, and the
		// generated RECTLIST stages do not forward clip distances.
		EXIT_NOT_IMPLEMENTED((last_stage.pa_cl_vs_out_cntl & 0xffffu) != 0 || tess_active ||
		                     Prospero::IsRectList(user_config.GetPrimType()));
		last_stage.user_clip_planes = clip_control.user_clip_planes;
	}
	auto push_data = ShaderRecompiler::IR::PushData::GraphicsWindow(
	    mesh_active, object_primitive_id, last_stage.user_clip_planes);
	const auto populate_mrt_mask = [&](const ShaderModule& pixel_module) {
		for (const auto& output: pixel_module.info.info.outputs) {
			if (output.kind == ShaderRecompiler::IR::StageOutputKind::Mrt ||
			    output.kind == ShaderRecompiler::IR::StageOutputKind::ObjectPrimitiveId) {
				state.mrt_mask |= 1u << output.location;
			}
		}
		state.mrt_mask &= color_output_mask;
	};
	const auto clear_stages = [&] {
		for (auto& stage: vertex_info) {
			stage.stage = {};
		}
		pixel_info.stage = {};
		state.mrt_mask   = 0;
	};
	if (ahead != nullptr &&
	    Common::Experiments::EnvEnabled(Common::Experiments::EnvBit::ProgramLockSplit)) {
		const ShaderModule* pixel_module = nullptr;
		if (pixel_active) {
			pixel_module = GetProgramAheadUnlocked(pixel_params, pixel_info, push_data, *ahead);
		}
		if (!ahead->reads.Failed()) {
			(void)GetProgramAheadUnlocked(vertex_params[0], vertex_info[0], push_data, *ahead);
		}
		if (ahead->reads.Failed()) {
			clear_stages();
		} else if (pixel_module != nullptr) {
			populate_mrt_mask(*pixel_module);
		}
		return;
	}
	const ProgramLockGuard lock(m_program_lock);
	if (ahead != nullptr) {
		const ShaderModule* pixel_module = nullptr;
		if (pixel_active) {
			pixel_module = GetProgramAhead(pixel_params, pixel_info, push_data, *ahead);
		}
		if (!ahead->reads.Failed()) {
			(void)GetProgramAhead(vertex_params[0], vertex_info[0], push_data, *ahead);
		}
		if (ahead->reads.Failed()) {
			clear_stages();
		} else if (pixel_module != nullptr) {
			populate_mrt_mask(*pixel_module);
		}
		return;
	}
	bool                build_failed = false;
	const ShaderModule* pixel_module = nullptr;
	if (pixel_active) {
		pixel_module = GetProgram(pixel_params, pixel_info, push_data, true);
		build_failed |= pixel_module == nullptr;
	}
	for (uint32_t i = 0; i < (tess_active ? 3u : 1u); i++) {
		const auto* vertex_module = GetProgram(vertex_params[i], vertex_info[i], push_data, true);
		build_failed |= vertex_module == nullptr;
	}
	if (build_failed) {
		// NHL debugging / native-draw fallback: empty vertex_info[0].stage tells the draw path.
		clear_stages();
		return;
	}
	if (pixel_module != nullptr) {
		populate_mrt_mask(*pixel_module);
	}
}

const ShaderModule* PipelineCache::GetComputeProgram(const HW::ComputeShaderInfo& regs,
                                                     ShaderComputeInputInfo&      input_info) {
	FrameBreakdown::Timer prep_timer(FrameBreakdown::g_counters.prep_compute_program_ns,
	                                 FrameBreakdown::DetailEnabled());
	input_info.host_subgroup_size = m_graphics.SupportsComputeWave64() ? 64u : 32u;
	const auto params             = PrepareProgram(regs, input_info);
	if (params.code.empty()) {
		return nullptr;
	}
	input_info.lds_storage =
	    input_info.lds_size_dwords * 4u >
	    m_graphics.GetPhysicalDeviceProperties().limits.maxComputeSharedMemorySize;
	ShaderRecompiler::IR::PushData::Window push_data;
	const ProgramLockGuard                 lock(m_program_lock);
	const auto*                            module = GetProgram(params, input_info, push_data, true);
	// HW_ID2 reads are translated with the graphics compute queue's values.
	EXIT_NOT_IMPLEMENTED(module != nullptr && input_info.async_compute &&
	                     module->info.info.reads_queue_id);
	return module;
}

const ShaderModule* PipelineCache::GetComputeProgramAhead(const HW::ComputeShaderInfo& regs,
                                                          ShaderComputeInputInfo&      input_info,
                                                          ProgramResolution&           ahead) {
	input_info.host_subgroup_size = m_graphics.SupportsComputeWave64() ? 64u : 32u;
	const ShaderGuestReaderScope reader(ReadAheadShaderState, &ahead.reads);
	const auto                   params = PrepareProgram(regs, input_info);
	if (params.code.empty() || ahead.reads.Failed()) {
		return nullptr;
	}
	input_info.lds_storage =
	    input_info.lds_size_dwords * 4u >
	    m_graphics.GetPhysicalDeviceProperties().limits.maxComputeSharedMemorySize;
	ShaderRecompiler::IR::PushData::Window push_data;
	const ProgramLockGuard                 lock(m_program_lock);
	const auto* module = GetProgramAhead(params, input_info, push_data, ahead);
	if (ahead.reads.Failed() || module == nullptr) {
		return nullptr;
	}
	if (input_info.async_compute && module->info.info.reads_queue_id) {
		ahead.reads.Fail();
		return nullptr;
	}
	return module;
}

static bool PipelineMemoVerifyEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_DRAWPREP_VERIFY");
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}

PipelineCache::Pipeline& PipelineCache::GetGraphicsPipeline(const CommandBuffer&   command,
                                                            const DrawRenderState& state,
                                                            const DrawTargets&     targets) {
	const auto* colors        = targets.colors;
	const auto& depth         = targets.depth;
	const auto  vertex_info   = state.VertexStages();
	const auto& ps_input_info = state.ps_input_info;
	const auto& vs_input_info = vertex_info.front();
	KYTY_PROFILER_BLOCK("PipelineCache::CreatePipeline(Gfx)", profiler::colors::DeepOrangeA200);

	const bool ps_active    = state.ps_active;
	const bool tessellation = vertex_info.size() == 3;
	std::array<const ShaderModule*, 4> stages {};
	for (uint32_t i = 0; i < vertex_info.size(); i++) {
		stages[i] = vertex_info[i].stage.module;
	}
	if (ps_active) {
		stages[3] = ps_input_info.stage.module;
	}
	const bool mesh        = stages[0]->info.stage == ShaderType::Mesh;
	const auto color_count = targets.color_count;

	auto&             ctx = command.GetRegisters();

	const HW::ModeControl& mc = ctx.GetModeControl();

	const auto vs_id = stages[0]->id;
	const auto ps_id = ps_active ? stages[3]->id : uint64_t {0};

	FrameBreakdown::Timer key_timer(FrameBreakdown::g_pl.key_ns, FrameBreakdown::Verbose());
	// Copied from a default key: initializing its members one by one (the vertex input arrays alone
	// are 64 entries) was 1.9% of the execution thread.
	static const GraphicsPipelineKey default_key {};
	GraphicsPipelineKey              key = default_key;
	for (uint32_t i = 0; i < stages.size(); i++) {
		if (stages[i] != nullptr) {
			key.stage_ids[i] = stages[i]->id;
		}
	}
	auto&    static_params      = key.static_params;
	auto&    rendering          = key.rendering;
	uint32_t attachment_samples = 0;
	for (uint32_t i = 0; i < color_count; i++) {
		const auto slot = colors[i].target_slot;
		EXIT_IF(slot >= RENDER_COLOR_ATTACHMENTS_MAX);
		rendering.color_count = std::max(rendering.color_count, slot + 1);
		EXIT_IF(!colors[i].image_id || colors[i].desc.view_info.format == vk::Format::eUndefined);
		static_params.color_mask[slot] = colors[i].export_mapping.ApplyMask(
		    render_target_mask_slot(ctx.GetRenderTargetMask(), colors[i].target_slot));
		if (colors[i].desc.info.guest_format == Prospero::BufferFormat::k11_11_10UNorm) {
			static_params.color_mask[slot] = 1u;
		}
		rendering.color_formats[slot] = colors[i].desc.view_info.format;
		if (attachment_samples == 0) {
			attachment_samples = colors[i].desc.info.samples;
		} else if (attachment_samples != colors[i].desc.info.samples) {
			EXIT("mixed color attachment sample counts are unsupported: %u and %u\n",
			     attachment_samples, colors[i].desc.info.samples);
		}
		const auto& rt                        = ctx.GetRenderTarget(colors[i].target_slot);
		const auto& bc                        = ctx.GetBlendControl(colors[i].target_slot);
		auto alpha_source = ShaderAlphaBlendSource::None;
		if (slot == 0 && ps_active) {
			alpha_source = ps_input_info.alpha_blend_source;
		}
		static_params.blend_enable[slot] = bc.enable && !rt.info.blend_bypass;
		if (static_params.blend_enable[slot] && alpha_source == ShaderAlphaBlendSource::None &&
		    ClassifyBlendMapping(bc, colors[i].export_mapping) != BlendMappingSupport::Direct) {
			static_params.blend_enable[slot] = false;
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(fmt::format(
				    "Warning: blending disabled for unsupported color mapping "
				    "(slot={} mapping=0x{:02x} color={}/{} alpha={}/{} separate={}).\n",
				    slot, colors[i].export_mapping.packed, bc.color_srcblend, bc.color_destblend,
				    bc.alpha_srcblend, bc.alpha_destblend, bc.separate_alpha_blend ? 1 : 0));
			}
		}
		if (static_params.blend_enable[slot]) {
			auto blend = bc;
			switch (alpha_source) {
				case ShaderAlphaBlendSource::SourceAlpha:
					blend.color_srcblend  = RemapSourceAlphaFactor(blend.color_srcblend);
					blend.color_destblend = RemapSourceAlphaFactor(blend.color_destblend);
					blend.separate_alpha_blend = false;
					break;
				case ShaderAlphaBlendSource::SourceAlphaOne:
				case ShaderAlphaBlendSource::SourceAlphaZero:
					// The second source carries the mapped source factor; its alpha stays logical Sa.
					blend.color_srcblend = static_cast<uint8_t>(Prospero::BlendFactor::kSrc1Color);
					blend.color_destblend =
					    static_cast<uint8_t>(Prospero::BlendFactor::kOneMinusSrc1Alpha);
					blend.separate_alpha_blend = false;
					break;
				case ShaderAlphaBlendSource::None: break;
			}
			static_params.color_srcblend[slot]       = blend.color_srcblend;
			static_params.color_comb_fcn[slot]       = blend.color_comb_fcn;
			static_params.color_destblend[slot]      = blend.color_destblend;
			static_params.separate_alpha_blend[slot] = blend.separate_alpha_blend;
			if (blend.separate_alpha_blend) {
				static_params.alpha_srcblend[slot]  = blend.alpha_srcblend;
				static_params.alpha_comb_fcn[slot]  = blend.alpha_comb_fcn;
				static_params.alpha_destblend[slot] = blend.alpha_destblend;
			}
		}
	}
	const bool with_depth =
	    depth.desc.view_info.format != vk::Format::eUndefined && static_cast<bool>(depth.image_id);
	if (with_depth) {
		const auto aspects       = depth.desc.view_info.aspect;
		rendering.depth_format   = aspects & vk::ImageAspectFlagBits::eDepth
		                               ? depth.desc.view_info.format
		                               : vk::Format::eUndefined;
		rendering.stencil_format = aspects & vk::ImageAspectFlagBits::eStencil
		                               ? depth.desc.view_info.format
		                               : vk::Format::eUndefined;
		if (attachment_samples == 0) {
			attachment_samples = depth.desc.info.samples;
		} else if (attachment_samples != depth.desc.info.samples) {
			EXIT("mixed color/depth sample counts are unsupported: %u and %u\n", attachment_samples,
			     depth.desc.info.samples);
		}
	}
	if (color_count == 0 && !with_depth) {
		attachment_samples = render_sample_count(ctx.GetAaConfig().msaa_num_samples);
		EXIT_IF(!static_cast<bool>(
		    m_graphics.GetPhysicalDeviceProperties().limits.framebufferNoAttachmentsSampleCounts &
		    vulkan_sample_count(attachment_samples)));
	}
	EXIT_IF(attachment_samples == 0 ||
	        vulkan_sample_count(attachment_samples) == vk::SampleCountFlagBits {});

	const auto& clip_control               = ctx.GetClipControl();
	static_params.negative_one_to_one      = !clip_control.dx_clip_space;
	static_params.depth_clip_enable        = clip_control.IsZClipEnabled();
	static_params.topology                 = state.topology;
	static_params.primitive_restart_enable = state.primitive_restart_enable;
	static_params.samples                  = attachment_samples;
	static_params.sample_shading_enable =
	    ps_active && attachment_samples > 1 && ps_input_info.ps_sample_shading;
	static_params.alpha_to_coverage_enable = ps_active && ctx.GetShaderRegisters().AlphaToMask();
	const bool rect_list = Prospero::IsRectList(command.GetUserConfig().GetPrimType());
	static_params.provoking_vtx_last = mc.provoking_vtx_last;
	static_params.polygon_mode =
	    ResolvePolygonMode(mc, !rect_list && mc.cull_front, !rect_list && mc.cull_back);
	if (tessellation) {
		static_params.patch_control_points = vs_input_info.tess.input_control_points;
	} else if (!mesh && static_params.topology == vk::PrimitiveTopology::ePatchList) {
		// Rectangle lists expand through generated tessellation stages.
		static_params.patch_control_points = 3;
	}

	if (!mesh) {
		EXIT_IF(vs_input_info.buffers_num < 0 ||
		        vs_input_info.buffers_num > ShaderVertexInputInfo::RES_MAX ||
		        vs_input_info.resources_num < 0 ||
		        vs_input_info.resources_num > ShaderVertexInputInfo::RES_MAX);
		key.vertex_input.binding_count   = static_cast<uint8_t>(vs_input_info.buffers_num);
		key.vertex_input.attribute_count = static_cast<uint8_t>(vs_input_info.resources_num);
		for (int binding = 0; binding < vs_input_info.buffers_num; binding++) {
			const auto& buffer = vs_input_info.buffers[binding];
			key.vertex_input.bindings[binding] = {.stride   = buffer.stride,
			                                      .instance = buffer.fetch_index != 0};
		}
		for (int attribute = 0; attribute < vs_input_info.resources_num; attribute++) {
			const auto binding = vs_input_info.resources_dst[attribute].buffer_index;
			EXIT_IF(binding < 0 || binding >= vs_input_info.buffers_num);
			key.vertex_input.attributes[attribute] = {
			    .offset = static_cast<uint32_t>(vs_input_info.resources[attribute].Base48() -
			                                    vs_input_info.buffers[binding].addr),
			    .binding = static_cast<uint8_t>(binding),
			    .format  = vs_input_info.resources[attribute].RawFormat(),
			};
		}
	}

	key_timer.Stop();
	const bool memo_on = Common::RuntimeFlags::Current().pipeline_memo;
	{
		FrameBreakdown::Timer lookup_timer(FrameBreakdown::g_pl.lookup_ns, FrameBreakdown::Verbose());
		FrameBreakdown::VAdd(FrameBreakdown::g_pl.lookups);
		if (m_last_pipeline != nullptr && (memo_on || FrameBreakdown::Verbose()) &&
		    key == m_last_key) {
			FrameBreakdown::VAdd(FrameBreakdown::g_pl.key_repeats);
			if (memo_on) {
				static uint32_t verify_tick = 0;
				if (PipelineMemoVerifyEnabled() && (++verify_tick & 63u) == 0) {
					const auto full = m_graphics_pipelines.find(key);
					FrameBreakdown::VAdd(FrameBreakdown::g_pl.memo_verify);
					if (full == m_graphics_pipelines.end() || &full->second != m_last_pipeline) {
						FrameBreakdown::VAdd(FrameBreakdown::g_pl.memo_mismatch);
						std::fprintf(
						    stderr,
						    "NHL27PIPELINE memo mismatch: graphics key (vs=%" PRIu64 " ps=%" PRIu64
						    ")\n",
						    vs_id, ps_id);
						std::fflush(stderr);
						if (full != m_graphics_pipelines.end()) {
							m_last_pipeline = &full->second;
						}
					}
				}
				return *m_last_pipeline;
			}
		}
	}
	auto [iter, inserted] = m_graphics_pipelines.try_emplace(key);
	auto& pipeline        = iter->second;
	if (!inserted) {
		if (memo_on || FrameBreakdown::Verbose()) {
			m_last_key      = key;
			m_last_pipeline = &pipeline;
		}
		return pipeline;
	}

	if (graphics_debug_dump_enabled()) {
		ShaderDbgDumpInputInfo(vs_input_info);
		if (ps_active) {
			ShaderDbgDumpInputInfo(ps_input_info);
		}
	}

	{
		Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::PipelinesCreated,
		                                         Common::DebugCounters::Counter::PipelineCreateNs,
		                                         Common::DebugCounters::Peak::PipelineCreateNs);
		CreatePipelineInternal(m_graphics, pipeline, key, stages, m_driver_cache);
	}
	if (memo_on || FrameBreakdown::Verbose()) {
		m_last_key      = key;
		m_last_pipeline = &pipeline;
	}
	StorePipeline(key);
	RecordGraphicsPipeline(key, vertex_info, ps_active ? &ps_input_info : nullptr);
	CheckpointDriverCache();

	return pipeline;
}

PipelineCache::Pipeline& PipelineCache::GetComputePipeline(const ShaderComputeInputInfo& input_info) {
	KYTY_PROFILER_BLOCK("PipelineCache::CreatePipeline(Compute)", profiler::colors::RedA100);

	const auto& module = *input_info.stage.module;

	FrameBreakdown::VAdd(FrameBreakdown::g_pl.cs_lookups);
	if (m_last_compute_id == module.id) {
		FrameBreakdown::VAdd(FrameBreakdown::g_pl.cs_repeats);
	}
	m_last_compute_id = module.id;

	auto [iter, inserted] = m_compute_pipelines.try_emplace(module.id);
	auto& pipeline        = iter->second;
	if (!inserted) {
		return pipeline;
	}

	if (graphics_debug_dump_enabled()) {
		ShaderDbgDumpInputInfo(input_info);
	}

	{
		Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::PipelinesCreated,
		                                         Common::DebugCounters::Counter::PipelineCreateNs,
		                                         Common::DebugCounters::Peak::PipelineCreateNs);
		CreatePipelineInternal(m_graphics, pipeline, module, m_driver_cache);
	}
	if (m_record != nullptr && m_record->IsOpen() && m_replaying == nullptr) {
		const auto ordinal = RecordOrdinal(module.id);
		if (ordinal != PipelineRecord::NoProgram) {
			m_record->AppendComputePipeline({ordinal, input_info});
		}
	}
	CheckpointDriverCache();

	return pipeline;
}
} // namespace Libs::Graphics

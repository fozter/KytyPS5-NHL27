#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINECACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINECACHE_H_

#include "common/abi.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/file.h"
#include "common/threads.h"
#include "common/uniqueFunction.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/pipeline/resourceMemo.h"
#include "graphics/host_gpu/renderer/renderTarget.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/rectListShader.h"
#include "graphics/shader/shader.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <span>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics {

// Guest memory that a resolution ahead of execution read. The execution thread repeats the reads
// before it uses the resolution: guest memory may have changed in between (operations that
// execute before the draw write it), and ahead of execution GPU-owned bytes cannot be read.
class GuestReadLog {
public:
	void Clear() {
		m_entries.clear();
		m_run_head = NoRun;
		m_bytes.clear();
		m_failed      = false;
		m_fail_reason = 0;
		m_base        = t_resolve_base;
		m_base_valid  = t_resolve_base_valid;
		m_last_page   = ~uint64_t {0};
		m_last_unsafe = false;
	}
	// Resolve thread, before each resolution: the last operation the execution thread finished.
	// Reads of pages no operation after it writes (PageWriteSeq) need no check.
	static void SetResolveBase(uint64_t executed) {
		t_resolve_base       = executed;
		t_resolve_base_valid = true;
	}
	// Reads the backing store without faulting. Strict reads are checked the way specialization
	// memory is read (GPU-owned bytes fail), the others as plain loads.
	bool               Read(uint64_t address, void* data, uint64_t size, bool strict);
	void               Fail() {
		if (!m_failed) m_fail_reason = 3;
		m_failed = true;
	}
	[[nodiscard]] bool Failed() const { return m_failed; }
	// Execution thread: whether every read still gives the recorded bytes.
	// without_faults: bytes the GPU may have written since fail the check instead of being read back
	// (a plain load of their page would fault and wait for all queued GPU work).
	[[nodiscard]] bool StillValid(bool without_faults = false) const;
	// Execution thread, before the operation that checks it: pulls its arrays into the cache.
	void Prefetch() const;
	// NHL27AHEAD (KYTY_PERF_STATS): how ahead resolutions end. Resolve thread: a finished
	// resolution (ok or why it failed). Execution thread: a draw without a resolution.
	static void NoteResolved(const GuestReadLog& log);
	static void NoteNoResolution();

private:
	static constexpr uint64_t StrictCheckBytes = 64;
	struct Entry {
		uint64_t address   = 0;
		uint32_t size      = 0;
		uint32_t offset    = 0;
		bool     strict    = false;
		// The bytes may have been GPU-dirty when read (read-protected page, pending download):
		// always checked.
		bool     unsafe    = false;
		// The first entry of a clean run (consecutive single-page entries on one page, neither
		// strict nor possibly GPU-owned): the run's length; 0 for the other entries.
		uint32_t run_count = 0;

		Entry() = default;
		Entry(uint64_t address_, uint32_t size_, uint32_t offset_, bool strict_, bool unsafe_,
		      uint32_t run_count_) noexcept
		    : address(address_), size(size_), offset(offset_), strict(strict_), unsafe(unsafe_),
		      run_count(run_count_) {}
	};
	std::vector<Entry>   m_entries;
	// The clean run the last entry extends (StillValid checks a clean run with one lookup).
	static constexpr uint32_t NoRun = UINT32_MAX;
	uint32_t                  m_run_head = NoRun;
	[[nodiscard]] static bool RunClean(const Entry& entry) {
		return !entry.strict && !entry.unsafe && (entry.address >> 12u) == ((entry.address + entry.size - 1) >> 12u);
	}
	struct RawByteBuf {
		std::unique_ptr<uint8_t[]> ptr;
		size_t                     len = 0;
		size_t                     cap = 0;

		void clear() noexcept { len = 0; }
		[[nodiscard]] uint8_t*       data() noexcept { return ptr.get(); }
		[[nodiscard]] const uint8_t* data() const noexcept { return ptr.get(); }
		[[nodiscard]] size_t         size() const noexcept { return len; }
		[[nodiscard]] uint8_t*       alloc(size_t n) {
			const size_t new_len = len + n;
			if (new_len > cap) [[unlikely]] {
				const size_t new_cap = std::max<size_t>(new_len, std::max<size_t>(1024u, cap * 2u));
				auto         next    = std::make_unique_for_overwrite<uint8_t[]>(new_cap);
				if (len != 0) std::memcpy(next.get(), ptr.get(), len);
				ptr = std::move(next);
				cap = new_cap;
			}
			uint8_t* out = ptr.get() + len;
			len          = new_len;
			return out;
		}
	};
	RawByteBuf m_bytes;
	bool                 m_failed      = false;
	uint8_t              m_fail_reason = 0; // 1 plain read, 2 strict read, 3 other (program/permutation)
	uint64_t             m_base       = 0;
	bool                 m_base_valid = false;
	// Last single-page safety answer within this log; cross-draw hits use the versioned TLS cache
	// inside IsGpuPageUnsafeShared().
	uint64_t m_last_page   = ~uint64_t {0};
	bool     m_last_unsafe = false;
	inline static thread_local uint64_t t_resolve_base       = 0;
	inline static thread_local bool     t_resolve_base_valid = false;
};

// Storage of the shader programs a draw resolved ahead of its execution: the resource snapshots
// and specializations its stages point to, and the guest memory they read.
struct ProgramResolution {
	static constexpr uint32_t MaxStages = 4;

	std::array<ShaderRecompiler::IR::ResourceSnapshot, MaxStages>       resources;
	std::array<ShaderRecompiler::IR::ResourceSpecialization, MaxStages> specializations;
	GuestReadLog                                                        reads;
	uint32_t                                                            stages = 0;

	void Reset() {
		reads.Clear();
		stages = 0;
	}
	// Execution thread, before the operation that uses it: step 0 pulls this structure (the
	// snapshot and log headers) into the cache, step 1 the arrays they point to.
	void Prefetch(int step) const;
};

struct GraphicContext;
struct ShaderParams;
class CommandBuffer;

namespace HW {
class Context;
class UserConfig;
class Shader;
} // namespace HW

namespace ShaderRecompiler {
struct CompileOptions;
struct ShaderSource;
struct TranslateResult;
} // namespace ShaderRecompiler

namespace ShaderRecompiler::IR {
class ImageHeapSource;
} // namespace ShaderRecompiler::IR

namespace ShaderRecompiler::Spirv {
struct Profile;
} // namespace ShaderRecompiler::Spirv

#pragma pack(push, 1)

struct PipelineStaticParameters {
	bool                       negative_one_to_one      = false;
	bool                       depth_clip_enable        = true;
	vk::PrimitiveTopology      topology                 = vk::PrimitiveTopology::ePointList;
	// 0 without tessellation, 3 for a rectangle list, else the input control points.
	uint32_t                   patch_control_points     = 0;
	bool                       primitive_restart_enable = false;
	uint32_t                   samples                  = 1;
	bool                       sample_shading_enable    = false;
	bool                       alpha_to_coverage_enable = false;
	uint32_t                   color_mask[RENDER_COLOR_ATTACHMENTS_MAX]           = {};
	bool                       provoking_vtx_last                                 = false;
	vk::PolygonMode            polygon_mode                                       = vk::PolygonMode::eFill;
	uint8_t                    color_srcblend[RENDER_COLOR_ATTACHMENTS_MAX]       = {};
	uint8_t                    color_comb_fcn[RENDER_COLOR_ATTACHMENTS_MAX]       = {};
	uint8_t                    color_destblend[RENDER_COLOR_ATTACHMENTS_MAX]      = {};
	uint8_t                    alpha_srcblend[RENDER_COLOR_ATTACHMENTS_MAX]       = {};
	uint8_t                    alpha_comb_fcn[RENDER_COLOR_ATTACHMENTS_MAX]       = {};
	uint8_t                    alpha_destblend[RENDER_COLOR_ATTACHMENTS_MAX]      = {};
	bool                       separate_alpha_blend[RENDER_COLOR_ATTACHMENTS_MAX] = {};
	bool                       blend_enable[RENDER_COLOR_ATTACHMENTS_MAX]         = {};
};

struct PipelineRenderingState {
	std::array<vk::Format, RENDER_COLOR_ATTACHMENTS_MAX> color_formats {};
	vk::Format                                           depth_format   = vk::Format::eUndefined;
	vk::Format                                           stencil_format = vk::Format::eUndefined;
	uint32_t                                             color_count    = 0;
};

struct PipelineVertexInputState {
	struct Binding {
		uint32_t stride   = 0;
		uint8_t  instance = 0;
	};
	struct Attribute {
		uint32_t offset  = 0;
		uint8_t  binding = 0;
		uint8_t  format  = 0; // Guest buffer format.
	};

	std::array<Binding, ShaderVertexInputInfo::RES_MAX>   bindings {};
	std::array<Attribute, ShaderVertexInputInfo::RES_MAX> attributes {};
	uint8_t                                               binding_count   = 0;
	uint8_t                                               attribute_count = 0;
};

// Everything a graphics pipeline is made of besides the stage modules its ids name. Aligned so
// that rendering.color_formats can be passed to Vulkan.
struct alignas(4) GraphicsPipelineKey {
	// VS, LS or mesh; HS; TES; PS. 0 marks an absent stage.
	std::array<uint64_t, 4>  stage_ids {};
	PipelineRenderingState   rendering;
	PipelineVertexInputState vertex_input;
	PipelineStaticParameters static_params;

	bool operator==(const GraphicsPipelineKey& other) const;
};

#pragma pack(pop)

// Keys are compared and hashed as bytes.
static_assert(std::has_unique_object_representations_v<GraphicsPipelineKey>);

// A compiled stage with what pipeline creation needs from it besides the key.
struct ShaderModule {
	uint64_t                                     id     = 0;
	vk::ShaderModule                             module = nullptr;
	ShaderRecompiler::IR::CompiledShaderInfo     info;
	ShaderRecompiler::IR::ResourceSpecialization specialization;
	std::vector<uint32_t>                        function_code;
	// Rectangle-list PS: the parameters it reads.
	std::vector<RectListParameter>               rect_parameters;
	// Indirect mesh draw: a task shader reads the records and launches the groups.
	bool                                         mesh_task = false;
	bool                                         lds_barrier_test = false;
	std::vector<uint32_t>                        lds_subgroup_spirv;
	std::vector<uint32_t>                        lane_demand_spirv;
};

// A draw's depth target and its first color_count color targets.
struct DrawTargets {
	RenderDepthInfo depth;
	RenderColorInfo colors[RENDER_COLOR_ATTACHMENTS_MAX];
	uint32_t        color_count = 0;
};

// A draw's topology and shader stages (from PipelineCache::GetGraphicsPrograms).
struct DrawRenderState {
	// Color targets the pixel program writes.
	uint32_t                             mrt_mask = 0;
	vk::PrimitiveTopology                topology = vk::PrimitiveTopology::ePointList;
	bool                                 primitive_restart_enable = false;
	bool                                 ps_active                = false;
	std::array<ShaderVertexInputInfo, 3> vertex_info;
	ShaderPixelInputInfo                 ps_input_info;
	// Input: the user-data slots a GPU-read indirect draw patches.
	ShaderIndirectOffsets                indirect_offsets;
	bool                                 indirect_draw = false;
	NativeDrawShaderInfo                 native_draw;

	[[nodiscard]] std::span<const ShaderVertexInputInfo> VertexStages() const {
		return {vertex_info.data(), vertex_info[1].stage ? 3u : 1u};
	}
};

// Writes the shader store on its own thread, running jobs in the order they were posted.
class ShaderStoreWriter {
public:
	ShaderStoreWriter();
	// Keeps the first `kept` bytes of the store at `path`, or starts it over with `header`.
	void Open(const std::filesystem::path& path, std::span<const uint8_t> header, uint64_t kept);
	// Whether the store is open.
	explicit operator bool() const { return !m_file.IsInvalid(); }
	// Compresses `record` and appends it on the store thread, in call order.
	void Append(std::vector<uint8_t>&& record);
	void Post(Common::UniqueFunction<void>&& job);
	// Runs the queued jobs and stops the thread; jobs posted later never run. Safe to call again.
	void Finish() { m_thread = {}; }

private:
	friend struct PipelineCacheTestAccess;

	Common::File                             m_file;
	std::mutex                               m_mutex;
	std::condition_variable_any              m_ready;
	std::queue<Common::UniqueFunction<void>> m_jobs;
	// Declared last, so it drains the queue and joins before the rest is destroyed.
	std::jthread m_thread;
};

// The owning renderer serializes access, including saves while the GPU is running.
namespace PipelineRecord { class RecordFile; struct Records; struct Program; }

class PipelineCache {
public:
	// Without a shader store path nothing is kept across runs.
	PipelineCache(GraphicContext& graphics, ShaderRecompiler::IR::ImageHeapSource* image_heap,
	              const std::filesystem::path& shader_store = {});
	~PipelineCache();
	KYTY_CLASS_NO_COPY(PipelineCache);
	// Finishes the queued writes and stops the store thread, then writes the driver cache if it
	// changed.
	void Save();

	struct Pipeline {
		vk::PipelineLayout      pipeline_layout       = nullptr;
		vk::Pipeline            pipeline              = nullptr;
		vk::Pipeline            lds_subgroup_pipeline = nullptr;
		vk::Pipeline            lane_demand_pipeline  = nullptr;
		vk::DescriptorSetLayout descriptor_set_layout = nullptr;
		// The push constant range's stages, which every update names.
		vk::ShaderStageFlags    push_stages;
		bool                    uses_push_descriptors = false;
		bool                    uses_image_heap       = false;
	};

	// Reads the shaders and registers bound in `command` into the state's shader stages.
	void GetGraphicsPrograms(const CommandBuffer& command, DrawRenderState& state);
	// Resolve thread or execution thread: resolves the shader stages into `state`, optionally
	// reading guest memory ahead of execution through `ahead`'s log.
	void GetGraphicsPrograms(const HW::Context& context, const HW::UserConfig& user_config,
	                         const HW::Shader& shaders, DrawRenderState& state,
	                         ProgramResolution* ahead = nullptr);
	// Null skips the dispatch.
	const ShaderModule* GetComputeProgram(const HW::ComputeShaderInfo& regs,
	                                      ShaderComputeInputInfo&      input_info);
	// Resolve thread: the program of a dispatch ahead of its execution, reading guest memory
	// through `ahead`'s log; null when it is not compiled yet or cannot be resolved ahead.
	const ShaderModule* GetComputeProgramAhead(const HW::ComputeShaderInfo& regs,
	                                           ShaderComputeInputInfo&      input_info,
	                                           ProgramResolution&           ahead);

	Pipeline& GetGraphicsPipeline(const CommandBuffer& command, const DrawRenderState& state,
	                              const DrawTargets& targets);
	Pipeline& GetComputePipeline(const ShaderComputeInputInfo& input_info);

private:
	friend struct PipelineCacheTestAccess;
	struct BackgroundCompiler;

	struct Program {
		std::unique_ptr<ShaderRecompiler::ShaderSource> call_source;
		ShaderRecompiler::IR::ResourcePlan              resource_plan;
		ShaderRecompiler::IR::ResourceSnapshot          resources;
		ShaderRecompiler::IR::ResourceSpecialization    specialization;
		// Deque keeps ShaderModule pointers stable when workers or later draws append variants.
		std::deque<ShaderModule>                        modules;
		bool                                            skip_dispatch = false;
		// The module the last resolution ahead took (resolve thread, under the program lock).
		size_t                                            ahead_module = 0;
		ResourceMemo                                      resource_memo;
		ShaderRecompiler::IR::ResourceSpecializationCache specialization_cache;
		// KYTY_SRT_COMPILED: this program's previous outputs.
		ShaderRecompiler::IR::ResourceDelta               delta;
		size_t                                            last_module = std::numeric_limits<size_t>::max();
		bool                                              native_plan_checked = false;
		bool                                              native_plan_allowed = false;
		// Experiments AheadUnlocked / ComputeUnlocked: a thread materializes this entry's plan
		// without the program lock (the plan's scratch is the entry's own); set and cleared
		// under the lock. The resolve thread skips a busy entry, the execution thread waits.
		struct BusyFlag {
			std::atomic<bool> value {false};
			BusyFlag() = default;
			BusyFlag(BusyFlag&& other) noexcept: value(other.value.load(std::memory_order_relaxed)) {}
			BusyFlag& operator=(BusyFlag&& other) noexcept {
				value.store(other.value.load(std::memory_order_relaxed), std::memory_order_relaxed);
				return *this;
			}
			[[nodiscard]] bool load(std::memory_order order) const noexcept { return value.load(order); }
			void store(bool v, std::memory_order order) noexcept { value.store(v, order); }
		} busy;
		uint64_t refresh_ns    = 0;
		uint64_t refresh_calls = 0;
		uint64_t refresh_hits  = 0;
		// Held while a thread walks resource_plan: the plan keeps mutable walk state, so two
		// threads must not walk it at once. Taken under the program lock (KYTY_PROGRAM_LOCK_SPLIT:
		// the resolve thread then walks without the program lock).
		struct PlanBusy {
			std::atomic_flag flag;
			PlanBusy() = default;
			PlanBusy(PlanBusy&&) noexcept {}
			PlanBusy& operator=(PlanBusy&&) noexcept { return *this; }
		} plan_busy;

		[[nodiscard]] std::span<const uint32_t> FunctionCode() const;
		bool RefreshCallSource(const ShaderRecompiler::IR::SrtRuntime& runtime);
		template <bool HasCalls>
		ShaderModule* FindModule(const ShaderRecompiler::IR::SrtRuntime& runtime,
		                         ShaderRecompiler::IR::PushData::Window  push_data);
	};

	struct ProgramKey {
		ShaderType            stage           = ShaderType::Unknown;
		uint64_t              hash            = 0;
		uint32_t              user_data_count = 0;
		std::vector<uint32_t> static_state;

		bool operator==(const ProgramKey&) const = default;
	};

	// Variants of one source share a bucket; ProgramKey equality compares the state.
	struct ProgramKeyHash {
		std::size_t operator()(const ProgramKey& key) const { return key.hash; }
	};

	struct GraphicsPipelineKeyHash {
		std::size_t operator()(const GraphicsPipelineKey& key) const;
	};

	using ModuleMap = std::unordered_map<uint64_t, const ShaderModule*>;

	GraphicContext&                                         m_graphics;
	ShaderRecompiler::IR::ImageHeapSource*                  m_image_heap;
	std::unordered_map<ProgramKey, Program, ProgramKeyHash> m_program_cache;
	// Draws resolve their programs on the resolve thread and, when a resolution is not usable,
	// on the execution thread, which also resolves dispatches.
	std::atomic_flag                                        m_program_lock;
	// Modules compiled per stage.
	std::array<uint32_t, static_cast<size_t>(ShaderType::TessellationEvaluation) + 1> m_compiled {};
	ProgramKey                                              m_lookup_key;
	ProgramKey                                              m_ahead_key; // resolve thread (GetProgramAheadUnlocked)
	struct LastSource {
		const ProgramKey* key    = nullptr;
		Program*          source = nullptr;
	};
	std::array<LastSource, static_cast<size_t>(ShaderType::TessellationEvaluation) + 1> m_last_sources {};
	// 2-way MRU per stage for GetProgramAhead (protected by m_program_lock).
	std::array<std::array<LastSource, 2>, static_cast<size_t>(ShaderType::TessellationEvaluation) + 1>
	    m_ahead_sources {};
	uint64_t m_lookups = 0, m_source_hits = 0, m_resource_hits = 0, m_materializations = 0, m_module_hits = 0;
	bool     m_resource_timing        = false;
	bool     m_batch_reads            = false;
	bool     m_env_batch_reads        = false;
	uint32_t m_applied_experiments    = 0;
	bool     m_batch_policy_reported  = false;
	std::string m_cache_control_file;
	unsigned    m_cache_control_capacity = 0;
	std::array<uint64_t, static_cast<size_t>(ResourceMemo::Miss::Count)> m_resource_misses {};
	std::chrono::steady_clock::time_point m_last_stats = std::chrono::steady_clock::now();
	// NHL debugging: shader hash -> number of skip warnings printed.
	std::unordered_map<uint64_t, uint32_t> m_failed_shaders;
	std::unique_ptr<BackgroundCompiler>    m_compiler;

	vk::PipelineCache                     m_driver_cache = nullptr;
	std::filesystem::path                 m_driver_cache_path;
	std::chrono::steady_clock::time_point m_next_driver_cache_save;
	bool                                  m_driver_cache_dirty = false;

	std::unordered_map<GraphicsPipelineKey, Pipeline, GraphicsPipelineKeyHash> m_graphics_pipelines;
	std::unordered_map<uint64_t, Pipeline>                                     m_compute_pipelines;
	std::unordered_map<uint64_t, ShaderTessellationInputInfo>                  m_tess_layouts;
	// KYTY_PIPELINE_MEMO / NHL27PIPELINE: key and result of the previous GetGraphicsPipeline call.
	// Pipelines are never erased before destruction, so the pointer stays valid.
	GraphicsPipelineKey m_last_key {};
	Pipeline*           m_last_pipeline   = nullptr;
	uint64_t            m_last_compute_id = 0;
	// Records everything first created if a shader store is open, and writes the driver cache.
	ShaderStoreWriter m_store;

	// Legacy PipelineRecord warm-up (active when --shader-cache is off and --pre-gen is on).
	std::unique_ptr<PipelineRecord::RecordFile> m_record;
	const PipelineRecord::Program*              m_replaying = nullptr;
	std::unordered_map<uint64_t, uint32_t>      m_record_ordinals;

	void LockPrograms();
	void UnlockPrograms();
	[[nodiscard]] uint32_t RecordOrdinal(uint64_t id) const;
	void PrintStats(bool enabled);
	void ApplyExperiments();

	template <typename InputInfo>
	const ShaderModule* GetProgram(const ShaderParams& params, InputInfo& input_info,
	                               ShaderRecompiler::IR::PushData::Window& push_data,
	                               bool lock_held = false);
	template <typename InputInfo>
	const ShaderModule* GetProgramAhead(const ShaderParams& params, InputInfo& input_info,
	                                    ShaderRecompiler::IR::PushData::Window& push_data,
	                                    ProgramResolution& ahead);
	template <typename InputInfo>
	const ShaderModule* GetProgramAheadUnlocked(const ShaderParams& params, InputInfo& input_info,
	                                            ShaderRecompiler::IR::PushData::Window& push_data,
	                                            ProgramResolution& ahead);
	ShaderModule BuildModule(const ProgramKey& key, ShaderRecompiler::CompileOptions options,
	                         ShaderRecompiler::TranslateResult      translated,
	                         const ShaderRecompiler::IR::ResourceSpecialization& specialization,
	                         ShaderRecompiler::IR::PushData::Window push_data,
	                         std::span<const uint32_t>              function_code,
	                         std::vector<uint32_t>&                 spirv_out) const;
	ShaderModule& CompileModule(Program& program, const ProgramKey& key,
	                            ShaderRecompiler::CompileOptions       options,
	                            ShaderRecompiler::TranslateResult      translated,
	                            ShaderRecompiler::IR::PushData::Window push_data);
	void InitializeDriverCache();
	void InitializeShaderRecord();
	void WarmUp(PipelineRecord::Records& records);
	void RecordGraphicsPipeline(const GraphicsPipelineKey&             key,
	                            std::span<const ShaderVertexInputInfo> vertex_info,
	                            const ShaderPixelInputInfo*            ps_input_info);
	// Marks the driver cache changed and, once per interval, has the store thread write it.
	void CheckpointDriverCache();
	void WriteDriverCache() const;

	// pipelineSerialization.cpp
	void WarmUp(const std::filesystem::path& path);
	bool LoadRecord(std::span<const uint8_t>& records);
	void StoreModule(const ProgramKey& key, const Program& program, const ShaderModule& module,
	                 const std::vector<uint32_t>& spirv);
	void StorePipeline(const GraphicsPipelineKey& key);
	void StoreLayout(uint64_t key, const ShaderTessellationInputInfo& layout);
	// Every module by id, with id 0 naming an absent stage.
	[[nodiscard]] ModuleMap MapModules() const;
	// False when a stage id of the key is not in `modules`.
	bool CreateGraphicsPipeline(Pipeline& pipeline, const GraphicsPipelineKey& key,
	                            const ModuleMap& modules);
};

// The shader store of the running title; empty unless --shader-cache is on in a Release build
// without debug dumps, which change the SPIR-V.
std::filesystem::path ShaderStorePath();
// Host capabilities that change the emitted SPIR-V.
ShaderRecompiler::Spirv::Profile SpirvProfile(const GraphicContext& graphics);
void CompilePipelineModule(const GraphicContext& graphics, ShaderModule& module,
                           std::span<const uint32_t> spirv);

// Stages are indexed like GraphicsPipelineKey::stage_ids.
void CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            const GraphicsPipelineKey&                 key,
                            const std::array<const ShaderModule*, 4>& stages,
                            vk::PipelineCache                          driver_cache);
void CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            const ShaderModule& module, vk::PipelineCache driver_cache);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINECACHE_H_

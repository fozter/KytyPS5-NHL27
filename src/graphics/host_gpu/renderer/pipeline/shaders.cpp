#include "common/assert.h"
#include "common/common.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "gpu_blit_shaders/gpu_mesh_indirect_spv.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/pipeline/descriptorHeap.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/renderTarget.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/BufferFormat.h"
#include "graphics/shader/recompiler/backend/spirv/spirvHalfLanes.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/rectListShader.h"
#include "graphics/shader/shader.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <array>

#include <bit>
#include <cstring>
#include <fmt/format.h>
#include <string>
#include <limits>
#include <span>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics {

static void PrepareLaneDemandVariant(ShaderModule& module, std::span<const uint32_t> spirv) {
	struct Target {
		uint64_t shader;
		uint64_t original;
		uint64_t optimized;
		uint32_t replacements;
		bool faster_in_replay;
	};
	constexpr std::array targets {
	    Target {0xfb39f5b52977394c, 0xecb0bb5741ed2613, 0x15445f2df213a904, 338, true},
	    Target {0x21dfe29550e398a0, 0x84d6efba44664e1b, 0xac7a91210f0aed51, 1304, true},
	    Target {0x546f109cba124599, 0x2c26c6113625fd74, 0xfa6216d5995ccd19, 305, false}};
	static const bool fast_only = [] {
		const char* value = std::getenv("KYTY_DBG_LANE_DEMAND_FAST_ONLY");
		return value != nullptr && std::strcmp(value, "1") == 0;
	}();
	const auto target = std::ranges::find(targets, module.info.shader_hash, &Target::shader);
	if (target == targets.end() || (fast_only && !target->faster_in_replay) ||
	    XXH3_64bits(spirv.data(), spirv.size_bytes()) != target->original) {
		return;
	}
	std::vector<uint32_t> variant(spirv.begin(), spirv.end());
	const auto replaced = ShaderRecompiler::Spirv::RewriteLaneDemand(variant);
	if (replaced != target->replacements ||
	    XXH3_64bits(variant.data(), variant.size() * sizeof(uint32_t)) != target->optimized) {
		EXIT("Lane-demand A/B rewrite differs from the validated module");
	}
	module.lane_demand_spirv = std::move(variant);
	std::printf("NHL27LANEAB: shader=%016llx replaced=%u\n",
	            static_cast<unsigned long long>(target->shader), replaced);
	std::fflush(stdout);
}

void CompilePipelineModule(const GraphicContext& graphics, ShaderModule& module,
                           std::span<const uint32_t> spirv) {
	if (graphics.lane_demand_ab_enabled && module.info.stage == ShaderType::Compute) {
		PrepareLaneDemandVariant(module, spirv);
	}
	constexpr uint64_t ShaderHash = 0xfb39f5b52977394c;
	constexpr uint64_t ModuleHash = 0xecb0bb5741ed2613;
	const auto test = graphics.single_subgroup_lds_test;
	if (test == SingleSubgroupLdsTest::Off || module.info.stage != ShaderType::Compute ||
	    module.info.shader_hash != ShaderHash) {
		module.module = CompileSPV(spirv, graphics.device);
		return;
	}
	if (spirv.size_bytes() != 376580 || XXH3_64bits(spirv.data(), spirv.size_bytes()) != ModuleHash) {
		std::printf("NHL27LDSAB: target module differs from the measured module, scope unchanged\n");
		std::fflush(stdout);
		module.module = CompileSPV(spirv, graphics.device);
		return;
	}

	module.lds_barrier_test = true;
	if (test != SingleSubgroupLdsTest::Workgroup) {
		// In this module ID 34 is the existing Subgroup scope constant. Change only the execution
		// scope operands of the two barriers. Pipeline creation requires one full 32-lane subgroup.
		constexpr uint32_t SubgroupScopeId = 34;
		std::vector<uint32_t> variant(spirv.begin(), spirv.end());
		variant[35004] = SubgroupScopeId;
		variant[83638] = SubgroupScopeId;
		if (test == SingleSubgroupLdsTest::Subgroup) {
			module.module = CompileSPV(variant, graphics.device);
			return;
		}
		module.lds_subgroup_spirv = std::move(variant);
	}
	module.module = CompileSPV(spirv, graphics.device);
}

static vk::BlendFactor GetBlendFactor(uint32_t factor) {
	switch (static_cast<Prospero::BlendFactor>(factor)) {
		case Prospero::BlendFactor::kZero: return vk::BlendFactor::eZero;
		case Prospero::BlendFactor::kOne: return vk::BlendFactor::eOne;
		case Prospero::BlendFactor::kSrcColor: return vk::BlendFactor::eSrcColor;
		case Prospero::BlendFactor::kOneMinusSrcColor: return vk::BlendFactor::eOneMinusSrcColor;
		case Prospero::BlendFactor::kSrcAlpha: return vk::BlendFactor::eSrcAlpha;
		case Prospero::BlendFactor::kOneMinusSrcAlpha: return vk::BlendFactor::eOneMinusSrcAlpha;
		case Prospero::BlendFactor::kDstAlpha: return vk::BlendFactor::eDstAlpha;
		case Prospero::BlendFactor::kOneMinusDstAlpha: return vk::BlendFactor::eOneMinusDstAlpha;
		case Prospero::BlendFactor::kDstColor: return vk::BlendFactor::eDstColor;
		case Prospero::BlendFactor::kOneMinusDstColor: return vk::BlendFactor::eOneMinusDstColor;
		case Prospero::BlendFactor::kSrcAlphaSaturate: return vk::BlendFactor::eSrcAlphaSaturate;
		case Prospero::BlendFactor::kConstantColor: return vk::BlendFactor::eConstantColor;
		case Prospero::BlendFactor::kOneMinusConstantColor:
			return vk::BlendFactor::eOneMinusConstantColor;
		case Prospero::BlendFactor::kSrc1Color: return vk::BlendFactor::eSrc1Color;
		case Prospero::BlendFactor::kOneMinusSrc1Color: return vk::BlendFactor::eOneMinusSrc1Color;
		case Prospero::BlendFactor::kSrc1Alpha: return vk::BlendFactor::eSrc1Alpha;
		case Prospero::BlendFactor::kOneMinusSrc1Alpha: return vk::BlendFactor::eOneMinusSrc1Alpha;
		case Prospero::BlendFactor::kConstantAlpha: return vk::BlendFactor::eConstantAlpha;
		case Prospero::BlendFactor::kOneMinusConstantAlpha:
			return vk::BlendFactor::eOneMinusConstantAlpha;
		default: EXIT("unknown factor: %u\n", factor);
	}
	return vk::BlendFactor::eZero;
}

static vk::BlendOp GetBlendOp(uint32_t op) {
	switch (static_cast<Prospero::BlendOp>(op)) {
		case Prospero::BlendOp::kAdd: return vk::BlendOp::eAdd;
		case Prospero::BlendOp::kSubtract: return vk::BlendOp::eSubtract;
		case Prospero::BlendOp::kMin: return vk::BlendOp::eMin;
		case Prospero::BlendOp::kMax: return vk::BlendOp::eMax;
		case Prospero::BlendOp::kReverseSubtract: return vk::BlendOp::eReverseSubtract;
		default: EXIT("unknown op: %u\n", op);
	}
	return vk::BlendOp::eAdd;
}

static void AddLayoutBindings(std::vector<vk::DescriptorSetLayoutBinding>& descriptor_bindings,
                              const ShaderRecompiler::IR::CompiledShaderInfo& program,
                              vk::ShaderStageFlagBits              stage) {
	for (auto mask = program.bindings.descriptor_mask; mask != 0; mask &= mask - 1) {
		const auto index = std::countr_zero(mask);
		const auto kind = static_cast<ShaderRecompiler::IR::DescriptorBindingKind>(index);
		descriptor_bindings.push_back(
		    {ShaderRecompiler::IR::NativeBinding(program.stage, kind), NativeDescriptorType(kind),
		     program.bindings.descriptor_counts[index], stage, nullptr});
	}
}

// Creates the descriptor set layout and the pipeline layout that uses it.
static void CreateLayouts(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                          std::span<const vk::DescriptorSetLayoutBinding> bindings) {
	const auto& limits = graphics.GetPhysicalDeviceProperties().limits;
	uint64_t descriptor_count = 0;
	uint32_t sampled_images   = 0;
	uint32_t stage_count      = 0;
	uint64_t storage_buffers = 0;
	uint64_t samplers = 0;
	std::array<uint64_t, 32> stage_buffers {}, stage_resources {}, stage_samplers {};

	for (const auto& binding: bindings) {
		descriptor_count += binding.descriptorCount;
		if (binding.descriptorType == vk::DescriptorType::eSampledImage) {
			sampled_images += binding.descriptorCount;
			uint32_t stage_stage = 0;
			for (const auto& other: bindings) {
				if (other.descriptorType == vk::DescriptorType::eSampledImage &&
				    other.stageFlags == binding.stageFlags) {
					stage_stage += other.descriptorCount;
				}
			}
			stage_count = std::max(stage_count, stage_stage);
		}
		const bool storage = binding.descriptorType == vk::DescriptorType::eStorageBuffer;
		const bool sampler = binding.descriptorType == vk::DescriptorType::eSampler;
		if (storage) storage_buffers += binding.descriptorCount;
		if (sampler) samplers += binding.descriptorCount;
		for (auto stages = static_cast<uint32_t>(binding.stageFlags); stages != 0; stages &= stages - 1u) {
			const auto stage = std::countr_zero(stages);
			if (storage) stage_buffers[stage] += binding.descriptorCount;
			if (sampler) stage_samplers[stage] += binding.descriptorCount;
			else
				stage_resources[stage] += binding.descriptorCount;
			if (stage_buffers[stage] > limits.maxPerStageDescriptorStorageBuffers ||
			    stage_resources[stage] > limits.maxPerStageResources ||
			    stage_samplers[stage] > limits.maxPerStageDescriptorSamplers) {
				EXIT("native descriptor stage %u exceeds device limits: buffers=%" PRIu64
				     "/%u resources=%" PRIu64 "/%u samplers=%" PRIu64 "/%u\n", stage, stage_buffers[stage],
				     limits.maxPerStageDescriptorStorageBuffers, stage_resources[stage], limits.maxPerStageResources,
				     stage_samplers[stage], limits.maxPerStageDescriptorSamplers);
			}
		}
	}
	// Bindless image tables can need more sampled images than the device or a descriptor pool
	// provides: fail clearly instead of creating an invalid layout.
	if (sampled_images > limits.maxDescriptorSetSampledImages ||
	    stage_count > limits.maxPerStageDescriptorSampledImages ||
	    sampled_images > DescriptorHeap::MaxSampledImages) {
		EXIT("pipeline needs %u sampled images (%u in one stage); the device allows %u per set "
		     "and %u per stage, a descriptor pool holds %u\n",
		     sampled_images, stage_count, limits.maxDescriptorSetSampledImages,
		     limits.maxPerStageDescriptorSampledImages, DescriptorHeap::MaxSampledImages);
	}
	if (storage_buffers > limits.maxDescriptorSetStorageBuffers) {
		EXIT("native storage-buffer descriptors exceed device limit: %" PRIu64 "/%u\n",
		     storage_buffers, limits.maxDescriptorSetStorageBuffers);
	}
	if (samplers > limits.maxDescriptorSetSamplers) {
		EXIT("native sampler descriptors exceed device limit: %" PRIu64 "/%u\n",
		     samplers, limits.maxDescriptorSetSamplers);
	}
	pipeline.uses_push_descriptors = descriptor_count <= graphics.max_push_descriptors;

	vk::DescriptorSetLayoutCreateInfo create {};
	create.flags        = pipeline.uses_push_descriptors
	                          ? vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR
	                          : vk::DescriptorSetLayoutCreateFlags {};
	create.bindingCount = static_cast<uint32_t>(bindings.size());
	create.pBindings    = bindings.data();
	EXIT_IF(graphics.device.createDescriptorSetLayout(
	            &create, nullptr, &pipeline.descriptor_set_layout) != vk::Result::eSuccess);
	const vk::PushConstantRange push_constants {pipeline.push_stages, 0,
	                                            ShaderRecompiler::IR::NativePushConstantSize};
	const std::array set_layouts {pipeline.descriptor_set_layout, graphics.image_heap_layout};

	vk::PipelineLayoutCreateInfo pipeline_layout_info {};
	pipeline_layout_info.setLayoutCount         = pipeline.uses_image_heap ? 2u : 1u;
	pipeline_layout_info.pSetLayouts            = set_layouts.data();
	pipeline_layout_info.pushConstantRangeCount = 1;
	pipeline_layout_info.pPushConstantRanges    = &push_constants;

	EXIT_NOT_IMPLEMENTED(graphics.device.createPipelineLayout(&pipeline_layout_info, nullptr,
	                                                          &pipeline.pipeline_layout) !=
	                     vk::Result::eSuccess);
}

// Formats with a narrower host variant drop the components the shader does not read.
static vk::Format NarrowInputFormat(vk::Format format, uint32_t used_components) {
	switch (format) {
		case vk::Format::eR32G32B32A32Sfloat:
			switch (used_components) {
				case 1: return vk::Format::eR32Sfloat;
				case 2: return vk::Format::eR32G32Sfloat;
				case 3: return vk::Format::eR32G32B32Sfloat;
				default: return format;
			}
		case vk::Format::eR32G32B32Sfloat:
			switch (used_components) {
				case 1: return vk::Format::eR32Sfloat;
				case 2: return vk::Format::eR32G32Sfloat;
				default: return format;
			}
		case vk::Format::eR16G16B16A16Sfloat:
			switch (used_components) {
				case 1: return vk::Format::eR16Sfloat;
				case 2: return vk::Format::eR16G16Sfloat;
				default: return format;
			}
		case vk::Format::eR8G8B8A8Unorm:
			switch (used_components) {
				case 1: return vk::Format::eR8Unorm;
				case 2: return vk::Format::eR8G8Unorm;
				default: return format;
			}
		case vk::Format::eR8G8B8A8Snorm:
			return used_components == 2 ? vk::Format::eR8G8Snorm : format;
		case vk::Format::eR8G8B8A8Uint:
			switch (used_components) {
				case 1: return vk::Format::eR8Uint;
				case 2: return vk::Format::eR8G8Uint;
				default: return format;
			}
		default: return format;
	}
}

// The host format of a vertex input attribute; 0 used components keeps every component.
static vk::Format InputFormat(uint8_t raw_format, uint32_t used_components) {
	switch (raw_format) {
		// Temporary: invalid PS5 buffer format 113 (VertexAttribFormat::k16_16SInt).
		case 113: return NarrowInputFormat(vk::Format::eR32G32B32A32Sfloat, used_components);
		case 121: return vk::Format::eR16G16Sfloat;
		default: break;
	}
	const auto guest_format = static_cast<Prospero::BufferFormat>(raw_format);
	const auto format       = VulkanFormat(guest_format);
	if (format == vk::Format::eUndefined ||
	    ShaderRecompiler::Format::GetFormatInfo(guest_format).component_count == 0) {
		EXIT("unknown vertex format: fmt = %u\n", raw_format);
	}
	return NarrowInputFormat(format, used_components);
}

// Debugging: KYTY_DBG_PIPELINE_STATS=<hex hash>[,...] (or "all") captures driver statistics (VGPRs,
// spills, instruction counts) and internal representations (ISA) of pipelines that use those
// shaders. Statistics print as NHL27PSTAT lines; each representation goes to _Shaders.
static bool PipelineStatsWanted(const GraphicContext& graphics, std::initializer_list<uint64_t> hashes) {
	if (!graphics.pipeline_stats_enabled) {
		return false;
	}
	static const std::pair<bool, std::vector<uint64_t>> wanted = [] {
		std::vector<uint64_t> list;
		const char*           v = std::getenv("KYTY_DBG_PIPELINE_STATS");
		if (v == nullptr) return std::pair {false, list};
		if (std::strcmp(v, "all") == 0) return std::pair {true, list};
		for (const char* p = v; *p != '\0';) {
			char*      end   = nullptr;
			const auto value = std::strtoull(p, &end, 16);
			if (end == p) break;
			list.push_back(value);
			p = (*end == ',') ? end + 1 : end;
		}
		return std::pair {false, list};
	}();
	if (wanted.first) return true;
	return std::any_of(hashes.begin(), hashes.end(), [](uint64_t hash) {
		return hash != 0 && std::find(wanted.second.begin(), wanted.second.end(), hash) != wanted.second.end();
	});
}

static void ReportPipelineStats(GraphicContext& graphics, vk::Pipeline pipeline, const char* kind,
                                uint64_t hash_a, uint64_t hash_b) {
	auto* const device       = static_cast<VkDevice>(graphics.device);
	const auto  get_props    = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
        VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr(device, "vkGetPipelineExecutablePropertiesKHR"));
	const auto  get_stats    = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(
        VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr(device, "vkGetPipelineExecutableStatisticsKHR"));
	const auto  get_internal = reinterpret_cast<PFN_vkGetPipelineExecutableInternalRepresentationsKHR>(
	    VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr(device,
	                                                      "vkGetPipelineExecutableInternalRepresentationsKHR"));
	if (get_props == nullptr || get_stats == nullptr) {
		return;
	}
	VkPipelineInfoKHR info {VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
	info.pipeline   = static_cast<VkPipeline>(pipeline);
	uint32_t count  = 0;
	get_props(device, &info, &count, nullptr);
	std::vector<VkPipelineExecutablePropertiesKHR> props(count, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
	get_props(device, &info, &count, props.data());
	static std::atomic<uint32_t> serial {0};
	for (uint32_t e = 0; e < count; ++e) {
		VkPipelineExecutableInfoKHR exec {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
		exec.pipeline        = info.pipeline;
		exec.executableIndex = e;
		uint32_t stat_count  = 0;
		get_stats(device, &exec, &stat_count, nullptr);
		std::vector<VkPipelineExecutableStatisticKHR> stats(stat_count, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
		get_stats(device, &exec, &stat_count, stats.data());
		std::string line;
		for (const auto& stat: stats) {
			char value[64];
			switch (stat.format) {
				case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR: std::snprintf(value, sizeof(value), "%u", stat.value.b32); break;
				case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR: std::snprintf(value, sizeof(value), "%lld", static_cast<long long>(stat.value.i64)); break;
				case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR: std::snprintf(value, sizeof(value), "%llu", static_cast<unsigned long long>(stat.value.u64)); break;
				default: std::snprintf(value, sizeof(value), "%g", stat.value.f64); break;
			}
			line += std::string(" ") + stat.name + "=" + value;
		}
		std::printf("NHL27PSTAT: %s a=%016llx b=%016llx exec=%u stage=%s subgroup=%u%s\n", kind,
		            static_cast<unsigned long long>(hash_a), static_cast<unsigned long long>(hash_b), e,
		            props[e].name, props[e].subgroupSize, line.c_str());
		if (get_internal == nullptr) continue;
		uint32_t rep_count = 0;
		get_internal(device, &exec, &rep_count, nullptr);
		std::vector<VkPipelineExecutableInternalRepresentationKHR> reps(rep_count, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR});
		get_internal(device, &exec, &rep_count, reps.data());
		std::vector<std::vector<char>> storage(rep_count);
		for (uint32_t r = 0; r < rep_count; ++r) {
			storage[r].resize(reps[r].dataSize);
			reps[r].pData = storage[r].data();
		}
		get_internal(device, &exec, &rep_count, reps.data());
		for (uint32_t r = 0; r < rep_count; ++r) {
			const auto path = Config::GetShaderLogFolder() /
			                  fmt::format("pstat_{:04d}_{}_{:016x}_{:016x}_{}_{}.txt", serial++, kind, hash_a,
			                              hash_b, e, reps[r].name);
			Common::File::CreateDirectories(path.parent_path());
			if (FILE* file = std::fopen(Common::PathToString(path).c_str(), "wb"); file != nullptr) {
				std::fwrite(storage[r].data(), 1, reps[r].dataSize, file);
				std::fclose(file);
			}
		}
	}
	std::fflush(stdout);
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
void CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            const GraphicsPipelineKey&                 key,
                            const std::array<const ShaderModule*, 4>& stages,
                            vk::PipelineCache                          driver_cache) {
	const auto& rendering     = key.rendering;
	const auto& vertex_input  = key.vertex_input;
	const auto& static_params = key.static_params;
	const auto& vertex        = *stages[0];
	const auto* pixel         = stages[3];
	const bool  with_depth    = rendering.depth_format != vk::Format::eUndefined ||
	                            rendering.stencil_format != vk::Format::eUndefined;
	const bool  mesh          = vertex.info.stage == ShaderType::Mesh;
	EXIT_NOT_IMPLEMENTED(mesh && !graphics.mesh_shader_enabled);
	const bool rect_list = static_params.patch_control_points != 0 && stages[1] == nullptr;

	vk::ShaderModule tess_control_shader_module = nullptr;
	vk::ShaderModule tess_eval_shader_module    = nullptr;
	const auto       task_module =
	    vertex.mesh_task ? CompileSPV(GPU_MESH_INDIRECT_SPV, graphics.device) : vk::ShaderModule {};

	if (rect_list) {
		std::span<const RectListParameter> parameters;
		if (pixel != nullptr) parameters = pixel->rect_parameters;
		const auto shaders = BuildRectListShaders(parameters, vertex.info.param_export_mask);
		tess_control_shader_module = CompileSPV(shaders.control, graphics.device);
		tess_eval_shader_module    = CompileSPV(shaders.evaluation, graphics.device);
	}

	vk::PipelineShaderStageCreateInfo shader_stages[4] {};
	uint32_t                          shader_stage_count = 0;
	for (const auto* stage: stages) {
		if (stage != nullptr) {
			shader_stages[shader_stage_count++] = {.stage  = NativeShaderStage(stage->info.stage),
			                                       .module = stage->module,
			                                       .pName  = "main"};
		}
	}
	if (task_module) {
		shader_stages[shader_stage_count++] = {.stage  = vk::ShaderStageFlagBits::eTaskEXT,
		                                       .module = task_module,
		                                       .pName  = "main"};
	}
	if (rect_list) {
		shader_stages[shader_stage_count++] = {.stage =
		                                           vk::ShaderStageFlagBits::eTessellationControl,
		                                       .module = tess_control_shader_module,
		                                       .pName  = "main"};
		shader_stages[shader_stage_count++] = {.stage =
		                                           vk::ShaderStageFlagBits::eTessellationEvaluation,
		                                       .module = tess_eval_shader_module,
		                                       .pName  = "main"};
	}

	vk::VertexInputAttributeDescription input_attr[ShaderVertexInputInfo::RES_MAX] {};
	vk::VertexInputBindingDescription   input_desc[ShaderVertexInputInfo::RES_MAX] {};

	for (uint32_t binding = 0; binding < vertex_input.binding_count; binding++) {
		input_desc[binding].binding   = binding;
		input_desc[binding].stride    = vertex_input.bindings[binding].stride;
		input_desc[binding].inputRate = vertex_input.bindings[binding].instance
		                                    ? vk::VertexInputRate::eInstance
		                                    : vk::VertexInputRate::eVertex;
	}
	for (uint32_t index = 0; index < vertex_input.attribute_count; index++) {
		input_attr[index].binding  = vertex_input.attributes[index].binding;
		input_attr[index].location = index;
		input_attr[index].offset   = vertex_input.attributes[index].offset;
		input_attr[index].format   = InputFormat(vertex_input.attributes[index].format,
		                                         vertex.info.info.vertex_fetch_components[index]);
	}

	vk::PipelineVertexInputStateCreateInfo vertex_input_info {};
	vertex_input_info.vertexBindingDescriptionCount   = vertex_input.binding_count;
	vertex_input_info.pVertexBindingDescriptions      = input_desc;
	vertex_input_info.vertexAttributeDescriptionCount = vertex_input.attribute_count;
	vertex_input_info.pVertexAttributeDescriptions    = input_attr;

	vk::PipelineInputAssemblyStateCreateInfo input_assembly {};
	input_assembly.topology = static_params.topology;
	input_assembly.primitiveRestartEnable =
	    static_params.primitive_restart_enable ? VK_TRUE : VK_FALSE;

	vk::PipelineViewportDepthClipControlCreateInfoEXT depth_clip_control {};
	depth_clip_control.negativeOneToOne = (static_params.negative_one_to_one ? VK_TRUE : VK_FALSE);

	vk::PipelineViewportStateCreateInfo viewport_state {};
	viewport_state.pNext = &depth_clip_control;

	vk::PipelineRasterizationDepthClipStateCreateInfoEXT clip_ext {};
	clip_ext.depthClipEnable = static_params.depth_clip_enable ? VK_TRUE : VK_FALSE;

	vk::PipelineRasterizationStateCreateInfo rasterizer {};
	// MoltenVK lacks VK_EXT_depth_clip_enable; omit the depth-clip struct on macOS and accept
	// Vulkan's default depth clipping (enabled) instead of the PS5's clamp behavior.
#if !defined(__APPLE__)
	// The DB clamps depth to the viewport range after polygon offset is applied.
	rasterizer.depthClampEnable = VK_TRUE;
	rasterizer.pNext = &clip_ext;
#endif
	vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT provoking_vertex {};
	EXIT_NOT_IMPLEMENTED(static_params.provoking_vtx_last &&
	                     !graphics.provoking_vertex_last_enabled);
	if (graphics.provoking_vertex_last_enabled) {
		provoking_vertex.provokingVertexMode = static_params.provoking_vtx_last
		    ? vk::ProvokingVertexModeEXT::eLastVertex : vk::ProvokingVertexModeEXT::eFirstVertex;
		provoking_vertex.pNext = rasterizer.pNext;
		rasterizer.pNext = &provoking_vertex;
	}
	rasterizer.polygonMode = static_params.polygon_mode;

	vk::PipelineMultisampleStateCreateInfo multisampling {};
	multisampling.sampleShadingEnable  = static_params.sample_shading_enable ? VK_TRUE : VK_FALSE;
	multisampling.rasterizationSamples = vulkan_sample_count(static_params.samples);
	multisampling.minSampleShading     = 1.0f;
	multisampling.alphaToCoverageEnable =
	    static_params.alpha_to_coverage_enable ? VK_TRUE : VK_FALSE;

	vk::PipelineColorBlendAttachmentState color_blend_attachment[RENDER_COLOR_ATTACHMENTS_MAX] = {};
	for (uint32_t i = 0; i < rendering.color_count; i++) {
		EXIT_NOT_IMPLEMENTED((static_params.color_mask[i] & ~0x0fu) != 0);
		color_blend_attachment[i].colorWriteMask =
		    vk::ColorComponentFlags {static_params.color_mask[i]};
		color_blend_attachment[i].blendEnable = static_params.blend_enable[i] ? VK_TRUE : VK_FALSE;
		color_blend_attachment[i].srcColorBlendFactor =
		    GetBlendFactor(static_params.color_srcblend[i]);
		color_blend_attachment[i].dstColorBlendFactor =
		    GetBlendFactor(static_params.color_destblend[i]);
		color_blend_attachment[i].colorBlendOp = GetBlendOp(static_params.color_comb_fcn[i]);
		color_blend_attachment[i].srcAlphaBlendFactor =
		    (static_params.separate_alpha_blend[i]
		         ? GetBlendFactor(static_params.alpha_srcblend[i])
		         : color_blend_attachment[i].srcColorBlendFactor);
		color_blend_attachment[i].dstAlphaBlendFactor =
		    (static_params.separate_alpha_blend[i]
		         ? GetBlendFactor(static_params.alpha_destblend[i])
		         : color_blend_attachment[i].dstColorBlendFactor);
		color_blend_attachment[i].alphaBlendOp =
		    (static_params.separate_alpha_blend[i] ? GetBlendOp(static_params.alpha_comb_fcn[i])
		                                           : color_blend_attachment[i].colorBlendOp);
	}

	vk::PipelineColorBlendStateCreateInfo color_blending {};
	color_blending.attachmentCount = rendering.color_count;
	color_blending.pAttachments    = color_blend_attachment;

	std::vector<vk::DescriptorSetLayoutBinding> descriptor_bindings;
	pipeline.push_stages = vk::ShaderStageFlagBits::eFragment;
	if (task_module) {
		pipeline.push_stages |= vk::ShaderStageFlagBits::eTaskEXT;
	}
	for (const auto* stage: stages) {
		if (stage != nullptr) {
			const auto native_stage = NativeShaderStage(stage->info.stage);
			AddLayoutBindings(descriptor_bindings, stage->info, native_stage);
			pipeline.uses_image_heap |= stage->info.info.uses_image_heap;
			pipeline.push_stages |= native_stage;
		}
	}
	CreateLayouts(graphics, pipeline, descriptor_bindings);

	vk::PipelineDepthStencilStateCreateInfo depth_stencil_info {};

	std::vector<vk::DynamicState> dynamic_states {
	    vk::DynamicState::eViewportWithCount,
	    vk::DynamicState::eScissorWithCount,
	    vk::DynamicState::eLineWidth,
	    vk::DynamicState::eCullMode,
	    vk::DynamicState::eFrontFace,
	    vk::DynamicState::eDepthTestEnable,
	    vk::DynamicState::eDepthWriteEnable,
	    vk::DynamicState::eDepthCompareOp,
	    vk::DynamicState::eDepthBiasEnable,
	    vk::DynamicState::eDepthBias,
	    vk::DynamicState::eStencilTestEnable,
	    vk::DynamicState::eStencilOp,
	    vk::DynamicState::eStencilCompareMask,
	    vk::DynamicState::eStencilReference,
	    vk::DynamicState::eStencilWriteMask,
	    vk::DynamicState::eBlendConstants,
	};
#if !defined(__APPLE__)
	dynamic_states.push_back(vk::DynamicState::eDepthBoundsTestEnable);
	dynamic_states.push_back(vk::DynamicState::eDepthBounds);
#endif
	if (graphics.attachment_feedback_loop_enabled) {
		dynamic_states.push_back(vk::DynamicState::eAttachmentFeedbackLoopEnableEXT);
	}

	vk::PipelineDynamicStateCreateInfo dynamic_state {};
	dynamic_state.dynamicStateCount = static_cast<uint32_t>(dynamic_states.size());
	dynamic_state.pDynamicStates    = dynamic_states.data();

	vk::GraphicsPipelineCreateInfo  pipeline_info {};
	vk::PipelineRenderingCreateInfo rendering_info {};
	rendering_info.colorAttachmentCount    = rendering.color_count;
	rendering_info.pColorAttachmentFormats = rendering.color_formats.data();
	rendering_info.depthAttachmentFormat   = rendering.depth_format;
	rendering_info.stencilAttachmentFormat = rendering.stencil_format;
	pipeline_info.pNext                    = &rendering_info;
	pipeline_info.stageCount               = shader_stage_count;
	pipeline_info.pStages                  = shader_stages;
	pipeline_info.pVertexInputState        = mesh ? nullptr : &vertex_input_info;
	pipeline_info.pInputAssemblyState      = mesh ? nullptr : &input_assembly;
	vk::PipelineTessellationStateCreateInfo tessellation_state {};
	tessellation_state.patchControlPoints = static_params.patch_control_points;
	pipeline_info.pTessellationState =
	    static_params.patch_control_points != 0 ? &tessellation_state : nullptr;
	pipeline_info.pViewportState      = &viewport_state;
	pipeline_info.pRasterizationState = &rasterizer;
	pipeline_info.pMultisampleState   = &multisampling;
	pipeline_info.pDepthStencilState  = (with_depth ? &depth_stencil_info : nullptr);
	pipeline_info.pColorBlendState    = &color_blending;
	pipeline_info.pDynamicState       = &dynamic_state;
	pipeline_info.layout              = pipeline.pipeline_layout;

	EXIT_IF(pipeline.pipeline != nullptr);

	if (graphics_debug_dump_enabled()) {
		LOGF("PipelineTrace: vkCreateGraphicsPipelines begin VS=%" PRIu64 " PS=%" PRIu64
		     " topology=%" PRIu32 " color_mask=0x%08" PRIx32
		     " depth=%s blend=%s dyn_states=%" PRIu32 "\n",
		     vertex.id, pixel != nullptr ? pixel->id : 0,
		     static_cast<uint32_t>(static_params.topology), static_params.color_mask[0],
		     (with_depth ? "true" : "false"), (static_params.blend_enable[0] ? "true" : "false"),
		     dynamic_state.dynamicStateCount);
	}
	const uint64_t stats_vs = vertex.info.shader_hash;
	const uint64_t stats_ps = pixel != nullptr ? pixel->info.shader_hash : 0;
	const bool     stats    = PipelineStatsWanted(graphics, {stats_vs, stats_ps});
	if (stats) {
		pipeline_info.flags |= vk::PipelineCreateFlagBits::eCaptureStatisticsKHR |
		                       vk::PipelineCreateFlagBits::eCaptureInternalRepresentationsKHR;
	}
	const auto result = graphics.device.createGraphicsPipelines(
	    stats ? nullptr : driver_cache, 1, &pipeline_info, nullptr, &pipeline.pipeline);
	if (stats && result == vk::Result::eSuccess) {
		ReportPipelineStats(graphics, pipeline.pipeline, "gfx", stats_vs, stats_ps);
	}
	if (graphics_debug_dump_enabled()) {
		LOGF("PipelineTrace: vkCreateGraphicsPipelines done result=%s pipeline=%p\n",
		     vk::to_string(result).c_str(), static_cast<void*>(pipeline.pipeline));
	}
	if (result != vk::Result::eSuccess) {
		std::printf("vkCreateGraphicsPipelines failed: %s\n", vk::to_string(result).c_str());
		std::fflush(stdout);
		if (result == vk::Result::eErrorDeviceLost) {
			ReportDeviceLost(graphics);
		}
	}
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);

	graphics.device.destroyShaderModule(tess_control_shader_module, nullptr);
	graphics.device.destroyShaderModule(tess_eval_shader_module, nullptr);
	graphics.device.destroyShaderModule(task_module, nullptr);
}

void CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            const ShaderModule& module, vk::PipelineCache driver_cache) {
	vk::PipelineShaderStageCreateInfo                     comp_shader_stage_info {};
	vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo comp_subgroup_size {};
	comp_shader_stage_info.stage  = vk::ShaderStageFlagBits::eCompute;
	comp_shader_stage_info.module = module.module;
	comp_shader_stage_info.pName  = "main";
	const auto wave_size = module.info.wave_size;
	if (graphics.compute_subgroup_size_control_enabled &&
	    wave_size >= graphics.min_subgroup_size && wave_size <= graphics.max_subgroup_size) {
		comp_subgroup_size.requiredSubgroupSize = wave_size;
		comp_shader_stage_info.pNext            = &comp_subgroup_size;
	}
	if (module.lds_barrier_test) {
		comp_shader_stage_info.flags |= vk::PipelineShaderStageCreateFlagBits::eRequireFullSubgroups;
	}

	std::vector<vk::DescriptorSetLayoutBinding> descriptor_bindings;
	AddLayoutBindings(descriptor_bindings, module.info, vk::ShaderStageFlagBits::eCompute);
	pipeline.uses_image_heap = module.info.info.uses_image_heap;
	pipeline.push_stages     = vk::ShaderStageFlagBits::eCompute;
	CreateLayouts(graphics, pipeline, descriptor_bindings);

	vk::ComputePipelineCreateInfo info {};
	if (module.info.info.uses_gds) {
		info.flags = vk::PipelineCreateFlagBits::eDispatchBase;
	}
	info.stage  = comp_shader_stage_info;
	info.layout = pipeline.pipeline_layout;

	EXIT_IF(pipeline.pipeline != nullptr);

	LOGF("PipelineTrace: vkCreateComputePipelines begin layout=%p\n",
	     static_cast<void*>(pipeline.pipeline_layout));
	const uint64_t stats_cs = module.info.shader_hash;
	const bool     stats    = PipelineStatsWanted(graphics, {stats_cs});
	if (stats) {
		info.flags |= vk::PipelineCreateFlagBits::eCaptureStatisticsKHR |
		              vk::PipelineCreateFlagBits::eCaptureInternalRepresentationsKHR;
	}
	const auto result = graphics.device.createComputePipelines(
	    stats ? nullptr : driver_cache, 1, &info, nullptr, &pipeline.pipeline);
	if (stats && result == vk::Result::eSuccess) {
		ReportPipelineStats(graphics, pipeline.pipeline, "cs", stats_cs, 0);
	}
	LOGF("PipelineTrace: vkCreateComputePipelines done result=%s pipeline=%p\n",
	     vk::to_string(result).c_str(), static_cast<void*>(pipeline.pipeline));
	if (result != vk::Result::eSuccess) {
		std::printf("vkCreateComputePipelines failed: %s (CS hash 0x%016llx)\n",
		            vk::to_string(result).c_str(),
		            static_cast<unsigned long long>(module.info.shader_hash));
		std::fflush(stdout);
		if (result == vk::Result::eErrorDeviceLost) {
			ReportDeviceLost(graphics);
		}
	}
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);

	if (module.lds_barrier_test) {
		std::printf("NHL27LDSAB: shader=fb39f5b52977394c scope=%s full_subgroup=32 barriers=2\n",
		            graphics.single_subgroup_lds_test == SingleSubgroupLdsTest::Subgroup
		                ? "subgroup" : "workgroup");
		std::fflush(stdout);
	}
	const auto create_variant = [&](std::span<const uint32_t> spirv, vk::Pipeline& variant,
	                                const char* kind) {
		const auto shader = CompileSPV(spirv, graphics.device);
		info.stage.module = shader;
		const auto result = graphics.device.createComputePipelines(
		    stats ? nullptr : driver_cache, 1, &info, nullptr, &variant);
		graphics.device.destroyShaderModule(shader, nullptr);
		RequireVulkanSuccess(result, kind);
		if (stats) {
			ReportPipelineStats(graphics, variant, kind, stats_cs, 0);
		}
	};
	if (!module.lds_subgroup_spirv.empty()) {
		create_variant(module.lds_subgroup_spirv, pipeline.lds_subgroup_pipeline, "cs-subgroup");
		std::puts("NHL27LDSAB: shader=fb39f5b52977394c scope=subgroup full_subgroup=32 barriers=2");
		std::fflush(stdout);
	}
	if (!module.lane_demand_spirv.empty()) {
		create_variant(module.lane_demand_spirv, pipeline.lane_demand_pipeline, "cs-lane-demand");
		std::printf("NHL27LANEAB: shader=%016llx pipelines=control,lane-demand\n",
		            static_cast<unsigned long long>(stats_cs));
		std::fflush(stdout);
	}
}

} // namespace Libs::Graphics

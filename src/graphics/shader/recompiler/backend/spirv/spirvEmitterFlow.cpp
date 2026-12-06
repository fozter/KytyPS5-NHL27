#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInstructions.h"

#include "common/logging/log.h"
#include "graphics/shader/shader.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <optional>

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {
namespace {

bool UserDataDwordIndex(const EmitterState& state, IR::ScalarReg reg, uint32_t& dword_index) {
	const auto register_index = IR::RegIndex(reg);
	const auto& registers = state.program.info.user_data_registers;
	const auto  found     = std::lower_bound(registers.begin(), registers.end(), register_index);
	if (found == registers.end() || *found != register_index) {
		return false;
	}
	dword_index = static_cast<uint32_t>(found - registers.begin());
	return true;
}

uint32_t EmitBuiltinU32(EmitterState& state, IR::StageInputKind kind, uint32_t component) {
	if (kind == IR::StageInputKind::LocalInvocationIndex) {
		return EmitLocalInvocationIndex(state);
	}
	if (state.lane_count == 2 && (kind == IR::StageInputKind::LocalInvocationId ||
	                              kind == IR::StageInputKind::GlobalInvocationId)) {
		const auto* cs      = ShaderWorkgroupInput(state.program.stage, state.input_info);
		uint32_t    divisor = 1;
		for (uint32_t axis = 0; axis < component; axis++) {
			divisor *= std::max(cs->threads_num[axis], 1u);
		}
		const auto size    = std::max(cs->threads_num[component], 1u);
		const auto divided = EmitBinaryU32(state, spv::OpUDiv, EmitLocalInvocationIndex(state),
		                                   ConstantU32(state, divisor));
		const auto local   = EmitBinaryU32(state, spv::OpUMod, divided, ConstantU32(state, size));
		if (kind == IR::StageInputKind::LocalInvocationId) {
			return local;
		}
		const auto group = EmitInputComponentU32(state, IR::StageInputKind::WorkgroupId, component);
		return EmitAddU32(state, local,
		                  EmitBinaryU32(state, spv::OpIMul, group, ConstantU32(state, size)));
	}
	const bool centroid = kind == IR::StageInputKind::BaryCoordSmoothCentroid;
	const bool sample = kind == IR::StageInputKind::BaryCoordSmoothSample;
	const auto variable = InputVariableForKind(
	    state, centroid || sample ? IR::StageInputKind::BaryCoordSmooth : kind);
	if (variable == 0) {
		return ConstantU32(state, 0);
	}
	if (kind == IR::StageInputKind::FrontFacing) {
		const auto value = state.builder.AllocateId();
		const auto bits  = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, TypeBool(state), value, variable);
		// SPI_BARYC_CNTL.FRONT_FACE_ALL_BITS selects integer 1/0 instead
		// of the default float +1.0/-1.0 bit patterns in the guest VGPR.
		const auto* ps = state.input_info.pixel;
		const bool integer_encoding = ps != nullptr && ps->ps_front_face_all_bits;
		state.builder.AddFunction(spv::OpSelect, TypeU32(state), bits, value,
		                          ConstantU32(state, integer_encoding ? 1u : 0x3f800000u),
		                          ConstantU32(state, integer_encoding ? 0u : 0xbf800000u));
		return bits;
	}
	if (kind == IR::StageInputKind::DrawIndex || kind == IR::StageInputKind::VertexIndex || kind == IR::StageInputKind::InstanceIndex ||
	    kind == IR::StageInputKind::InvocationId || kind == IR::StageInputKind::PrimitiveId ||
	    kind == IR::StageInputKind::Layer || kind == IR::StageInputKind::SampleId ||
	    kind == IR::StageInputKind::BaseVertex || kind == IR::StageInputKind::BaseInstance) {
		const auto value = state.builder.AllocateId();
		const auto bits  = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, TypeI32(state), value, variable);
		state.builder.AddFunction(spv::OpBitcast, TypeU32(state), bits, value);
		return bits;
	}
	if (kind == IR::StageInputKind::FragCoord || kind == IR::StageInputKind::TessCoord) {
		const auto pointer = state.builder.AllocateId();
		const auto value   = state.builder.AllocateId();
		const auto bits    = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAccessChain,
		                          TypePointer(state, spv::StorageClassInput, TypeF32(state)),
		                          pointer, variable, ConstantU32(state, component));
		state.builder.AddFunction(spv::OpLoad, TypeF32(state), value, pointer);
		state.builder.AddFunction(spv::OpBitcast, TypeU32(state), bits, value);
		return bits;
	}
	if (centroid || sample || kind == IR::StageInputKind::BaryCoordSmooth ||
	    kind == IR::StageInputKind::BaryCoordNoPerspective) {
		const auto value   = state.builder.AllocateId();
		const auto bits    = state.builder.AllocateId();
		if (centroid || sample) {
			const auto coordinates = state.builder.AllocateId();
			state.builder.RequireCapability(spv::CapabilityInterpolationFunction);
			if (sample) {
				const auto sample_id = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpLoad, TypeI32(state), sample_id,
				                          InputVariableForKind(state, IR::StageInputKind::SampleId));
				state.builder.AddFunction(spv::OpExtInst, TypeF32Vector(state, 3), coordinates,
				                          GlslStd450(state), GLSLstd450InterpolateAtSample,
				                          variable, sample_id);
			} else {
				state.builder.AddFunction(spv::OpExtInst, TypeF32Vector(state, 3), coordinates,
				                          GlslStd450(state), GLSLstd450InterpolateAtCentroid, variable);
			}
			state.builder.AddFunction(spv::OpCompositeExtract, TypeF32(state), value,
			                          coordinates, component + 1u);
		} else {
			const auto pointer = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpAccessChain,
			                          TypePointer(state, spv::StorageClassInput, TypeF32(state)),
			                          pointer, variable, ConstantU32(state, component + 1u));
			state.builder.AddFunction(spv::OpLoad, TypeF32(state), value, pointer);
		}
		state.builder.AddFunction(spv::OpBitcast, TypeU32(state), bits, value);
		return bits;
	}
	return EmitInputComponentU32(state, kind, component);
}

// Whether EXEC enables a source lane within the caller's 32-lane half.
uint32_t EmitSourceLaneActive(ValueEmitContext& ctx, uint32_t exec, uint32_t lane) {
	auto&      state  = ctx.state;
	const auto scope  = ConstantU32(state, spv::ScopeSubgroup);
	const auto ballot = EmitNative<spv::OpGroupNonUniformBallot, IR::Type::U32x4>(state, scope, exec);
	if (ctx.half != 0) {
		lane = EmitAndConstant(state, lane, 31);
	}
	return EmitNative<spv::OpGroupNonUniformBallotBitExtract, IR::Type::U1>(state, scope, ballot,
	                                                                        lane);
}

// Whether this DPP instruction should use fragment-quad broadcasts based on gl_FragCoord
// rather than subgroup lane IDs (NVIDIA quad lanes need not align with SubgroupLocalInvocationId).
bool PixelQuadDppEnabled(const EmitterState& state) {
	return state.program.stage == ShaderType::Pixel && state.lane_count == 1 &&
	       state.input_info.pixel != nullptr && state.input_info.pixel->pixel_quad_correct;
}

bool UsePixelQuadDpp(const EmitterState& state, const IR::DppMoveFlags& flags) {
	return PixelQuadDppEnabled(state) && !flags.dpp8 && flags.control <= 0xffu;
}

uint32_t EmitPixelQuadSourceShift(EmitterState& state) {
	const auto frag = InputVariableForKind(state, IR::StageInputKind::FragCoord);
	EXIT_IF(frag == 0);
	const auto axis = [&](uint32_t component) {
		const auto ptr     = state.builder.AllocateId();
		const auto value   = state.builder.AllocateId();
		const auto floored = state.builder.AllocateId();
		const auto integer = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAccessChain,
		                          TypePointer(state, spv::StorageClassInput, TypeF32(state)), ptr,
		                          frag, ConstantU32(state, component));
		state.builder.AddFunction(spv::OpLoad, TypeF32(state), value, ptr);
		state.builder.AddFunction(spv::OpExtInst, TypeF32(state), floored, GlslStd450(state),
		                          GLSLstd450Floor, value);
		state.builder.AddFunction(spv::OpConvertFToU, TypeU32(state), integer, floored);
		return EmitBinaryU32(state, spv::OpBitwiseAnd, integer, ConstantU32(state, 1));
	};
	const auto x     = axis(0);
	const auto y     = axis(1);
	const auto own   = EmitBinaryU32(state, spv::OpBitwiseOr, x,
	                                 EmitBinaryU32(state, spv::OpShiftLeftLogical, y,
	                                               ConstantU32(state, 1)));
	return EmitBinaryU32(state, spv::OpShiftLeftLogical, own, ConstantU32(state, 1));
}

bool PixelQuadControlIsUniformBroadcast(uint32_t control, uint32_t& lane) {
	const uint32_t c0 = control & 3u;
	if (c0 == ((control >> 2u) & 3u) && c0 == ((control >> 4u) & 3u) &&
	    c0 == ((control >> 6u) & 3u)) {
		lane = c0;
		return true;
	}
	return false;
}

bool PixelQuadControlIsSwap(uint32_t control, uint32_t& direction) {
	switch (control) {
		case 0xb1u: direction = 0u; return true; // (1, 0, 3, 2) Horizontal
		case 0x4eu: direction = 1u; return true; // (2, 3, 0, 1) Vertical
		case 0x1bu: direction = 2u; return true; // (3, 2, 1, 0) Diagonal
		default: return false;
	}
}

bool PixelQuadControlNeedsSourceLane(uint32_t control) {
	if (!ShaderPixelQuadOpt()) {
		return true;
	}
	uint32_t unused = 0;
	return control != 0xe4u && !PixelQuadControlIsUniformBroadcast(control, unused) &&
	       !PixelQuadControlIsSwap(control, unused);
}

uint32_t EmitPixelQuadSourceLane(EmitterState& state, uint32_t control) {
	state.builder.RequireCapability(spv::CapabilityGroupNonUniform);
	state.builder.RequireCapability(spv::CapabilityGroupNonUniformQuad);
	const auto shift = (ShaderPixelQuadHoist() || ShaderPixelQuadOpt())
	                       ? state.pixel_quad_source_shift
	                       : EmitPixelQuadSourceShift(state);
	EXIT_IF(shift == 0);
	return EmitBinaryU32(
	    state, spv::OpBitwiseAnd,
	    EmitBinaryU32(state, spv::OpShiftRightLogical, ConstantU32(state, control), shift),
	    ConstantU32(state, 3));
}

// Specialized pixel-quad permute (KYTY_PIXEL_QUAD_OPT): identity, single QuadBroadcast, single
// QuadSwap, or distinct-lane subset broadcasts instead of unconditionally broadcasting all 4 lanes.
uint32_t EmitPixelQuadPermute(EmitterState& state, uint32_t type, uint32_t value,
                              uint32_t control) {
	if (control == 0xe4u) {
		return value;
	}
	state.builder.RequireCapability(spv::CapabilityGroupNonUniform);
	state.builder.RequireCapability(spv::CapabilityGroupNonUniformQuad);
	const auto scope = ConstantU32(state, spv::ScopeSubgroup);
	uint32_t   param = 0;
	if (PixelQuadControlIsUniformBroadcast(control, param)) {
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpGroupNonUniformQuadBroadcast, type, result, scope, value,
		                          ConstantU32(state, param));
		return result;
	}
	if (PixelQuadControlIsSwap(control, param)) {
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpGroupNonUniformQuadSwap, type, result, scope, value,
		                          ConstantU32(state, param));
		return result;
	}
	const auto     source        = EmitPixelQuadSourceLane(state, control);
	const uint32_t distinct_mask = (1u << (control & 3u)) | (1u << ((control >> 2u) & 3u)) |
	                               (1u << ((control >> 4u) & 3u)) | (1u << ((control >> 6u) & 3u));
	uint32_t selected = 0;
	for (uint32_t lane = 0; lane < 4u; ++lane) {
		if ((distinct_mask & (1u << lane)) == 0u) {
			continue;
		}
		const auto fetched = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpGroupNonUniformQuadBroadcast, type, fetched, scope, value,
		                          ConstantU32(state, lane));
		if (selected == 0) {
			selected = fetched;
			continue;
		}
		const auto matches = state.builder.AllocateId();
		const auto result  = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpIEqual, TypeBool(state), matches, source,
		                          ConstantU32(state, lane));
		state.builder.AddFunction(spv::OpSelect, type, result, matches, fetched, selected);
		selected = result;
	}
	return selected;
}

// Whether EXEC enables the fragment-quad source lane selected by a quad-permute DPP control.
uint32_t EmitPixelQuadSourceActive(EmitterState& state, uint32_t exec, uint32_t control) {
	if (ShaderPixelQuadOpt()) {
		return EmitPixelQuadPermute(state, TypeBool(state), exec, control);
	}
	const auto source   = EmitPixelQuadSourceLane(state, control);
	uint32_t   selected = ConstantBool(state, false);
	for (uint32_t lane = 0; lane < 4; ++lane) {
		const auto active  = state.builder.AllocateId();
		const auto matches = state.builder.AllocateId();
		const auto result  = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpGroupNonUniformQuadBroadcast, TypeBool(state), active,
		                          ConstantU32(state, spv::ScopeSubgroup), exec,
		                          ConstantU32(state, lane));
		state.builder.AddFunction(spv::OpIEqual, TypeBool(state), matches, source,
		                          ConstantU32(state, lane));
		state.builder.AddFunction(spv::OpSelect, TypeBool(state), result, matches, active,
		                          selected);
		selected = result;
	}
	return selected;
}

uint32_t EmitDppWriteCondition(ValueEmitContext& ctx, const IR::DppMoveFlags& flags,
                               IR::Value exec_value) {
	auto&      state = ctx.state;
	const auto exec  = ctx.Def(exec_value);
	uint32_t writable = exec;
	uint32_t lane     = 0;
	// Each mask bit enables writes to one bank (4 lanes) or row (16 lanes); a full mask enables all.
	const auto enable = [&](uint32_t mask, uint32_t group_shift) {
		if (mask == 0xfu) return;
		lane = lane != 0 ? lane : EmitSubgroupLocalInvocationId(state);
		const auto group = EmitNative<spv::OpBitFieldUExtract, IR::Type::U32>(
		    state, lane, ConstantU32(state, group_shift), ConstantU32(state, 2));
		const auto bit = EmitNative<spv::OpBitFieldUExtract, IR::Type::U32>(
		    state, ConstantU32(state, mask), group, ConstantU32(state, 1));
		writable = Binary(state, spv::OpLogicalAnd, TypeBool(state), writable,
		                  Binary(state, spv::OpINotEqual, TypeBool(state), bit, ConstantU32(state, 0)));
	};
	enable(flags.bank_mask, 2u);
	enable(flags.row_mask, 4u);
	// Only row shifts (0x101-0x10f, 0x111-0x11f) can vacate a lane; other controls always read one.
	const bool row_shift = flags.control > 0x100u && flags.control < 0x120u &&
	                       flags.control != 0x110u;
	if (flags.bound_control || (flags.fetch_inactive && !row_shift)) {
		return writable;
	}
	// Match EmitDppMoveU32's gl_FragCoord quad mapping when pixel_quad_correct is active;
	// checking SubgroupLocalInvocationId would disable writes on live pixels whose subgroup
	// neighbor is an inactive/helper lane instead of the true 2x2 pixel quad neighbor.
	if (UsePixelQuadDpp(state, flags)) {
		return Binary(state, spv::OpLogicalAnd, TypeBool(state), writable,
		              EmitPixelQuadSourceActive(state, exec, flags.control));
	}
	// Without BOUND_CTRL, a vacated source or, without FI, an EXEC-disabled one disables the write.
	const auto target = EmitDppTargetLane(state, flags);
	if (row_shift) {
		writable = Binary(state, spv::OpLogicalAnd, TypeBool(state), writable, target.valid);
	}
	if (!flags.fetch_inactive) {
		// Vacated lanes target outside their row; wrapping keeps the ballot index in range.
		auto source = target.lane;
		if (row_shift) {
			lane   = lane != 0 ? lane : EmitSubgroupLocalInvocationId(state);
			source = EmitNative<spv::OpBitFieldInsert, IR::Type::U32>(
			    state, lane, source, ConstantU32(state, 0), ConstantU32(state, 4));
		}
		writable = Binary(state, spv::OpLogicalAnd, TypeBool(state), writable,
		                  EmitSourceLaneActive(ctx, exec, source));
	}
	return writable;
}

uint32_t LoadVertexParameter(EmitterState& state, const InputBinding& input, uint32_t vertex,
                             uint32_t chan) {
	const auto pointer = state.builder.AllocateId();
	const auto value   = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain,
	                          TypePointer(state, spv::StorageClassInput, TypeF32(state)), pointer,
	                          input.variable_id, ConstantU32(state, vertex),
	                          ConstantU32(state, chan & 3u));
	state.builder.AddFunction(spv::OpLoad, TypeF32(state), value, pointer);
	return value;
}

// Interpolates a pixel input channel to f32. A half (0 low, 1 high) selects one f16 of a packed
// FP16_INTERP_MODE dword before blending; smooth inputs read by halves are always per-vertex.
uint32_t EmitPixelAttribute(EmitterState& state, const InputBinding& input, uint32_t attr,
                            uint32_t chan, std::optional<uint32_t> half) {
	const auto select = [&](uint32_t value) {
		if (!half) {
			return value;
		}
		const auto bits     = state.builder.AllocateId();
		const auto unpacked = state.builder.AllocateId();
		const auto word     = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpBitcast, TypeU32(state), bits, value);
		state.builder.AddFunction(spv::OpExtInst, TypeF32Vector(state, 2), unpacked,
		                          GlslStd450(state), GLSLstd450UnpackHalf2x16, bits);
		state.builder.AddFunction(spv::OpCompositeExtract, TypeF32(state), word, unpacked, *half);
		return word;
	};
	if (!input.per_vertex) {
		const auto vector    = state.builder.AllocateId();
		const auto component = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, TypeF32Vector(state, 4), vector, input.variable_id);
		state.builder.AddFunction(spv::OpCompositeExtract, TypeF32(state), component, vector,
		                          chan & 3u);
		return select(component);
	}
	if (PixelParameterIsFlat(state, attr)) {
		const auto vertex =
		    state.input_info.pixel->parameter_mode == ShaderPixelParameterMode::LastVertex ? 2u : 0u;
		return select(LoadVertexParameter(state, input, vertex, chan));
	}
	const auto barycentric_kind = state.input_info.pixel->ps_no_perspective
	                                  ? IR::StageInputKind::BaryCoordNoPerspective
	                                  : IR::StageInputKind::BaryCoordSmooth;
	const auto barycentric      = InputVariableForKind(state, barycentric_kind);
	// V_INTERP_P1/P2 compute P0 + I * (P1 - P0) + J * (P2 - P0); I and J are weights 1 and 2.
	const auto base = select(LoadVertexParameter(state, input, 0, chan));
	auto       sum  = base;
	for (uint32_t vertex = 1; vertex < 3u; vertex++) {
		const auto pointer = state.builder.AllocateId();
		const auto weight  = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAccessChain,
		                          TypePointer(state, spv::StorageClassInput, TypeF32(state)),
		                          pointer, barycentric, ConstantU32(state, vertex));
		state.builder.AddFunction(spv::OpLoad, TypeF32(state), weight, pointer);
		const auto delta = Binary(state, spv::OpFSub, TypeF32(state),
		                          select(LoadVertexParameter(state, input, vertex, chan)), base);
		sum = EmitGlsl<GLSLstd450Fma, IR::Type::F32>(state, delta, weight, sum);
	}
	return sum;
}

uint32_t EmitAttribute(EmitterState& state, uint32_t attr, uint32_t chan) {
	const auto* input = InputBindingForParameter(state, attr);
	if (input == nullptr || input->variable_id == 0) {
		return ConstantU32(state, 0);
	}
	if (state.program.stage == ShaderType::Vertex || state.program.stage == ShaderType::Local) {
		return EmitVertexParameterComponentU32(state, *input, chan & 3u);
	}
	const auto value = EmitPixelAttribute(state, *input, attr, chan, std::nullopt);
	const auto bits  = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpBitcast, TypeU32(state), bits, value);
	return bits;
}

uint32_t EmitInterpolationParameter(ValueEmitContext& ctx, uint32_t attr, uint32_t chan,
                                    uint32_t mode) {
	auto&       state = ctx.state;
	const auto* input = InputBindingForParameter(state, attr);
	if (!input->per_vertex) {
		return EmitAttribute(ctx.state, attr, chan);
	}
	uint32_t selected_vertex = (mode + 1u) % 3u;
	if (mode == 2u && PixelParameterIsFlat(state, attr)) {
		selected_vertex =
		    state.input_info.pixel->parameter_mode == ShaderPixelParameterMode::LastVertex ? 2u : 0u;
	}
	uint32_t value = LoadVertexParameter(state, *input, selected_vertex, chan);
	if (!PixelParameterIsCustom(state, attr) && mode < 2u) {
		const auto delta = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpFSub, TypeF32(state), delta, value,
		                          LoadVertexParameter(state, *input, 0, chan));
		value = delta;
	}
	const auto bits = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpBitcast, TypeU32(state), bits, value);
	return bits;
}

uint32_t MrtOutputMode(const EmitterState& state, const IR::ExportInfo& exp) {
	if (state.program.stage != ShaderType::Pixel || exp.kind != IR::ExportTargetKind::Mrt ||
	    exp.index >= std::size(state.input_info.pixel->target_output_mode)) {
		return 0;
	}
	return state.input_info.pixel->target_output_mode[exp.index];
}

uint32_t ExportRawComponent(ValueEmitContext& ctx, uint32_t vector, uint32_t component) {
	const auto value = ctx.state.builder.AllocateId();
	ctx.state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(ctx.state), value, vector,
	                              component);
	return value;
}

uint32_t ExportVector(ValueEmitContext& ctx, uint32_t data, const IR::ExportInfo& exp,
                      uint32_t vector_type) {
	auto&      state          = ctx.state;
	const bool integer_output = vector_type != TypeF32Vector(state, 4);
	if (exp.compr && !integer_output) {
		auto unpack = GLSLstd450UnpackHalf2x16;
		switch (MrtOutputMode(state, exp)) {
			case 5: unpack = GLSLstd450UnpackUnorm2x16; break;
			case 6: unpack = GLSLstd450UnpackSnorm2x16; break;
			default: break;
		}
		uint32_t f32[4] = {ConstantF32(state, 0), ConstantF32(state, 0), ConstantF32(state, 0),
		                   ConstantF32(state, 0x3f800000u)};
		for (uint32_t pair = 0; pair < 2u; pair++) {
			if ((exp.en & (3u << (pair * 2u))) == 0u) {
				continue;
			}
			const auto packed   = state.builder.AllocateId();
			const auto unpacked = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), packed, data, pair);
			state.builder.AddFunction(spv::OpExtInst, TypeF32Vector(state, 2), unpacked,
			                          GlslStd450(state), unpack, packed);
			for (uint32_t lane = 0; lane < 2u; lane++) {
				const auto component = pair * 2u + lane;
				if (((exp.en >> component) & 1u) != 0u) {
					f32[component] = state.builder.AllocateId();
					state.builder.AddFunction(spv::OpCompositeExtract, TypeF32(state),
					                          f32[component], unpacked, lane);
				}
			}
		}
		const auto vector = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(state, 4), vector,
		                          f32[0], f32[1], f32[2], f32[3]);
		return vector;
	}
	if (exp.compr || exp.en != 0xfu) {
		uint32_t raw[4] = {
		    ConstantU32(state, 0),
		    ConstantU32(state, 0),
		    ConstantU32(state, 0),
		    ConstantU32(state, integer_output ? 1u : 0x3f800000u),
		};
		if (exp.compr) {
			const auto extract = vector_type == TypeU32Vector(state, 4) ? spv::OpBitFieldUExtract
			                                                            : spv::OpBitFieldSExtract;
			for (uint32_t pair = 0; pair < 2u; pair++) {
				if ((exp.en & (3u << (pair * 2u))) == 0u) {
					continue;
				}
				const auto packed = ExportRawComponent(ctx, data, pair);
				for (uint32_t lane = 0; lane < 2u; lane++) {
					const auto component = pair * 2u + lane;
					if (((exp.en >> component) & 1u) == 0u) {
						continue;
					}
					raw[component] = state.builder.AllocateId();
					state.builder.AddFunction(extract, TypeU32(state), raw[component], packed,
					                          ConstantU32(state, lane * 16u),
					                          ConstantU32(state, 16));
				}
			}
		} else {
			for (uint32_t component = 0; component < 4u; component++) {
				if (((exp.en >> component) & 1u) != 0u) {
					raw[component] = ExportRawComponent(ctx, data, component);
				}
			}
		}
		data = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeConstruct, TypeU32Vector(state, 4), data,
		                          raw[0], raw[1], raw[2], raw[3]);
	}
	if (vector_type == TypeU32Vector(state, 4)) {
		return data;
	}
	return Unary(state, spv::OpBitcast, vector_type, data);
}

uint32_t DistancePointer(EmitterState& state, IR::StageOutputKind kind, uint32_t index) {
	if (state.program.stage == ShaderType::Mesh) {
		return MeshOutputPointer(state, kind, index);
	}
	const auto variable = kind == IR::StageOutputKind::ClipDistance ? state.clip_distance_variable
	                                                                : state.cull_distance_variable;
	const auto pointer  = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain,
	                          TypePointer(state, spv::StorageClassOutput, TypeF32(state)), pointer,
	                          variable, ConstantU32(state, index));
	return pointer;
}

// The clipper keeps the half space where dot(plane, position) >= 0 for each UCP_ENA plane.
void EmitUserClipDistances(EmitterState& state, uint32_t position) {
	uint32_t index = 0;
	for (auto mask = state.user_clip_planes; mask != 0; mask &= mask - 1u) {
		const auto dword = IR::PushData::UserClipPlaneDword + 4u * std::countr_zero(mask);
		uint32_t   components[4] {};
		for (uint32_t i = 0; i < 4; i++) {
			components[i] = Unary(state, spv::OpBitcast, TypeF32(state),
			                      EmitPushDataLoad(state, ConstantU32(state, dword + i)));
		}
		const auto plane = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(state, 4), plane,
		                          components[0], components[1], components[2], components[3]);
		state.builder.AddFunction(
		    spv::OpStore, DistancePointer(state, IR::StageOutputKind::ClipDistance, index++),
		    Binary(state, spv::OpDot, TypeF32(state), plane, position));
	}
}

void EmitAuxPositionExport(ValueEmitContext& ctx, uint32_t data, const IR::ExportInfo& exp) {
	auto& state = ctx.state;
	for (uint32_t component = 0; component < 4; component++) {
		if ((exp.en & (1u << component)) == 0) {
			continue;
		}
		const auto output = IR::DecodePositionExportComponent(
		    state.input_info.vertex->pa_cl_vs_out_cntl, exp.index, component);
		if (output.layer || output.viewport) {
			const auto raw = ExportRawComponent(ctx, data, component);
			if (output.layer) {
				const auto layer = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpBitwiseAnd, TypeU32(state), layer, raw,
				                          ConstantU32(state, 0x7ffu));
				const auto pointer = state.program.stage == ShaderType::Mesh
				                         ? MeshOutputPointer(state, IR::StageOutputKind::Layer)
				                         : state.layer_variable;
				state.builder.AddFunction(spv::OpStore, pointer, layer);
			}
			if (output.viewport) {
				// GFX10 MISC.z packs the viewport index in bits 16..19 alongside the layer.
				const auto viewport = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpBitFieldUExtract, TypeU32(state), viewport, raw,
				                          ConstantU32(state, 16), ConstantU32(state, 4));
				state.builder.AddFunction(spv::OpStore, state.viewport_index_variable, viewport);
			}
			continue;
		}
		if (!output.point_size && output.clip_distance == UINT32_MAX &&
		    output.cull_distance == UINT32_MAX) {
			continue;
		}

		const auto raw = ExportRawComponent(ctx, data, component);
		const auto f32 = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpBitcast, TypeF32(state), f32, raw);
		if (output.point_size) {
			state.builder.AddFunction(spv::OpStore, state.point_size_variable, f32);
			continue;
		}
		auto StoreDistance = [&](IR::StageOutputKind kind, uint32_t index) {
			if (index != UINT32_MAX) {
				state.builder.AddFunction(spv::OpStore, DistancePointer(state, kind, index), f32);
			}
		};
		StoreDistance(IR::StageOutputKind::ClipDistance, output.clip_distance);
		StoreDistance(IR::StageOutputKind::CullDistance, output.cull_distance);
	}
}

uint32_t ConvertClipCoordinate(EmitterState& state, uint32_t coordinate, float scale,
                               float offset, float half_extent) {
	const auto window  = state.builder.AllocateId();
	const auto biased  = state.builder.AllocateId();
	const auto divided = state.builder.AllocateId();
	const auto ndc     = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpFMul, TypeF32(state), window, coordinate,
	                          ConstantF32Value(state, scale));
	state.builder.AddFunction(spv::OpFAdd, TypeF32(state), biased, window,
	                          ConstantF32Value(state, offset));
	state.builder.AddFunction(spv::OpFDiv, TypeF32(state), divided, biased,
	                          ConstantF32Value(state, half_extent));
	state.builder.AddFunction(spv::OpFSub, TypeF32(state), ndc, divided,
	                          ConstantF32Value(state, 1.0f));
	return ndc;
}

uint32_t ConvertPositionToClipSpace(EmitterState& state, uint32_t position) {
	const auto& transform = state.input_info.vertex->clip_space;
	uint32_t    components[4] {};
	for (uint32_t i = 0; i < 4; i++) {
		components[i] = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeExtract, TypeF32(state), components[i], position,
		                          i);
	}
	components[0] = ConvertClipCoordinate(state, components[0], transform.scale[0],
	                                      transform.offset[0], transform.half_extent[0]);
	components[1] = ConvertClipCoordinate(state, components[1], transform.scale[1],
	                                      transform.offset[1], transform.half_extent[1]);
	const auto converted = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(state, 4), converted,
	                          components[0], components[1], components[2], components[3]);
	return converted;
}

} // namespace

void PreparePixelQuadDpp(EmitterState& state) {
	if (!PixelQuadDppEnabled(state) || (!ShaderPixelQuadHoist() && !ShaderPixelQuadOpt())) {
		return;
	}
	for (const auto* block: state.program.blocks) {
		for (const auto& inst: *block) {
			const auto opcode = inst.GetOpcode();
			if (opcode != IR::ValueOpcode::DppMoveU32 && opcode != IR::ValueOpcode::DppUpdateU32) {
				continue;
			}
			const auto flags = inst.Flags<IR::DppMoveFlags>();
			const bool needs_source_lane = opcode == IR::ValueOpcode::DppMoveU32 ||
			                               (!flags.bound_control && !flags.fetch_inactive);
			if (needs_source_lane && UsePixelQuadDpp(state, flags) &&
			    PixelQuadControlNeedsSourceLane(flags.control)) {
				state.pixel_quad_source_shift = EmitPixelQuadSourceShift(state);
				return;
			}
		}
	}
}

uint32_t EmitWqmU64(EmitterState& state, uint32_t value) {
	const auto shifted_one = state.builder.AllocateId();
	const auto merged_one  = state.builder.AllocateId();
	const auto shifted_two = state.builder.AllocateId();
	const auto merged_two  = state.builder.AllocateId();
	const auto quad_bits   = state.builder.AllocateId();
	const auto result      = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpShiftRightLogical, TypeU64(state), shifted_one, value,
	                          ConstantU32(state, 1));
	state.builder.AddFunction(spv::OpBitwiseOr, TypeU64(state), merged_one, value, shifted_one);
	state.builder.AddFunction(spv::OpShiftRightLogical, TypeU64(state), shifted_two, merged_one,
	                          ConstantU32(state, 2));
	state.builder.AddFunction(spv::OpBitwiseOr, TypeU64(state), merged_two, merged_one,
	                          shifted_two);
	state.builder.AddFunction(spv::OpBitwiseAnd, TypeU64(state), quad_bits, merged_two,
	                          ConstantU64(state, 0x1111111111111111ull));
	state.builder.AddFunction(spv::OpIMul, TypeU64(state), result, quad_bits,
	                          ConstantU64(state, 15));
	return result;
}

void EmitSetAttribute(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&       state = ctx.state;
	const auto& exp   = ctx.Export(inst);
	const auto  exec  = ctx.Arg(inst, 1);
	if (state.program.stage == ShaderType::Pixel && exp.vm && state.program.info.pixel_valid_mask &&
	    state.pixel_valid_mask_variable != 0) {
		const auto value = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpSelect, TypeU32(state), value, exec, ConstantU32(state, 1),
		                          ConstantU32(state, 0));
		state.builder.AddFunction(spv::OpStore, state.pixel_valid_mask_variable, value);
	}
	if (exp.kind == IR::ExportTargetKind::Null || exp.en == 0u) {
		return;
	}
	// Skip dormant color exports after their valid mask; MRT1 is reserved for logical alpha.
	if (state.program.stage == ShaderType::Pixel && exp.kind == IR::ExportTargetKind::Mrt &&
	    exp.index != 0 && state.input_info.pixel->alpha_blend_source != ShaderAlphaBlendSource::None) {
		return;
	}
	EmitIfCondition(state, exec, [&]() {
		const auto data = ctx.Arg(inst, 0);
		if (exp.kind == IR::ExportTargetKind::Primitive) {
			if (state.program.stage == ShaderType::Mesh) {
				for (uint32_t component = 0; component < state.mesh_primitive_data.size(); ++component) {
					if (state.mesh_primitive_data[component] && (exp.en & (1u << component))) {
						state.builder.AddFunction(spv::OpStore, MeshPrimitivePointer(state, component),
						                          ExportRawComponent(ctx, data, component));
					}
				}
			}
			return;
		}
		if (exp.kind == IR::ExportTargetKind::Position && exp.index != 0) {
			EmitAuxPositionExport(ctx, data, exp);
			return;
		}
		if (exp.kind == IR::ExportTargetKind::MrtZ) {
			if ((exp.en & 1u) != 0u && state.depth_variable != 0) {
				const auto raw = ExportRawComponent(ctx, data, 0);
				const auto f32 = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpBitcast, TypeF32(state), f32, raw);
				state.builder.AddFunction(spv::OpStore, state.depth_variable, f32);
			}
			if ((exp.en & 4u) != 0u && state.sample_mask_variable != 0) {
				const auto raw     = ExportRawComponent(ctx, data, 2);
				const auto value   = state.builder.AllocateId();
				const auto pointer = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpBitcast, TypeI32(state), value, raw);
				state.builder.AddFunction(
				    spv::OpAccessChain, TypePointer(state, spv::StorageClassOutput, TypeI32(state)),
				    pointer, state.sample_mask_variable, ConstantU32(state, 0));
				state.builder.AddFunction(spv::OpStore, pointer, value);
			}
			return;
		}
		const auto variable =
		    state.program.stage == ShaderType::Mesh ? 0u : OutputVariableForExport(state, exp);
		if (state.program.stage != ShaderType::Mesh && variable == 0) {
			return;
		}
		const auto vector_type = MrtOutputMode(state, exp) != 0u ? MrtOutputType(state, exp.index)
		                                                         : TypeF32Vector(state, 4);
		auto       value       = ExportVector(ctx, data, exp, vector_type);
		if (state.program.stage == ShaderType::Pixel && exp.kind == IR::ExportTargetKind::Mrt &&
		    exp.index == 0 && vector_type == TypeF32Vector(state, 4) &&
		    state.input_info.pixel->alpha_blend_source != ShaderAlphaBlendSource::None) {
			// Broadcast logical alpha before swizzling the primary output.
			const auto blend_output =
			    OutputVariableForExport(state, {.kind = IR::ExportTargetKind::Mrt, .index = 1});
			if (blend_output != 0) {
				auto alpha = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpVectorShuffle, vector_type, alpha, value, value,
				                          3u, 3u, 3u, 3u);
				uint32_t alpha_factor = 0;
				switch (state.input_info.pixel->alpha_blend_source) {
					case ShaderAlphaBlendSource::SourceAlphaOne:
						alpha_factor = ConstantF32Value(state, 1.0f);
						break;
					case ShaderAlphaBlendSource::SourceAlphaZero:
						alpha_factor = ConstantF32Value(state, 0.0f);
						break;
					default: break;
				}
				if (alpha_factor != 0) {
					const auto mapping = state.input_info.pixel->target_export_mapping[0];
					for (uint32_t component = 0; component < 4; component++) {
						if (mapping.Map(component) != 3u) continue;
						const auto factors = state.builder.AllocateId();
						state.builder.AddFunction(spv::OpCompositeInsert, vector_type, factors,
						                          alpha_factor, alpha, component);
						alpha = factors;
						break;
					}
				}
				state.builder.AddFunction(spv::OpStore, blend_output, alpha);
			}
		}
		if (state.program.stage == ShaderType::Pixel && exp.kind == IR::ExportTargetKind::Mrt &&
		    exp.index < state.input_info.pixel->target_export_mapping.size()) {
			const auto mapping = state.input_info.pixel->target_export_mapping[exp.index];
			if (!mapping.IsIdentity()) {
				const auto mapped = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpVectorShuffle, vector_type, mapped, value, value,
				                          mapping.Map(0), mapping.Map(1), mapping.Map(2),
				                          mapping.Map(3));
				value = mapped;
			}
			if ((state.input_info.pixel->target_packed_unorm_mask & (1u << exp.index)) != 0u) {
				if (exp.compr || MrtOutputMode(state, exp) != 9u ||
				    (mapping.ApplyMask(exp.en) & 7u) != 7u) {
					EXIT("unsupported packed UNorm EXP: export=%u mode=%u en=0x%x compr=%u\n",
					     exp.index, MrtOutputMode(state, exp), exp.en, static_cast<uint32_t>(exp.compr));
				}
				const auto info = Format::GetFormatInfo(Prospero::BufferFormat::k11_11_10UNorm);
				const auto rounding = (state.input_info.pixel->target_round_mode & (1u << exp.index)) != 0
				                          ? UnormRounding::Truncate : UnormRounding::HalfUp;
				const auto raw = Unary(state, spv::OpBitcast, TypeU32Vector(state, 4), value);
				auto packed = ConstantU32(state, 0);
				for (uint32_t component = 0; component < info.component_count; component++) {
					const auto encoded = EncodePackedColorComponent(
					    state, info, component, ExportRawComponent(ctx, raw, component), 32u, rounding);
					packed = component == 0u ? encoded
					    : Binary(state, spv::OpBitwiseOr, TypeU32(state), packed, encoded);
				}
				value = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpCompositeConstruct, TypeU32Vector(state, 4), value,
				                          packed, ConstantU32(state, 0), ConstantU32(state, 0),
				                          ConstantU32(state, 0));
			}
		}
		if (exp.kind == IR::ExportTargetKind::Position &&
		    state.input_info.vertex->clip_space.enabled) {
			value = ConvertPositionToClipSpace(state, value);
		}
		if (exp.kind == IR::ExportTargetKind::Position && state.user_clip_planes != 0) {
			EmitUserClipDistances(state, value);
		}
		if (state.program.stage == ShaderType::Mesh) {
			const auto kind = exp.kind == IR::ExportTargetKind::Position
			                      ? IR::StageOutputKind::Position
			                      : IR::StageOutputKind::Parameter;
			state.builder.AddFunction(spv::OpStore, MeshOutputPointer(state, kind, exp.index),
			                          value);
		} else if (exp.kind == IR::ExportTargetKind::Position) {
			if (state.invalid_position_clip_distance != UINT32_MAX) {
				const auto zero = state.builder.Constant(spv::OpConstantNull, TypeF32Vector(state, 4));
				const auto equal = state.builder.AllocateId();
				const auto invalid = state.builder.AllocateId();
				const auto distance = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpFOrdEqual, TypeBoolVector(state, 4), equal,
				                          value, zero);
				state.builder.AddFunction(spv::OpAll, TypeBool(state), invalid, equal);
				// Zero at valid vertices makes a primitive containing an invalid position
				// collapse to its remaining edge, before the undefined 0/0 perspective divide.
				state.builder.AddFunction(spv::OpSelect, TypeF32(state), distance, invalid,
				                          ConstantF32Value(state, -1.0f),
				                          ConstantF32Value(state, 0.0f));
				state.builder.AddFunction(spv::OpStore,
				                          DistancePointer(state, IR::StageOutputKind::ClipDistance,
				                                          state.invalid_position_clip_distance),
				                          distance);
				static std::atomic_bool logged = false;
				if (!logged.exchange(true, std::memory_order_relaxed)) {
					Log::WriteToConsoleAndLog(
					    "Shader: emitted zero-position clip guard\n");
				}
			}
			const auto pointer = state.builder.AllocateId();
			state.builder.AddFunction(
			    spv::OpAccessChain,
			    TypePointer(state, spv::StorageClassOutput, TypeF32Vector(state, 4)), pointer,
			    variable, ConstantU32(state, 0));
			state.builder.AddFunction(spv::OpStore, pointer, value);
		} else {
			state.builder.AddFunction(spv::OpStore, variable, value);
		}
	});
}

uint32_t EmitIdentity(ValueEmitContext&, uint32_t value) {
	return value;
}

void EmitVoid(ValueEmitContext&) {}

void EmitStoreCompletion(EmitterState& state) {
	state.builder.AddFunction(
	    spv::OpControlBarrier, ConstantU32(state, spv::ScopeSubgroup),
	    ConstantU32(state, spv::ScopeDevice),
	    ConstantU32(state, spv::MemorySemanticsReleaseMask | spv::MemorySemanticsUniformMemoryMask |
	                          spv::MemorySemanticsImageMemoryMask));
}

void EmitDataCacheInvalidate(EmitterState& state) {
	// RDNA2 GL0/GL1 invalidation makes vector memory visible without a workgroup rendezvous.
	state.builder.AddFunction(
	    spv::OpMemoryBarrier, ConstantU32(state, spv::ScopeDevice),
	    ConstantU32(state, spv::MemorySemanticsAcquireMask | spv::MemorySemanticsUniformMemoryMask |
	                          spv::MemorySemanticsImageMemoryMask));
}

void EmitBarrier(EmitterState& state) {
	const auto tessellation = state.program.stage == ShaderType::TessellationControl;
	if (!tessellation && ShaderWorkgroupInput(state.program.stage, state.input_info) == nullptr) {
		// Independent graphics invocations have no native workgroup left to synchronize.
		return;
	}
	const auto memory_scope = tessellation ? spv::ScopeInvocation : spv::ScopeWorkgroup;
	auto memory = state.lds_storage_class == spv::StorageClassStorageBuffer
	                  ? spv::MemorySemanticsUniformMemoryMask
	                  : spv::MemorySemanticsWorkgroupMemoryMask;
	// Shaders read other waves' buffer and image stores with plain loads right after S_BARRIER.
	const auto written = [](const auto& resource) { return resource.written; };
	if (state.program.info.workgroup_buffer_sync ||
	    std::ranges::any_of(state.program.info.buffers, written) ||
	    std::ranges::any_of(state.program.info.images, written)) {
		memory = memory | spv::MemorySemanticsUniformMemoryMask |
		         spv::MemorySemanticsImageMemoryMask;
	}
	const auto semantics = tessellation ? spv::MemorySemanticsMaskNone
	                                    : spv::MemorySemanticsAcquireReleaseMask | memory;
	state.builder.AddFunction(spv::OpControlBarrier, ConstantU32(state, spv::ScopeWorkgroup),
	                          ConstantU32(state, memory_scope), ConstantU32(state, semantics));
}

uint32_t EmitLaneId(EmitterState& state) {
	return state.program.stage == ShaderType::TessellationControl
	           ? EmitBuiltinU32(state, IR::StageInputKind::InvocationId, 0)
	           : EmitSubgroupLocalInvocationId(state);
}

uint32_t EmitMeshDrawParameter(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state  = ctx.state;
	const auto index  = inst.Arg(0).U32();
	const auto count  = state.mesh_payload != 0 ? IR::PushData::MeshTaskPayloadDwordCount
	                                            : IR::PushData::MeshDrawDwordCount;
	if (state.program.stage != ShaderType::Mesh || index >= count) {
		ctx.Fail(inst, "invalid mesh draw parameter");
	}
	if (state.mesh_payload == 0) {
		return EmitPushDataLoad(state, ConstantU32(state, index));
	}
	const auto pointer = state.builder.AllocateId();
	const auto value   = state.builder.AllocateId();
	state.builder.AddFunction(
	    spv::OpAccessChain, TypeU32ElementPointer(state, spv::StorageClassTaskPayloadWorkgroupEXT),
	    pointer, state.mesh_payload, ConstantU32(state, index));
	state.builder.AddFunction(spv::OpLoad, TypeU32(state), value, pointer);
	return value;
}

uint32_t EmitGetUserData(EmitterState& state, IR::ScalarReg reg) {
	if (state.program.info.native_draw) {
		const auto& native = state.input_info.vertex->native_draw;
		// Match the CP's write order when multiple fields name the same SGPR.
		for (int field = 2; field >= 0; --field) {
			if (native.registers[field] != IR::RegIndex(reg)) continue;
			if (!native.indexed && field == 2) return ConstantU32(state, 0);
			const uint32_t fields_indexed[] {3, 4, 2};
			const uint32_t fields_auto[] {2, 3, 0};
			const auto start = state.program.bindings.native_draw_dword;
			const auto low = EmitShaderDataDwordLoad(state, start);
			const auto high = EmitShaderDataDwordLoad(state, start + 1);
			const auto stride = EmitShaderDataDwordLoad(state, start + 2);
			const auto pair = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeConstruct, TypeU32Vector(state, 2), pair, low, high);
			const auto base = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpBitcast, TypeU64(state), base, pair);
			const auto draw = EmitBuiltinU32(state, IR::StageInputKind::DrawIndex, 0);
			const auto bytes = EmitAddU32(state, EmitBinaryU32(state, spv::OpIMul, draw, stride),
			    ConstantU32(state, 4u * (native.indexed ? fields_indexed[field] : fields_auto[field])));
			const auto wide = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpUConvert, TypeU64(state), wide, bytes);
			const auto address = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpIAdd, TypeU64(state), address, base, wide);
			const auto pointer = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), pointer, address);
			const auto value = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpLoad, TypeU32(state), value, pointer, spv::MemoryAccessAlignedMask, 4u);
			return value;
		}
	}
	uint32_t dword = 0;
	if (!UserDataDwordIndex(state, reg, dword)) {
		return ConstantU32(state, 0);
	} else {
		return EmitShaderDataDwordLoad(state, dword);
	}
}

uint32_t EmitGetBuiltin(ValueEmitContext& ctx, IR::Value kind, IR::Value index) {
	return EmitBuiltinU32(ctx.state, static_cast<IR::StageInputKind>(kind.U32()), index.U32());
}

uint32_t EmitGetDispatchThreadExtent(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto start = ctx.state.program.bindings.dispatch_thread_dword;
	if (start == IR::PushData::NoStart || !inst.Arg(0).IsImmediate() || inst.Arg(0).U32() >= 3u) {
		ctx.Fail(inst, "invalid dispatch thread extent");
	}
	return EmitShaderDataDwordLoad(ctx.state, start + inst.Arg(0).U32());
}

uint32_t EmitUndefU1(EmitterState& state, const IR::Inst& inst) {
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpUndef, TypeId(state, inst.GetType()), result);
	return result;
}

uint32_t EmitDppMoveU32(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state    = ctx.state;
	const auto flags    = inst.Flags<IR::DppMoveFlags>();
	if (UsePixelQuadDpp(state, flags)) {
		if (ShaderPixelQuadOpt()) {
			// Mask inactive lanes to 0 before permuting so one permute carries both data and EXEC.
			auto src = ctx.Arg(inst, 0);
			if (!flags.fetch_inactive) {
				src = Select(state, TypeU32(state), ctx.Arg(inst, 1), src, ConstantU32(state, 0));
			}
			return EmitPixelQuadPermute(state, TypeU32(state), src, flags.control);
		}
		// Fragment quad IDs describe actual pixel neighbours, unlike subgroup lane IDs.
		// Broadcast all four constant IDs so the operand is uniform even when the DPP
		// permutation chooses a different source for each pixel. Preserve U32 bits exactly.
		const auto source   = EmitPixelQuadSourceLane(state, flags.control);
		uint32_t   selected = ConstantU32(state, 0);
		for (uint32_t lane = 0; lane < 4; ++lane) {
			const auto fetched = state.builder.AllocateId();
			const auto matches = state.builder.AllocateId();
			const auto result = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpGroupNonUniformQuadBroadcast, TypeU32(state),
			    fetched, ConstantU32(state, spv::ScopeSubgroup), ctx.Arg(inst, 0), ConstantU32(state, lane));
			uint32_t value = fetched;
			if (!flags.fetch_inactive) {
				const auto active = state.builder.AllocateId();
				value = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpGroupNonUniformQuadBroadcast, TypeBool(state), active,
				    ConstantU32(state, spv::ScopeSubgroup), ctx.Arg(inst, 1), ConstantU32(state, lane));
				state.builder.AddFunction(spv::OpSelect, TypeU32(state), value, active,
				    fetched, ConstantU32(state, 0));
			}
			state.builder.AddFunction(spv::OpIEqual, TypeBool(state), matches, source, ConstantU32(state, lane));
			state.builder.AddFunction(spv::OpSelect, TypeU32(state), result, matches, value, selected);
			selected = result;
		}
		return selected;
	}
	const auto target   = EmitDppTargetLane(state, flags);
	const auto shuffled = ctx.Shuffle(inst, 0, target.lane);
	if (flags.fetch_inactive) {
		return shuffled;
	}
	const auto ballot        = ctx.Ballot(inst.Arg(1));
	const auto source_active = EmitBallotLaneActiveBool(state, ballot, target.lane);
	const auto can_fetch     = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLogicalAnd, TypeBool(state), can_fetch, target.valid,
	                          source_active);
	return EmitNative<spv::OpSelect, IR::Type::U32>(ctx.state, can_fetch, shuffled,
	                                                ConstantU32(state, 0));
}

uint32_t EmitDppUpdateU32(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto flags = inst.Flags<IR::DppMoveFlags>();
	const auto write = EmitDppWriteCondition(ctx, flags, inst.Arg(2));
	return EmitNative<spv::OpSelect, IR::Type::U32>(ctx.state, write, ctx.Arg(inst, 0),
	                                                ctx.Arg(inst, 1));
}

uint32_t EmitConditionRef(ValueEmitContext& ctx, const IR::Inst& inst) {
	// Scalar branches include lanes disabled by EXEC, which the branch body may restore.
	if (ctx.other_half != nullptr && ctx.half != 0) return ctx.other_half->Result(inst);
	const auto kind = inst.Flags<CFG::BranchCondition>();
	if (kind == CFG::BranchCondition::ScalarInstruction) return ctx.Arg(inst, 0);
	const bool zero = kind == CFG::BranchCondition::ExecZero ||
	                  kind == CFG::BranchCondition::VccZero || kind == CFG::BranchCondition::SccZero;
	// Native single-lane Wave64 compute demotion (33..64 threads): combine the two Wave32 warps'
	// votes in a double-buffered workgroup slot with a single barrier and zero control-flow splits.
	if (ctx.state.workgroup_vote_conditions.contains(&inst)) {
		auto&      state     = ctx.state;
		const auto warp_vote = state.builder.AllocateId();
		state.builder.AddFunction(zero ? spv::OpGroupNonUniformAll : spv::OpGroupNonUniformAny,
		                          TypeBool(state), warp_vote,
		                          ConstantU32(state, spv::ScopeSubgroup), ctx.Arg(inst, 0));
		const auto vote_u32 = Select(state, TypeU32(state), warp_vote, ConstantU32(state, 1),
		                             ConstantU32(state, 0));
		const auto parity   = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, TypeU32(state), parity,
		                          state.workgroup_vote_parity_variable);
		const auto next_parity = Binary(state, spv::OpBitwiseXor, TypeU32(state), parity,
		                                ConstantU32(state, 1));
		state.builder.AddFunction(spv::OpStore, state.workgroup_vote_parity_variable, next_parity);
		const auto base   = Binary(state, spv::OpShiftLeftLogical, TypeU32(state), parity,
		                           ConstantU32(state, 1));
		const auto raw_id = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, TypeU32(state), raw_id, state.subgroup_id_variable);
		const auto warp_id  = Binary(state, spv::OpBitwiseAnd, TypeU32(state), raw_id,
		                             ConstantU32(state, 1));
		const auto slot     = Binary(state, spv::OpBitwiseOr, TypeU32(state), base, warp_id);
		const auto ptr_type = TypeU32ElementPointer(state, spv::StorageClassWorkgroup);
		const auto slot_ptr = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAccessChain, ptr_type, slot_ptr,
		                          state.workgroup_vote_variable, slot);
		const auto wg_scope = ConstantU32(state, spv::ScopeWorkgroup);
		const auto relaxed  = ConstantU32(state, spv::MemorySemanticsMaskNone);
		state.builder.AddFunction(spv::OpAtomicStore, slot_ptr, wg_scope, relaxed, vote_u32);
		state.builder.AddFunction(
		    spv::OpControlBarrier, wg_scope, wg_scope,
		    ConstantU32(state, spv::MemorySemanticsAcquireReleaseMask |
		                           spv::MemorySemanticsWorkgroupMemoryMask));
		const auto idx1 = Binary(state, spv::OpBitwiseOr, TypeU32(state), base,
		                         ConstantU32(state, 1));
		const auto ptr0 = state.builder.AllocateId();
		const auto ptr1 = state.builder.AllocateId();
		const auto v0   = state.builder.AllocateId();
		const auto v1   = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAccessChain, ptr_type, ptr0,
		                          state.workgroup_vote_variable, base);
		state.builder.AddFunction(spv::OpAccessChain, ptr_type, ptr1,
		                          state.workgroup_vote_variable, idx1);
		state.builder.AddFunction(spv::OpAtomicLoad, TypeU32(state), v0, ptr0, wg_scope, relaxed);
		state.builder.AddFunction(spv::OpAtomicLoad, TypeU32(state), v1, ptr1, wg_scope, relaxed);
		const auto combined = Binary(state, zero ? spv::OpBitwiseAnd : spv::OpBitwiseOr,
		                             TypeU32(state), v0, v1);
		return Binary(state, spv::OpINotEqual, TypeBool(state), combined, ConstantU32(state, 0));
	}
	// Experiment SccBranches: SCC is the same in every lane (scalar results, ballots of masks).
	if (ShaderSccBranches() && (kind == CFG::BranchCondition::SccZero || kind == CFG::BranchCondition::SccNonZero)) {
		return ctx.Arg(inst, 0);
	}
	// Zero-kind predicates are already inverted by translation.
	auto predicate = ctx.Arg(inst, 0);
	if (ctx.other_half != nullptr) {
		predicate = Binary(ctx.state, zero ? spv::OpLogicalAnd : spv::OpLogicalOr,
		                   TypeBool(ctx.state), predicate, ctx.HalfArg(inst, 0, 1));
	}
	const auto result = ctx.state.builder.AllocateId();
	ctx.state.builder.AddFunction(zero ? spv::OpGroupNonUniformAll : spv::OpGroupNonUniformAny,
	                              TypeBool(ctx.state), result,
	                              ConstantU32(ctx.state, spv::ScopeSubgroup), predicate);
	return result;
}

uint32_t EmitBallot(ValueEmitContext& ctx, IR::Value predicate) {
	return ctx.Ballot(predicate);
}

uint32_t EmitLiveMask(EmitterState& state) {
	const auto helper =
	    EmitNative<spv::OpLoad, IR::Type::U1>(state, state.helper_invocation_variable);
	return EmitNative<spv::OpGroupNonUniformBallot, IR::Type::U32x4>(
	    state, ConstantU32(state, spv::ScopeSubgroup), EmitLogicalNotBool(state, helper));
}

uint32_t EmitReadFirstLane(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto ballot = ctx.Ballot(inst.Arg(1));
	const auto lane   = ctx.FirstLane(ballot);
	return ctx.Shuffle(inst, 0, lane);
}

uint32_t EmitReadLane(ValueEmitContext& ctx, const IR::Inst& inst) {
	return ctx.Shuffle(inst, 0, ctx.Arg(inst, 1));
}

uint32_t EmitWaveReduceU32(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	spv::Op op  = spv::OpGroupNonUniformUMin;
	switch (inst.Flags<IR::WaveReduceOp>()) {
		case IR::WaveReduceOp::UMin: op = spv::OpGroupNonUniformUMin; break;
		case IR::WaveReduceOp::SMin: op = spv::OpGroupNonUniformSMin; break;
		case IR::WaveReduceOp::UMax: op = spv::OpGroupNonUniformUMax; break;
		case IR::WaveReduceOp::SMax: op = spv::OpGroupNonUniformSMax; break;
		case IR::WaveReduceOp::Or: op = spv::OpGroupNonUniformBitwiseOr; break;
		case IR::WaveReduceOp::And: op = spv::OpGroupNonUniformBitwiseAnd; break;
	}
	const auto result = state.builder.AllocateId();
	// Execution scope is an ID; GroupOperation is a literal enum operand.
	state.builder.AddFunction(op, TypeU32(state), result, ConstantU32(state, spv::ScopeSubgroup),
	                          static_cast<uint32_t>(spv::GroupOperationReduce), ctx.Arg(inst, 0));
	return result;
}

uint32_t EmitSubgroupReduceU32(ValueEmitContext& ctx, const IR::Inst& inst) {
	using Op = IR::ValueOpcode;
	const auto [reduce, combine] =
	    [&]() -> std::pair<spv::Op, uint32_t (*)(EmitterState&, uint32_t, uint32_t)> {
		switch (inst.Flags<Op>()) {
			case Op::IAdd32: return {spv::OpGroupNonUniformIAdd, EmitIAdd32};
			case Op::SMin32: return {spv::OpGroupNonUniformSMin, EmitSMin32};
			case Op::SMax32: return {spv::OpGroupNonUniformSMax, EmitSMax32};
			case Op::UMin32: return {spv::OpGroupNonUniformUMin, EmitUMin32};
			case Op::UMax32: return {spv::OpGroupNonUniformUMax, EmitUMax32};
			case Op::BitwiseAnd32: return {spv::OpGroupNonUniformBitwiseAnd, EmitBitwiseAnd32};
			case Op::BitwiseOr32: return {spv::OpGroupNonUniformBitwiseOr, EmitBitwiseOr32};
			case Op::BitwiseXor32: return {spv::OpGroupNonUniformBitwiseXor, EmitBitwiseXor32};
			default: ctx.Fail(inst, "has an unsupported reduction");
		}
	}();
	auto& state = ctx.state;
	auto  value = ctx.Arg(inst, 0);
	if (ctx.other_half != nullptr) {
		value = combine(state, ctx.HalfArg(inst, 0, 0), ctx.HalfArg(inst, 0, 1));
	}
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(reduce, TypeU32(state), result,
	                          ConstantU32(state, spv::ScopeSubgroup), spv::GroupOperationReduce,
	                          value);
	return result;
}

uint32_t EmitWriteLane(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state = ctx.state;
	const auto hit   = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpIEqual, TypeBool(state), hit,
	                          EmitSubgroupLocalInvocationId(state), ctx.Arg(inst, 2));
	return EmitNative<spv::OpSelect, IR::Type::U32>(ctx.state, hit, ctx.Arg(inst, 1),
	                                                ctx.Arg(inst, 0));
}

uint32_t EmitPermlane16U32(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state    = ctx.state;
	const auto flags    = inst.Flags<IR::PermlaneFlags>();
	const auto subid    = EmitSubgroupLocalInvocationId(state);
	const auto row      = state.builder.AllocateId();
	const auto lane     = state.builder.AllocateId();
	const auto lane8    = state.builder.AllocateId();
	const auto shift    = state.builder.AllocateId();
	const auto upper    = state.builder.AllocateId();
	const auto selected = state.builder.AllocateId();
	const auto shifted  = state.builder.AllocateId();
	const auto index    = state.builder.AllocateId();
	const auto target   = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpBitwiseAnd, TypeU32(state), row, subid,
	                          ConstantU32(state, 0xfffffff0u));
	const auto row_value =
	    flags.x16 ? Binary(state, spv::OpBitwiseXor, TypeU32(state), row, ConstantU32(state, 16))
		          : row;
	state.builder.AddFunction(spv::OpBitwiseAnd, TypeU32(state), lane, subid,
	                          ConstantU32(state, 15));
	state.builder.AddFunction(spv::OpBitwiseAnd, TypeU32(state), lane8, lane,
	                          ConstantU32(state, 7));
	state.builder.AddFunction(spv::OpShiftLeftLogical, TypeU32(state), shift, lane8,
	                          ConstantU32(state, 2));
	state.builder.AddFunction(spv::OpUGreaterThanEqual, TypeBool(state), upper, lane,
	                          ConstantU32(state, 8));
	state.builder.AddFunction(spv::OpSelect, TypeU32(state), selected, upper, ctx.Arg(inst, 2),
	                          ctx.Arg(inst, 1));
	state.builder.AddFunction(spv::OpShiftRightLogical, TypeU32(state), shifted, selected, shift);
	state.builder.AddFunction(spv::OpBitwiseAnd, TypeU32(state), index, shifted,
	                          ConstantU32(state, 15));
	state.builder.AddFunction(spv::OpBitwiseOr, TypeU32(state), target, row_value, index);
	const auto shuffled = ctx.Shuffle(inst, 0, target);
	if (flags.fetch_inactive) {
		return shuffled;
	}
	return Select(state, TypeU32(state), EmitSourceLaneActive(ctx, ctx.Arg(inst, 3), target),
	              shuffled, ctx.Arg(inst, 4));
}

uint32_t EmitGetAttribute(ValueEmitContext& ctx, const IR::Inst& inst) {
	return EmitAttribute(ctx.state, inst.Arg(0).U32(), inst.Arg(1).U32());
}

uint32_t EmitGetAttributeF16(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto attr = inst.Arg(0).U32();
	return EmitPixelAttribute(ctx.state, *InputBindingForParameter(ctx.state, attr), attr,
	                          inst.Arg(1).U32(), inst.Arg(2).U32());
}

uint32_t EmitGetInterpolationParameter(ValueEmitContext& ctx, const IR::Inst& inst) {
	return EmitInterpolationParameter(ctx, inst.Arg(0).U32(), inst.Arg(1).U32(), inst.Arg(2).U32());
}

uint32_t EmitGetShaderBase(ValueEmitContext& ctx) {
	// Guest S_GETPC values stay shader-relative in SPIR-V, matching the runtime ABI. The
	// runtime descriptor evaluator supplies the mapped shader base for host-side planning.
	return ctx.Def(IR::Value(uint64_t {0}));
}

uint32_t EmitReadRealtimeClock(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state  = ctx.state;
	const auto period = state.profile.device_clock_period_ps;
	if (period == 0u) {
		ctx.Fail(inst, "requires shaderDeviceClock");
	}
	state.builder.RequireExtension("SPV_KHR_shader_clock");
	state.builder.RequireCapability(spv::CapabilityShaderClockKHR);
	const auto clock =
	    Unary(state, spv::OpReadClockKHR, TypeU64(state), ConstantU32(state, spv::ScopeDevice));
	// S_MEMREALTIME counts at 100 MHz. Divide the host clock by its rate over 100 MHz, rounded:
	// 1 GHz by 10; under 150 MHz stays. The high word of clock * ceil(2^64 / divisor) is the
	// quotient or one above it, without a 64-bit division.
	const uint32_t divisor = (10000u + period / 2u) / period;
	if (divisor <= 1u) {
		return clock;
	}
	const auto u64     = TypeU64(state);
	const auto pair    = state.builder.Type(spv::OpTypeStruct, u64, u64);
	const auto magic   = ConstantU64(state, ~uint64_t {0} / divisor + 1u);
	const auto product = Binary(state, spv::OpUMulExtended, pair, clock, magic);
	return EmitNative<spv::OpCompositeExtract, IR::Type::U64>(state, product, 1u);
}

void EmitUnreachable(ValueEmitContext& ctx, const IR::Inst& inst) {
	ctx.Fail(inst, "must be lowered before SPIR-V emission");
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter

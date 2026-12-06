#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInstructions.h"
#include "graphics/shader/shader.h"

#include <array>
#include <bit>

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {
namespace {

struct Pair {
	uint32_t low  = 0;
	uint32_t high = 0;
};

Pair ExtractPair(EmitterState& state, uint32_t value) {
	Pair result {state.builder.AllocateId(), state.builder.AllocateId()};
	state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), result.low, value, 0);
	state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), result.high, value, 1);
	return result;
}

uint32_t EmitExt(EmitterState& state, uint32_t type, uint32_t opcode,
                 std::initializer_list<uint32_t> args) {
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpExtInst, type, result, GlslStd450(state), opcode, args);
	return result;
}

uint32_t EmitMinMaxF64(EmitterState& state, uint32_t lhs, uint32_t rhs, bool max_value) {
	if (state.profile.relaxed_float || ShaderFastMinMax()) {
		return EmitExt(state, TypeF64(state), max_value ? GLSLstd450NMax : GLSLstd450NMin,
		               {lhs, rhs});
	}
	const auto bits_type = TypeU32Vector(state, 2);
	const auto lhs_bits = Unary(state, spv::OpBitcast, bits_type, lhs);
	const auto rhs_bits = Unary(state, spv::OpBitcast, bits_type, rhs);
	const auto ordered = Binary(state, max_value ? spv::OpFOrdGreaterThan : spv::OpFOrdLessThan,
	                            TypeBool(state), lhs, rhs);
	auto result = Select(state, TypeF64(state), ordered, lhs, rhs);

	// Equal values have identical bits except signed zero: min chooses -0, max chooses +0.
	const auto equal = Binary(state, spv::OpFOrdEqual, TypeBool(state), lhs, rhs);
	const auto equal_bits = Binary(state, max_value ? spv::OpBitwiseAnd : spv::OpBitwiseOr,
	                               bits_type, lhs_bits, rhs_bits);
	result = Select(state, TypeF64(state), equal,
	                Unary(state, spv::OpBitcast, TypeF64(state), equal_bits), result);

	// Non-IEEE mode selects the other operand for NaN, and lhs when both are NaN. The ordered
	// compares already pick rhs for a NaN lhs.
	return Select(state, TypeF64(state), Unary(state, spv::OpIsNan, TypeBool(state), rhs),
	              lhs, result);
}

uint32_t EmitMulHigh(EmitterState& state, uint32_t lhs, uint32_t rhs, bool signed_value) {
	const auto operand_type = signed_value ? TypeI32(state) : TypeU32(state);
	const auto pair_type    = signed_value ? TypeI32Pair(state) : TypeU32Pair(state);
	uint32_t   lhs_operand  = lhs;
	uint32_t   rhs_operand  = rhs;
	if (signed_value) {
		lhs_operand = Unary(state, spv::OpBitcast, TypeI32(state), lhs);
		rhs_operand = Unary(state, spv::OpBitcast, TypeI32(state), rhs);
	}
	const auto extended = state.builder.AllocateId();
	state.builder.AddFunction(signed_value ? spv::OpSMulExtended : spv::OpUMulExtended, pair_type,
	                          extended, lhs_operand, rhs_operand);
	const auto high = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeExtract, operand_type, high, extended, 1);
	return signed_value ? Unary(state, spv::OpBitcast, TypeU32(state), high) : high;
}

uint32_t EmitFMinMax3(EmitterState& state, uint32_t a, uint32_t b, uint32_t c, bool max_value) {
	return EmitMinMaxF32Value(state, EmitMinMaxF32Value(state, a, b, max_value), c, max_value);
}

uint32_t EmitF32ToU32(EmitterState& state, uint32_t src, bool signed_value) {
	// Clamping first keeps the truncating conversion defined; NaN and values past the largest
	// float below the integer limit are selected afterwards.
	const auto clamped =
	    EmitExt(state, TypeF32(state), GLSLstd450NClamp,
	            {src, ConstantF32(state, signed_value ? 0xcf000000u : 0u),
	             ConstantF32(state, signed_value ? 0x4effffffu : 0x4f7fffffu)});
	const auto converted = signed_value
	                           ? Unary(state, spv::OpBitcast, TypeU32(state),
	                                   Unary(state, spv::OpConvertFToS, TypeI32(state), clamped))
	                           : Unary(state, spv::OpConvertFToU, TypeU32(state), clamped);
	const auto above     = Binary(state, spv::OpFOrdGreaterThanEqual, TypeBool(state), src,
	                              ConstantF32(state, signed_value ? 0x4f000000u : 0x4f800000u));
	const auto high =
	    Select(state, TypeU32(state), above,
	           ConstantU32(state, signed_value ? 0x7fffffffu : 0xffffffffu), converted);
	return Select(state, TypeU32(state), Unary(state, spv::OpIsNan, TypeBool(state), src),
	              ConstantU32(state, 0), high);
}

} // namespace

uint32_t EmitF32BitsToF16RtzBits(EmitterState& state, uint32_t bits) {
	// Native half conversion causes regressions; use compact integer RTZ conversion.
	const auto abs  = EmitAndConstant(state, bits, 0x7fffffffu);
	const auto sign = EmitAndConstant(
	    state, Binary(state, spv::OpShiftRightLogical, TypeU32(state), bits, ConstantU32(state, 16)),
	    0x8000u);
	const auto exp = Binary(state, spv::OpShiftRightLogical, TypeU32(state), abs,
	                        ConstantU32(state, 23));
	const auto mant = EmitAndConstant(state, abs, 0x007fffffu);

	// Align the hidden bit to the half subnormal mantissa. Even unused shifts must be < 32.
	const auto shift = EmitUMin32(
	    state, Binary(state, spv::OpISub, TypeU32(state), ConstantU32(state, 126), exp),
	    ConstantU32(state, 31));
	const auto sub = Binary(state, spv::OpShiftRightLogical, TypeU32(state),
	                        EmitOrU32(state, mant, ConstantU32(state, 0x00800000u)), shift);

	// Drop 13 mantissa bits and rebias the exponent; finite overflow saturates to max half.
	const auto truncated = Binary(state, spv::OpShiftRightLogical, TypeU32(state), abs,
	                              ConstantU32(state, 13));
	const auto normal = EmitUMin32(
	    state, Binary(state, spv::OpISub, TypeU32(state), truncated, ConstantU32(state, 0x1c000u)),
	    ConstantU32(state, 0x7bffu));
	const auto finite = Select(state, TypeU32(state),
	                           EmitCompareU32Constant(state, spv::OpULessThan, abs, 0x38800000u),
	                           sub, normal);
	const auto nan = EmitOrU32(state, EmitAndConstant(state, truncated, 0x03ffu),
	                           ConstantU32(state, 0x7e00u));
	const auto special = Select(state, TypeU32(state),
	                            EmitCompareU32Constant(state, spv::OpIEqual, mant, 0),
	                            ConstantU32(state, 0x7c00u), nan);
	const auto magnitude = Select(
	    state, TypeU32(state),
	    EmitCompareU32Constant(state, spv::OpUGreaterThanEqual, abs, 0x7f800000u), special, finite);
	return EmitOrU32(state, sign, magnitude);
}

namespace {
uint32_t TypeF16Vector2(EmitterState& state) {
	return state.builder.Type(spv::OpTypeVector, state.builder.Type(spv::OpTypeFloat, 16u), 2u);
}

uint32_t BitcastToF16x2(EmitterState& state, uint32_t bits) {
	return Unary(state, spv::OpBitcast, TypeF16Vector2(state), bits);
}

uint32_t BitcastF16x2ToU32(EmitterState& state, uint32_t value) {
	return Unary(state, spv::OpBitcast, TypeU32(state), value);
}

// KYTY_FAST_MINMAX: one GLSL NMin/NMax instead of the exact guest min/max emulation.
uint32_t EmitFastMinMaxF32(EmitterState& state, uint32_t a, uint32_t b, bool max_value) {
	return EmitExt(state, TypeF32(state), max_value ? GLSLstd450NMax : GLSLstd450NMin, {a, b});
}
} // namespace

// Native packed f16 (KYTY_NATIVE_FP16): u32 -> f16vec2, vector op, f16vec2 -> u32. The FMA is a
// single-rounded GLSL Fma, matching v_pk_fma_f16 (the f32 path double-rounds).
uint32_t EmitFPAdd16x2(EmitterState& state, uint32_t a, uint32_t b) {
	return BitcastF16x2ToU32(
	    state, Binary(state, spv::OpFAdd, TypeF16Vector2(state), BitcastToF16x2(state, a),
	                  BitcastToF16x2(state, b)));
}

uint32_t EmitFPMul16x2(EmitterState& state, uint32_t a, uint32_t b) {
	return BitcastF16x2ToU32(
	    state, Binary(state, spv::OpFMul, TypeF16Vector2(state), BitcastToF16x2(state, a),
	                  BitcastToF16x2(state, b)));
}

uint32_t EmitFPFma16x2(EmitterState& state, uint32_t a, uint32_t b, uint32_t c) {
	return BitcastF16x2ToU32(
	    state, EmitExt(state, TypeF16Vector2(state), GLSLstd450Fma,
	                   {BitcastToF16x2(state, a), BitcastToF16x2(state, b),
	                    BitcastToF16x2(state, c)}));
}

uint32_t EmitFPClamp16x2(EmitterState& state, uint32_t a) {
	const auto half = state.builder.Type(spv::OpTypeFloat, 16u);
	const auto zero = state.builder.Constant(spv::OpConstant, half, 0x0000u);
	const auto one  = state.builder.Constant(spv::OpConstant, half, 0x3c00u);
	const auto vec  = TypeF16Vector2(state);
	const auto zero2 = state.builder.Constant(spv::OpConstantComposite, vec, zero, zero);
	const auto one2  = state.builder.Constant(spv::OpConstantComposite, vec, one, one);
	return BitcastF16x2ToU32(
	    state, EmitExt(state, vec, GLSLstd450FClamp, {BitcastToF16x2(state, a), zero2, one2}));
}

namespace {
uint32_t TypeF16(EmitterState& state) {
	return state.builder.Type(spv::OpTypeFloat, 16u);
}

bool DominatesHalfCache(const ValueEmitContext& ctx, const IR::Block* block,
                        uint32_t exec_branch_label) {
	return block == ctx.state.current_block &&
	       (exec_branch_label == 0u || exec_branch_label == ctx.active_exec_branch_label);
}

IR::Value UnwrapExecSelect(const ValueEmitContext& ctx, IR::Value value,
                           IR::Value exec_guard = {}, bool* used_exec_guard = nullptr) {
	value = value.Resolve();
	for (uint32_t depth = 0; depth < 4u; ++depth) {
		const auto* inst = value.IsImmediate() ? nullptr : value.TryInstruction();
		if (inst == nullptr) break;
		const auto op = inst->GetOpcode();
		if ((op == IR::ValueOpcode::SelectU32 || op == IR::ValueOpcode::SelectF32) &&
		    inst->NumArgs() == 3u) {
			const auto fallback = inst->Arg(2).Resolve();
			if (!fallback.IsImmediate()) {
				const auto* fb_inst = fallback.TryInstruction();
				if (fb_inst != nullptr && fb_inst->GetOpcode() == IR::ValueOpcode::UndefU32) {
					value = inst->Arg(1).Resolve();
					continue;
				}
			}
			const auto cond = inst->Arg(0).Resolve();
			if (ctx.active_exec_branch_label != 0u && !ctx.active_exec.IsEmpty() &&
			    cond == ctx.active_exec) {
				value = inst->Arg(1).Resolve();
				continue;
			}
			if (!exec_guard.IsEmpty() && cond == exec_guard) {
				if (used_exec_guard != nullptr) *used_exec_guard = true;
				value = inst->Arg(1).Resolve();
				continue;
			}
		}
		break;
	}
	return value;
}

// The f16 a U32 holds in its low half, or the lane of an F16LaneExtract's source: a component of
// the source register viewed as an f16vec2, which the host compiler reads as a register half.
uint32_t HalfOf(ValueEmitContext& ctx, IR::Value value) {
	auto&       state    = ctx.state;
	const auto  resolved = UnwrapExecSelect(ctx, value);
	const auto* producer = resolved.IsImmediate() ? nullptr : resolved.TryInstruction();
	if (producer != nullptr) {
		if (const auto found = ctx.low_half_values.find(producer);
		    found != ctx.low_half_values.end() &&
		    DominatesHalfCache(ctx, found->second.block, found->second.exec_branch_label)) {
			return found->second.half_id;
		}
	}
	uint32_t bits = 0;
	uint32_t lane = 0;
	if (producer != nullptr && producer->GetOpcode() == IR::ValueOpcode::F16LaneExtract &&
	    producer->Arg(1).Resolve().IsImmediate()) {
		lane = producer->Arg(1).Resolve().U32() & 1u;
		if (ShaderF16LoadOpt()) {
			const auto  src_val  = UnwrapExecSelect(ctx, producer->Arg(0));
			const auto* src_inst = src_val.IsImmediate() ? nullptr : src_val.TryInstruction();
			if (src_inst != nullptr) {
				if (const auto found = ctx.pair_half_values.find(src_inst);
				    found != ctx.pair_half_values.end() &&
				    DominatesHalfCache(ctx, found->second.block, found->second.exec_branch_label) &&
				    found->second.lanes[lane] != 0u) {
					return found->second.lanes[lane];
				}
			}
		}
		bits = ctx.Def(producer->Arg(0));
	} else {
		bits = ctx.Def(value);
	}
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeExtract, TypeF16(state), result, BitcastToF16x2(state, bits), lane);
	return result;
}

uint32_t HalfToLow(EmitterState& state, uint32_t half) {
	const auto zero = state.builder.Constant(spv::OpConstant, TypeF16(state), 0x0000u);
	const auto pair = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeConstruct, TypeF16Vector2(state), pair, half, zero);
	return BitcastF16x2ToU32(state, pair);
}

uint32_t FinishLowHalf(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t half) {
	if (ShaderF16LoadOpt()) {
		ctx.low_half_values.insert_or_assign(
		    &inst, ValueEmitContext::LowHalfValue {ctx.state.current_block,
		                                           ctx.active_exec_branch_label, half});
		if (ctx.skip_low_half_pack.contains(&inst) && inst.Definition(ctx.half) == 0u) {
			return 0u;
		}
	}
	return HalfToLow(ctx.state, half);
}

uint32_t EmitHalfBinary(ValueEmitContext& ctx, const IR::Inst& inst, spv::Op opcode) {
	auto& state = ctx.state;
	return FinishLowHalf(
	    ctx, inst, Binary(state, opcode, TypeF16(state), HalfOf(ctx, inst.Arg(0)), HalfOf(ctx, inst.Arg(1))));
}

uint32_t TryExactF16(ValueEmitContext& ctx, IR::Value value, IR::Value exec_guard,
                     bool* used_exec_guard) {
	if (!ShaderF16LoadOpt() || !ShaderF16Converts()) return 0u;
	auto& state = ctx.state;
	value       = UnwrapExecSelect(ctx, value, exec_guard, used_exec_guard);
	const auto exact_imm = [&](uint32_t bits) -> uint32_t {
		uint32_t half = 0u;
		switch (bits) {
			case 0x00000000u: half = 0x0000u; break;
			case 0x80000000u: half = 0x8000u; break;
			case 0x3f800000u: half = 0x3c00u; break;
			case 0xbf800000u: half = 0xbc00u; break;
			default: return 0u;
		}
		state.builder.RequireCapability(spv::CapabilityFloat16);
		return state.builder.Constant(spv::OpConstant, TypeF16(state), half);
	};
	if (value.IsImmediate() && value.GetType() == IR::Type::F32) {
		return exact_imm(std::bit_cast<uint32_t>(value.F32Value()));
	}
	const auto* inst = value.IsImmediate() ? nullptr : value.TryInstruction();
	if (inst != nullptr && inst->GetOpcode() == IR::ValueOpcode::BitCastF32U32) {
		value = UnwrapExecSelect(ctx, inst->Arg(0), exec_guard, used_exec_guard);
		if (value.IsImmediate() && value.GetType() == IR::Type::U32) {
			return exact_imm(value.U32());
		}
		inst = value.IsImmediate() ? nullptr : value.TryInstruction();
	}
	if (inst == nullptr) return 0u;
	const IR::Inst* source = inst;
	uint32_t        lane   = 0u;
	const auto      op     = inst->GetOpcode();
	if (op == IR::ValueOpcode::CompositeExtractU32x2 ||
	    op == IR::ValueOpcode::CompositeExtractU32x3 ||
	    op == IR::ValueOpcode::CompositeExtractU32x4) {
		const auto idx = inst->Arg(1).Resolve();
		if (!idx.IsImmediate() || idx.U32() >= 4u) return 0u;
		const auto vec = inst->Arg(0).Resolve();
		source         = vec.IsImmediate() ? nullptr : vec.TryInstruction();
		lane           = idx.U32();
	}
	if (source == nullptr) return 0u;
	const auto found = ctx.exact_f16_vectors.find(source);
	if (found == ctx.exact_f16_vectors.end()) return 0u;
	const auto& entry = found->second;
	if (!DominatesHalfCache(ctx, entry.block, entry.exec_branch_label)) return 0u;
	return entry.lanes[lane];
}
} // namespace

uint32_t EmitF16LaneExtract(EmitterState& state, uint32_t bits, uint32_t lane) {
	const auto offset = Binary(state, spv::OpShiftLeftLogical, TypeU32(state), lane, ConstantU32(state, 4));
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpBitFieldUExtract, TypeU32(state), result, bits, offset, ConstantU32(state, 16));
	return result;
}

uint32_t EmitF16LaneInsert(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state = ctx.state;
	const auto lane  = inst.Arg(2).Resolve();
	if (!lane.IsImmediate()) {
		const auto offset = Binary(state, spv::OpShiftLeftLogical, TypeU32(state), ctx.Def(inst.Arg(2)),
		                           ConstantU32(state, 4));
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpBitFieldInsert, TypeU32(state), result, ctx.Def(inst.Arg(0)),
		                          ctx.Def(inst.Arg(1)), offset, ConstantU32(state, 16));
		return result;
	}
	const auto half  = HalfOf(ctx, inst.Arg(1));
	const auto index = lane.U32() & 1u;
	if (ShaderF16LoadOpt()) {
		std::array<uint32_t, 2> lanes {};
		const auto              base_val  = UnwrapExecSelect(ctx, inst.Arg(0));
		const auto*             base_inst = base_val.IsImmediate() ? nullptr : base_val.TryInstruction();
		if (base_inst != nullptr) {
			if (const auto found = ctx.pair_half_values.find(base_inst);
			    found != ctx.pair_half_values.end() &&
			    DominatesHalfCache(ctx, found->second.block, found->second.exec_branch_label)) {
				lanes = found->second.lanes;
			}
		}
		lanes[index] = half;
		ctx.pair_half_values.insert_or_assign(
		    &inst, ValueEmitContext::PairHalfValues {state.current_block,
		                                             ctx.active_exec_branch_label, lanes});
		if (lanes[1u - index] != 0u) {
			const auto pair = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeConstruct, TypeF16Vector2(state), pair,
			                          lanes[0], lanes[1]);
			return BitcastF16x2ToU32(state, pair);
		}
	}
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeInsert, TypeF16Vector2(state), result, half,
	                          BitcastToF16x2(state, ctx.Def(inst.Arg(0))), index);
	return BitcastF16x2ToU32(state, result);
}

uint32_t EmitFPAdd16Low(ValueEmitContext& ctx, const IR::Inst& inst) {
	return EmitHalfBinary(ctx, inst, spv::OpFAdd);
}

uint32_t EmitFPSub16Low(ValueEmitContext& ctx, const IR::Inst& inst) {
	return EmitHalfBinary(ctx, inst, spv::OpFSub);
}

uint32_t EmitFPMul16Low(ValueEmitContext& ctx, const IR::Inst& inst) {
	return EmitHalfBinary(ctx, inst, spv::OpFMul);
}

uint32_t EmitFPFma16Low(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	return FinishLowHalf(
	    ctx, inst,
	    EmitExt(state, TypeF16(state), GLSLstd450Fma,
	            {HalfOf(ctx, inst.Arg(0)), HalfOf(ctx, inst.Arg(1)), HalfOf(ctx, inst.Arg(2))}));
}

uint32_t EmitFPUnary16Low(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state = ctx.state;
	const auto op    = inst.Arg(1).Resolve();
	EXIT_IF(!op.IsImmediate());
	const auto x = HalfOf(ctx, inst.Arg(0));
	uint32_t   result;
	const auto glsl = [&](GLSLstd450 function) { return EmitExt(state, TypeF16(state), function, {x}); };
	switch (static_cast<IR::F16UnaryOp>(op.U32())) {
		case IR::F16UnaryOp::Recip:
			result = Binary(state, spv::OpFDiv, TypeF16(state),
			                state.builder.Constant(spv::OpConstant, TypeF16(state), 0x3c00u), x);
			break;
		case IR::F16UnaryOp::Sqrt: result = glsl(GLSLstd450Sqrt); break;
		case IR::F16UnaryOp::RecipSqrt: result = glsl(GLSLstd450InverseSqrt); break;
		case IR::F16UnaryOp::Log2: result = glsl(GLSLstd450Log2); break;
		case IR::F16UnaryOp::Exp2: result = glsl(GLSLstd450Exp2); break;
		case IR::F16UnaryOp::Floor: result = glsl(GLSLstd450Floor); break;
		case IR::F16UnaryOp::Ceil: result = glsl(GLSLstd450Ceil); break;
		case IR::F16UnaryOp::Trunc: result = glsl(GLSLstd450Trunc); break;
		case IR::F16UnaryOp::RoundEven: result = glsl(GLSLstd450RoundEven); break;
		case IR::F16UnaryOp::Fract: result = glsl(GLSLstd450Fract); break;
		default: EXIT("unknown f16 unary op %u\n", op.U32());
	}
	return FinishLowHalf(ctx, inst, result);
}

uint32_t EmitFPMinMax16Low(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state = ctx.state;
	const auto max   = inst.Arg(2).Resolve();
	EXIT_IF(!max.IsImmediate());
	return FinishLowHalf(
	    ctx, inst,
	    EmitExt(state, TypeF16(state), max.U32() != 0u ? GLSLstd450NMax : GLSLstd450NMin,
	            {HalfOf(ctx, inst.Arg(0)), HalfOf(ctx, inst.Arg(1))}));
}

uint32_t EmitFPMinMax16x2(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state = ctx.state;
	const auto max   = inst.Arg(2).Resolve();
	EXIT_IF(!max.IsImmediate());
	return BitcastF16x2ToU32(
	    state, EmitExt(state, TypeF16Vector2(state), max.U32() != 0u ? GLSLstd450NMax : GLSLstd450NMin,
	                   {BitcastToF16x2(state, ctx.Def(inst.Arg(0))), BitcastToF16x2(state, ctx.Def(inst.Arg(1)))}));
}

uint32_t EmitF16x2Swizzle(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state = ctx.state;
	const auto bits  = ctx.Def(inst.Arg(0));
	const auto lo    = inst.Arg(1).Resolve();
	const auto hi    = inst.Arg(2).Resolve();
	if (!lo.IsImmediate() || !hi.IsImmediate()) {
		const auto low = Binary(state, spv::OpShiftRightLogical, TypeU32(state), bits,
		                        Binary(state, spv::OpShiftLeftLogical, TypeU32(state), ctx.Def(inst.Arg(1)), ConstantU32(state, 4)));
		const auto high = Binary(state, spv::OpShiftRightLogical, TypeU32(state), bits,
		                         Binary(state, spv::OpShiftLeftLogical, TypeU32(state), ctx.Def(inst.Arg(2)), ConstantU32(state, 4)));
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpBitFieldInsert, TypeU32(state), result,
		                          Binary(state, spv::OpBitwiseAnd, TypeU32(state), low, ConstantU32(state, 0xffffu)), high,
		                          ConstantU32(state, 16), ConstantU32(state, 16));
		return result;
	}
	const auto vector = BitcastToF16x2(state, bits);
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpVectorShuffle, TypeF16Vector2(state), result, vector, vector, lo.U32() & 1u,
	                          hi.U32() & 1u);
	return BitcastF16x2ToU32(state, result);
}

uint32_t EmitFPFma32(EmitterState& state, uint32_t a, uint32_t b, uint32_t c) {
	const auto result = EmitGlsl<GLSLstd450Fma, IR::Type::F32>(state, a, b, c);
	if (!state.profile.relaxed_float && !ShaderFastMinMax()) {
		state.builder.AddAnnotation(spv::OpDecorate, result, spv::DecorationNoContraction);
	}
	return result;
}

uint32_t EmitFPMad32(EmitterState& state, uint32_t a, uint32_t b, uint32_t c) {
	if (ShaderFusedMad() && (state.program.stage == ShaderType::Pixel || state.program.stage == ShaderType::Compute)) {
		return EmitGlsl<GLSLstd450Fma, IR::Type::F32>(state, a, b, c);
	}
	// Explicit denormal checks typically drop 3DMiniGolf menu FPS from 28-29 to 21-24
	// on NVIDIA RTX 5080 Laptop GPU, so leave them disabled for this experiment.
	// a = EmitFlushF32DenormToSignedZero(state, a);
	// b = EmitFlushF32DenormToSignedZero(state, b);
	// c = EmitFlushF32DenormToSignedZero(state, c);
	const auto product = EmitFPMul32(state, a, b);
	state.builder.AddAnnotation(spv::OpDecorate, product, spv::DecorationNoContraction);
	// const auto sum = EmitFPAdd32(state, EmitFlushF32DenormToSignedZero(state, product), c);
	const auto sum = EmitFPAdd32(state, product, c);
	state.builder.AddAnnotation(spv::OpDecorate, sum, spv::DecorationNoContraction);
	// return EmitFlushF32DenormToSignedZero(state, sum);
	return sum;
}

uint32_t EmitFindUMsb64(EmitterState& state, uint32_t value) {
	// GLSL FindUMsb is restricted to 32-bit components.
	const auto unpacked = Unary(state, spv::OpBitcast, TypeU32Vector(state, 2), value);
	const auto pair =
	    ExtractPair(state, EmitExt(state, TypeU32Vector(state, 2), GLSLstd450FindUMsb, {unpacked}));
	const auto high_found =
	    Binary(state, spv::OpINotEqual, TypeBool(state), pair.high, ConstantU32(state, UINT32_MAX));
	return Select(state, TypeU32(state), high_found,
	              Binary(state, spv::OpIAdd, TypeU32(state), pair.high, ConstantU32(state, 32)),
	              pair.low);
}

uint32_t EmitConvertU16U32(EmitterState& state, uint32_t arg0) {
	return EmitNative<spv::OpBitwiseAnd, IR::Type::U16>(state, arg0, ConstantU32(state, 0xffffu));
}

uint32_t EmitConvertU8U32(EmitterState& state, uint32_t arg0) {
	return EmitNative<spv::OpBitwiseAnd, IR::Type::U8>(state, arg0, ConstantU32(state, 0xffu));
}

uint32_t EmitConvertF16F32(EmitterState& state, uint32_t arg0) {
	if (ShaderF16Converts()) {
		state.builder.RequireCapability(spv::CapabilityFloat16);
		return HalfToLow(state, Unary(state, spv::OpFConvert, TypeF16(state), arg0));
	}
	const auto pair = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(state, 2), pair, arg0,
	                          ConstantF32(state, 0));
	return EmitPackHalf2x16(state, pair);
}

uint32_t EmitConvertS32F32(EmitterState& state, uint32_t arg0) {
	return EmitF32ToU32(state, arg0, true);
}

uint32_t EmitConvertU32F32(EmitterState& state, uint32_t arg0) {
	return EmitF32ToU32(state, arg0, false);
}

uint32_t EmitConvertF32F64(EmitterState& state, uint32_t arg0) {
	const auto converted = Unary(state, spv::OpFConvert, TypeF32(state), arg0);
	const auto source    = EmitNative<spv::OpCompositeExtract, IR::Type::U32>(
	    state, Unary(state, spv::OpBitcast, TypeU32Vector(state, 2), arg0), 1u);
	const auto exponent = EmitAndConstant(state, source, 0x7ff00000u);
	const auto overflow =
	    Binary(state, spv::OpLogicalAnd, TypeBool(state),
	           EmitCompareU32Constant(state, spv::OpUGreaterThan, exponent, 0x47e00000u),
	           EmitCompareU32Constant(state, spv::OpULessThan, exponent, 0x7ff00000u));
	const auto clamped = EmitOrU32(state, EmitAndConstant(state, source, 0x80000000u),
	                               ConstantU32(state, 0x7f7fffffu));
	return EmitFlushF32DenormToSignedZero(
	    state, Select(state, TypeF32(state), overflow,
	                  Unary(state, spv::OpBitcast, TypeF32(state), clamped), converted));
}

uint32_t EmitConvertF64F32(EmitterState& state, uint32_t arg0) {
	return EmitNative<spv::OpFConvert, IR::Type::F64>(state,
	                                                  EmitFlushF32DenormToSignedZero(state, arg0));
}

uint32_t EmitCompositeConstructU64(ValueEmitContext& ctx, uint32_t arg0, IR::Value arg1) {
	arg1 = arg1.Resolve();
	return arg1.IsImmediate() && arg1.U32() == 0u
	           ? Unary(ctx.state, spv::OpUConvert, TypeU64(ctx.state), arg0)
	           : PackU64(ctx.state, arg0, ctx.Def(arg1));
}

uint32_t EmitCompositeExtractU64(EmitterState& state, uint32_t arg0, IR::Value arg1) {
	const auto value = arg1.U32() == 0u ? arg0
	                                    : Binary(state, spv::OpShiftRightLogical, TypeU64(state),
	                                             arg0, ConstantU32(state, 32));
	return Unary(state, spv::OpUConvert, TypeU32(state), value);
}

uint32_t EmitCompositeExtractU32x2(EmitterState& state, uint32_t arg0, IR::Value arg1) {
	return EmitNative<spv::OpCompositeExtract, IR::Type::U32>(state, arg0, arg1.U32());
}

uint32_t EmitPackFloat2x16Rtz(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&     state      = ctx.state;
	IR::Value exec_guard {};
	if (ShaderF16LoadOpt()) {
		if (const auto found = ctx.exact_pack_exec_guard.find(&inst);
		    found != ctx.exact_pack_exec_guard.end()) {
			exec_guard = found->second;
		}
	}
	bool       used_exec_guard = false;
	const auto exact0          = TryExactF16(ctx, inst.Arg(0), exec_guard, &used_exec_guard);
	const auto exact1          = TryExactF16(ctx, inst.Arg(1), exec_guard, &used_exec_guard);
	if (exact0 != 0u && exact1 != 0u) {
		// Exact F16 round-trip (e.g. R16G16B16A16_FLOAT load -> F32 -> V_CVT_PKRTZ_F16_F32):
		// values already widened from f16 pack back with identical bits under RTZ and RTE.
		state.builder.RequireCapability(spv::CapabilityFloat16);
		const auto pair = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeConstruct, TypeF16Vector2(state), pair, exact0,
		                          exact1);
		if (ShaderF16LoadOpt() && !used_exec_guard) {
			ctx.pair_half_values.insert_or_assign(
			    &inst, ValueEmitContext::PairHalfValues {state.current_block,
			                                             ctx.active_exec_branch_label,
			                                             {exact0, exact1}});
		}
		return BitcastF16x2ToU32(state, pair);
	}
	if (ShaderNativePkrtz()) {
		if (g_shader_native_pkrtz.load(std::memory_order_relaxed)) {
			// AMD: one lane per PackHalf2x16, merged with integer ops (see the RDNA4 driver note
			// in spirvEmitterImage.cpp). The AMD compiler emits v_cvt_pk_rtz_f16_f32 for
			// PackHalf2x16 also in shaders that declare RoundingModeRTE for f16.
			const auto arg0      = ctx.Def(inst.Arg(0));
			const auto arg1      = ctx.Def(inst.Arg(1));
			const auto pack_lane = [&](uint32_t lane) {
				const auto pair = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(state, 2), pair,
				                          lane, ConstantF32(state, 0));
				return EmitPackHalf2x16(state, pair);
			};
			return Binary(state, spv::OpBitwiseOr, TypeU32(state), pack_lane(arg0),
			              Binary(state, spv::OpShiftLeftLogical, TypeU32(state), pack_lane(arg1),
			                     ConstantU32(state, 16)));
		}
		// Non-AMD opt-in (KYTY_NATIVE_PKRTZ=1): emit native f16 conversion directly.
		if (ShaderF16Converts()) {
			state.builder.RequireCapability(spv::CapabilityFloat16);
			const auto h0 = exact0 != 0u
			                    ? exact0
			                    : Unary(state, spv::OpFConvert, TypeF16(state), ctx.Def(inst.Arg(0)));
			const auto h1 = exact1 != 0u
			                    ? exact1
			                    : Unary(state, spv::OpFConvert, TypeF16(state), ctx.Def(inst.Arg(1)));
			const auto pair = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeConstruct, TypeF16Vector2(state), pair, h0, h1);
			if (ShaderF16LoadOpt() && !used_exec_guard) {
				ctx.pair_half_values.insert_or_assign(
				    &inst, ValueEmitContext::PairHalfValues {state.current_block,
				                                             ctx.active_exec_branch_label,
				                                             {h0, h1}});
			}
			return BitcastF16x2ToU32(state, pair);
		}
		const auto arg0 = ctx.Def(inst.Arg(0));
		const auto arg1 = ctx.Def(inst.Arg(1));
		const auto pair = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(state, 2), pair, arg0,
		                          arg1);
		return EmitPackHalf2x16(state, pair);
	}
	const auto arg0 = ctx.Def(inst.Arg(0));
	const auto arg1 = ctx.Def(inst.Arg(1));
	return EmitNative<spv::OpBitFieldInsert, IR::Type::U32>(
	    state, EmitF32BitsToF16RtzBits(state, EmitBitcastF32ToU32(state, arg0)),
	    EmitF32BitsToF16RtzBits(state, EmitBitcastF32ToU32(state, arg1)),
	    ConstantU32(state, 16), ConstantU32(state, 16));
}

uint32_t EmitFPSaturate32(EmitterState& state, uint32_t arg0) {
	if (!ShaderNanClamp()) {
		return EmitExt(state, TypeF32(state), GLSLstd450FClamp,
		               {arg0, ConstantF32(state, 0), ConstantF32(state, 0x3f800000u)});
	}
	// The clamp modifier runs in DX10 clamp mode: NaN becomes 0, as NClamp's NMax step does.
	return EmitExt(state, TypeF32(state), GLSLstd450NClamp,
	               {arg0, ConstantF32(state, 0), ConstantF32(state, 0x3f800000u)});
}

uint32_t EmitSMulHi(EmitterState& state, uint32_t arg0, uint32_t arg1) {
	return EmitMulHigh(state, arg0, arg1, true);
}

uint32_t EmitUMulHi(EmitterState& state, uint32_t arg0, uint32_t arg1) {
	return EmitMulHigh(state, arg0, arg1, false);
}

uint32_t EmitSMinTri32(EmitterState& state, uint32_t arg0, uint32_t arg1, uint32_t arg2) {
	return EmitSMin32(state, arg0, EmitSMin32(state, arg1, arg2));
}

uint32_t EmitSMaxTri32(EmitterState& state, uint32_t arg0, uint32_t arg1, uint32_t arg2) {
	return EmitSMax32(state, arg0, EmitSMax32(state, arg1, arg2));
}

uint32_t EmitUMinTri32(EmitterState& state, uint32_t arg0, uint32_t arg1, uint32_t arg2) {
	return EmitUMin32(state, arg0, EmitUMin32(state, arg1, arg2));
}

uint32_t EmitUMaxTri32(EmitterState& state, uint32_t arg0, uint32_t arg1, uint32_t arg2) {
	return EmitUMax32(state, arg0, EmitUMax32(state, arg1, arg2));
}

uint32_t EmitSMedTri32(EmitterState& state, uint32_t arg0, uint32_t arg1, uint32_t arg2) {
	const auto high_min = EmitSMin32(state, EmitSMax32(state, arg0, arg1), arg2);
	return EmitSMax32(state, EmitSMin32(state, arg0, arg1), high_min);
}

uint32_t EmitUMedTri32(EmitterState& state, uint32_t arg0, uint32_t arg1, uint32_t arg2) {
	const auto high_min = EmitUMin32(state, EmitUMax32(state, arg0, arg1), arg2);
	return EmitUMax32(state, EmitUMin32(state, arg0, arg1), high_min);
}

uint32_t EmitFPMin32(EmitterState& state, uint32_t arg0, uint32_t arg1) {
	if (ShaderFastMinMax()) {
		return EmitFastMinMaxF32(state, arg0, arg1, false);
	}
	return EmitMinMaxF32Value(state, arg0, arg1, false);
}

uint32_t EmitFPMax32(EmitterState& state, uint32_t arg0, uint32_t arg1) {
	if (ShaderFastMinMax()) {
		return EmitFastMinMaxF32(state, arg0, arg1, true);
	}
	return EmitMinMaxF32Value(state, arg0, arg1, true);
}

uint32_t EmitFPMin64(EmitterState& state, uint32_t arg0, uint32_t arg1) {
	return EmitMinMaxF64(state, arg0, arg1, false);
}

uint32_t EmitFPMax64(EmitterState& state, uint32_t arg0, uint32_t arg1) {
	return EmitMinMaxF64(state, arg0, arg1, true);
}

uint32_t EmitFPMinTri32(EmitterState& state, uint32_t arg0, uint32_t arg1, uint32_t arg2) {
	if (ShaderFastMinMax()) {
		return EmitFastMinMaxF32(state, EmitFastMinMaxF32(state, arg0, arg1, false), arg2, false);
	}
	return EmitFMinMax3(state, arg0, arg1, arg2, false);
}

uint32_t EmitFPMaxTri32(EmitterState& state, uint32_t arg0, uint32_t arg1, uint32_t arg2) {
	if (ShaderFastMinMax()) {
		return EmitFastMinMaxF32(state, EmitFastMinMaxF32(state, arg0, arg1, true), arg2, true);
	}
	return EmitFMinMax3(state, arg0, arg1, arg2, true);
}

// KYTY_FAST_DENORM: skip the explicit input flush (see spirvHalfLanes.h).
static uint32_t FlushInputDenorm(EmitterState& state, uint32_t value) {
	return FastDenormEnabled() ? value : EmitFlushF32DenormToSignedZero(state, value);
}

uint32_t EmitFPRecip32(EmitterState& state, uint32_t arg0) {
	const auto source = FlushInputDenorm(state, arg0);
	return Binary(state, spv::OpFDiv, TypeF32(state), ConstantF32(state, 0x3f800000u), source);
}

uint32_t EmitFPRecip64(EmitterState& state, uint32_t arg0) {
	const auto one = state.builder.Constant(spv::OpConstant, TypeF64(state), 0u, 0x3ff00000u);
	return EmitNative<spv::OpFDiv, IR::Type::F64>(state, one, arg0);
}

uint32_t EmitFPRecipIFlag32(EmitterState& state, uint32_t arg0) {
	// Integer-to-float inputs used by IFLAG cannot be denormal.
	return Binary(state, spv::OpFDiv, TypeF32(state), ConstantF32(state, 0x3f800000u), arg0);
}

uint32_t EmitFPRecipSqrt32(EmitterState& state, uint32_t arg0) {
	return EmitExt(state, TypeF32(state), GLSLstd450InverseSqrt,
	               {FlushInputDenorm(state, arg0)});
}

uint32_t EmitFPSqrt(EmitterState& state, uint32_t arg0) {
	return EmitExt(state, TypeF32(state), GLSLstd450Sqrt,
	               {FlushInputDenorm(state, arg0)});
}

uint32_t EmitFPExp2(EmitterState& state, uint32_t arg0) {
	// KYTY_FAST_DENORM: FlushInputDenorm matches upstream's no-flush when fast-denorm is on.
	return EmitExt(state, TypeF32(state), GLSLstd450Exp2,
	               {FlushInputDenorm(state, arg0)});
}

uint32_t EmitFPLog2(EmitterState& state, uint32_t arg0) {
	return EmitExt(state, TypeF32(state), GLSLstd450Log2,
	               {FlushInputDenorm(state, arg0)});
}

uint32_t EmitFPLdexp(EmitterState& state, uint32_t arg0, uint32_t arg1) {
	const auto exponent = Unary(state, spv::OpBitcast, TypeI32(state), arg1);
	return EmitExt(state, TypeF32(state), GLSLstd450Ldexp, {arg0, exponent});
}

uint32_t EmitFPSin(EmitterState& state, uint32_t arg0) {
	auto source = EmitTrigCycleF32(state, arg0, !state.profile.relaxed_float && !ShaderFastMinMax());
	source = Binary(state, spv::OpFMul, TypeF32(state), source, ConstantF32(state, 0x40c90fdbu));
	return EmitExt(state, TypeF32(state), GLSLstd450Sin, {source});
}

uint32_t EmitFPCos(EmitterState& state, uint32_t arg0) {
	auto source = EmitTrigCycleF32(state, arg0, false);
	source = Binary(state, spv::OpFMul, TypeF32(state), source, ConstantF32(state, 0x40c90fdbu));
	return EmitExt(state, TypeF32(state), GLSLstd450Cos, {source});
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter

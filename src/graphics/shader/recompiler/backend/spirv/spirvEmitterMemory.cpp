#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInstructions.h"

#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/shader.h"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <utility>

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {
namespace {

uint32_t AndCondition(EmitterState& state, uint32_t lhs, uint32_t rhs) {
	return Binary(state, spv::OpLogicalAnd, TypeBool(state), lhs, rhs);
}

uint32_t EmitDsMaskedLaneRead(EmitterState& state, uint32_t source, uint32_t target,
                              uint32_t exec) {
	if (state.lane_count == 2) {
		target = Binary(state, spv::OpBitwiseAnd, TypeU32(state), target, ConstantU32(state, 31));
	}
	const auto shuffled = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpGroupNonUniformShuffle, TypeU32(state), shuffled,
	                          ConstantU32(state, spv::ScopeSubgroup), source, target);
	const auto source_exec = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpGroupNonUniformShuffle, TypeBool(state), source_exec,
	                          ConstantU32(state, spv::ScopeSubgroup), exec, target);
	const auto source_active =
	    AndCondition(state, source_exec, EmitSubgroupLaneActiveBool(state, target));
	return Select(state, TypeU32(state), source_active, shuffled, ConstantU32(state, 0));
}

struct BufferAddress {
	uint32_t offset;
	uint32_t byte;
};

BufferAddress CalculateBufferAddress(EmitterState& state, uint32_t index, uint32_t offset,
                                     uint32_t soffset, uint32_t immediate, uint32_t stride,
                                     uint32_t swizzle, uint32_t index_stride) {
	const auto zero = ConstantU32(state, 0);
	const auto one  = ConstantU32(state, 1);
	const auto add = [&](uint32_t lhs, uint32_t rhs) {
		return lhs == zero ? rhs : rhs == zero ? lhs
		                                      : Binary(state, spv::OpIAdd, TypeU32(state), lhs, rhs);
	};
	const auto mul = [&](uint32_t lhs, uint32_t rhs) {
		return lhs == zero || rhs == zero ? zero
		       : lhs == one              ? rhs
		       : rhs == one              ? lhs
		                                 : Binary(state, spv::OpIMul, TypeU32(state), lhs, rhs);
	};
	if (immediate != 0u) {
		offset = add(offset, ConstantU32(state, immediate));
	}
	auto address = add(mul(index, stride), offset);
	if (swizzle != 0u) {
		const auto index_shift =
		    Binary(state, spv::OpIAdd, TypeU32(state), index_stride, ConstantU32(state, 3));
		const auto indices = Binary(state, spv::OpShiftLeftLogical, TypeU32(state),
		                            ConstantU32(state, 1), index_shift);
		const auto index_msb =
		    Binary(state, spv::OpShiftRightLogical, TypeU32(state), index, index_shift);
		const auto index_lsb =
		    Binary(state, spv::OpBitwiseAnd, TypeU32(state), index,
		           Binary(state, spv::OpISub, TypeU32(state), indices, ConstantU32(state, 1)));
		const auto offset_msb =
		    Binary(state, spv::OpBitwiseAnd, TypeU32(state), offset, ConstantU32(state, ~3u));
		const auto offset_lsb =
		    Binary(state, spv::OpBitwiseAnd, TypeU32(state), offset, ConstantU32(state, 3u));
		const auto msb = mul(add(mul(index_msb, stride), offset_msb), indices);
		const auto lsb = add(Binary(state, spv::OpShiftLeftLogical, TypeU32(state), index_lsb,
		                            ConstantU32(state, 2u)), offset_lsb);
		address = Select(state, TypeU32(state), swizzle, add(msb, lsb), address);
	}
	return {offset, add(address, soffset)};
}

uint32_t BufferLane(EmitterState& state) {
	return Binary(state, spv::OpBitwiseAnd, TypeU32(state), EmitSubgroupLocalInvocationId(state),
	              ConstantU32(state, 63));
}

uint32_t BufferByteAddress(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem) {
	auto&      state  = ctx.state;
	const auto packed = StorageBufferPackedStride(state, mem);
	const auto stride = packed & 0x3fffu;
	auto       index  = ctx.Arg(inst, 1);
	if ((packed & (1u << 20u)) != 0u) {
		index = Binary(state, spv::OpIAdd, TypeU32(state), index, BufferLane(state));
	}
	const bool swizzle = stride != 0u && (packed & (1u << 14u)) != 0u;
	return CalculateBufferAddress(state, index, ctx.Arg(inst, 2), ctx.Arg(inst, 3), mem.offset,
	                              ConstantU32(state, stride),
	                              swizzle ? ConstantBool(state, true) : 0u,
	                              ConstantU32(state, (packed >> 16u) & 3u))
	    .byte;
}

uint32_t AddU64Low(EmitterState& state, uint32_t low, uint32_t high, uint32_t add_low,
                   uint32_t add_high, uint32_t& out_high) {
	const auto result = Binary(state, spv::OpIAdd, TypeU32(state), low, add_low);
	const auto carry  = Binary(state, spv::OpULessThan, TypeBool(state), result, low);
	out_high =
	    Binary(state, spv::OpIAdd, TypeU32(state),
	           Binary(state, spv::OpIAdd, TypeU32(state), high, add_high),
	           Select(state, TypeU32(state), carry, ConstantU32(state, 1), ConstantU32(state, 0)));
	return result;
}

uint32_t AddAddressOffset(EmitterState& state, const IR::MemoryInfo& mem, uint32_t low,
                          uint32_t& high) {
	const auto immediate = static_cast<int32_t>(mem.offset);
	if (immediate == 0) return low;
	const auto immediate_low  = ConstantU32(state, static_cast<uint32_t>(immediate));
	const auto immediate_high = ConstantU32(state, immediate < 0 ? UINT32_MAX : 0u);
	return AddU64Low(state, low, high, immediate_low, immediate_high, high);
}

uint32_t ScratchByteAddress(ValueEmitContext& ctx, const IR::MemoryInfo& mem, uint32_t low,
                            uint32_t high) {
	auto& state = ctx.state;
	low = AddAddressOffset(state, mem, low, high);
	const auto valid = Binary(state, spv::OpIEqual, TypeBool(state), high, ConstantU32(state, 0));
	return Select(state, TypeU32(state), valid, low, ConstantU32(state, UINT32_MAX));
}

uint32_t GuestAddress(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem) {
	auto& state = ctx.state;
	auto  low   = ctx.Arg(inst, 1);
	if (mem.kind == IR::ResourceKind::ScalarAddress) {
		low = Binary(state, spv::OpBitwiseAnd, TypeU32(state), low, ConstantU32(state, ~3u));
	}
	uint32_t address = 0;
	if (mem.address_is_full) {
		address = PackU64(state, low, ctx.Arg(inst, 2));
	} else {
		const auto* handle = inst.Arg(0).Resolve().TryInstruction();
		if (handle == nullptr || handle->GetOpcode() != IR::ValueOpcode::GetAddressResource ||
		    handle->NumArgs() != 2) {
			ctx.Fail(inst, "has no address base pair");
			return ConstantU64(state, 0);
		}
		auto base_low = ctx.Arg(*handle, 0);
		if (mem.kind == IR::ResourceKind::ScalarAddress) {
			base_low = Binary(state, spv::OpBitwiseAnd, TypeU32(state), base_low,
			                  ConstantU32(state, ~3u));
		}
		const auto base = PackU64(state, base_low, ctx.Arg(*handle, 1));
		address         = Binary(state, spv::OpIAdd, TypeU64(state), base,
		                         Unary(state, spv::OpUConvert, TypeU64(state), low));
	}
	auto immediate = static_cast<int32_t>(mem.offset);
	if (mem.kind == IR::ResourceKind::ScalarAddress) {
		immediate = static_cast<int32_t>(static_cast<uint32_t>(immediate) & ~3u);
	}
	return immediate == 0
	           ? address
	           : Binary(state, spv::OpIAdd, TypeU64(state), address,
	                    ConstantU64(state, static_cast<uint64_t>(static_cast<int64_t>(immediate))));
}

uint32_t FaultElementPointer(EmitterState& state, uint32_t index) {
	const auto pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, TypeStorageBufferElementPointer(state), pointer,
	                          state.fault_buffer_variable, ConstantU32(state, 0), index);
	return pointer;
}

// The BufferCache caching page of a guest address: the index of its BDA page table entry and of
// its bits in the fault buffer.
uint32_t BdaPageIndex(EmitterState& state, uint32_t address) {
	const auto type     = TypeU64(state);
	const auto extended = Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), address,
	                             ConstantU64(state, LibKernel::Memory::kExtendedMemoryBase));
	const auto packed   = Select(state, type, extended,
	                             Binary(state, spv::OpISub, type, address,
	                                    ConstantU64(state,
	                                        LibKernel::Memory::kExtendedMemoryBase - LOWER_ADDRESS_SIZE)),
	                             address);
	const auto page64   = Binary(state, spv::OpShiftRightLogical, type, packed,
	                             ConstantU64(state, BufferCache::CACHING_PAGEBITS));
	return Unary(state, spv::OpUConvert, TypeU32(state), page64);
}

// Sets the page's bit in the write bitmap, so the host learns which pages V#-table stores wrote.
// Most stores find the bit set already; only the first store to a page pays for the atomic.
void RecordBdaWrite(EmitterState& state, uint32_t page) {
	static_assert(BufferCache::WRITE_BITMAP_OFFSET % sizeof(uint32_t) == 0 &&
	              BufferCache::WRITE_BITMAP_OFFSET / sizeof(uint32_t) <= UINT32_MAX);
	const auto word = Binary(
	    state, spv::OpIAdd, TypeU32(state),
	    Binary(state, spv::OpShiftRightLogical, TypeU32(state), page, ConstantU32(state, 5)),
	    ConstantU32(state,
	                static_cast<uint32_t>(BufferCache::WRITE_BITMAP_OFFSET / sizeof(uint32_t))));
	const auto bit =
	    Binary(state, spv::OpShiftLeftLogical, TypeU32(state), ConstantU32(state, 1),
	           Binary(state, spv::OpBitwiseAnd, TypeU32(state), page, ConstantU32(state, 31)));
	const auto pointer = FaultElementPointer(state, word);
	const auto scope   = ConstantU32(state, spv::ScopeDevice);
	const auto relaxed = ConstantU32(state, spv::MemorySemanticsMaskNone);
	const auto value   = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAtomicLoad, TypeU32(state), value, pointer, scope, relaxed);
	const auto missing =
	    Binary(state, spv::OpIEqual, TypeBool(state),
	           Binary(state, spv::OpBitwiseAnd, TypeU32(state), value, bit), ConstantU32(state, 0));
	EmitIfCondition(state, missing, [&]() {
		state.builder.AddFunction(spv::OpAtomicOr, TypeU32(state), state.builder.AllocateId(),
		                          pointer, scope, relaxed, bit);
	});
}

void RecordBdaFault(EmitterState& state, uint32_t page) {
	const auto word =
	    Binary(state, spv::OpShiftRightLogical, TypeU32(state), page, ConstantU32(state, 5));
	const auto bit =
	    Binary(state, spv::OpShiftLeftLogical, TypeU32(state), ConstantU32(state, 1),
	           Binary(state, spv::OpBitwiseAnd, TypeU32(state), page, ConstantU32(state, 31)));
	// One atomic OR: lanes faulting on pages of the same bitmap word keep each other's bits.
	state.builder.AddFunction(spv::OpAtomicOr, TypeU32(state), state.builder.AllocateId(),
	                          FaultElementPointer(state, word),
	                          ConstantU32(state, spv::ScopeDevice),
	                          ConstantU32(state, spv::MemorySemanticsMaskNone), bit);
	// Dirty flag for FaultManager's gate pass: one word past both bitmaps. Every bitmap store is
	// followed by a plain store of 1 here, so "dirty == 0" implies no bit was set since the last
	// parser clear.
	static_assert(BufferCache::FAULT_DIRTY_WORD <= UINT32_MAX);
	const auto dirty_pointer = FaultElementPointer(
	    state, ConstantU32(state, static_cast<uint32_t>(BufferCache::FAULT_DIRTY_WORD)));
	state.builder.AddFunction(spv::OpStore, dirty_pointer, ConstantU32(state, 1u));
}

uint32_t LoadBdaDword(ValueEmitContext& ctx, uint32_t address, bool coherent = false) {
	auto&      state   = ctx.state;
	const auto bda     = GetBdaPointer(state, address);
	const auto present =
	    Binary(state, spv::OpINotEqual, TypeBool(state), bda, ConstantU64(state, 0));
	// A page that no buffer backs yet reads as zero, except in BVH traversal shaders: there it
	// reads as all ones, the absent-node link bvh_intersect returns, because guest list walks end
	// on negative links and would advance over zero entries forever.
	const auto missing = ConstantU32(state, state.program.info.bvh ? ~0u : 0u);
	return EmitValueOrDefaultIfCondition(state, present, TypeU32(state), missing, [&]() {
		auto pointer = state.builder.AllocateId();
		if (coherent) {
			const auto block = state.builder.DecoratedType(
			    spv::OpTypeStruct, {{spv::OpMemberDecorate, {0, spv::DecorationOffset, 0}},
			                        {spv::OpMemberDecorate, {0, spv::DecorationCoherent}},
			                        {spv::OpDecorate, {spv::DecorationBlock}}}, TypeU32(state));
			state.builder.AddFunction(
			    spv::OpConvertUToPtr, TypePointer(state, spv::StorageClassPhysicalStorageBuffer, block),
			    pointer, bda);
			const auto base = pointer;
			pointer = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpAccessChain, TypePhysicalU32Pointer(state), pointer,
			                          base, ConstantU32(state, 0));
		} else {
			state.builder.AddFunction(spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), pointer,
			                          bda);
		}
		const auto         value     = state.builder.AllocateId();
		constexpr uint32_t alignment = sizeof(uint32_t);
		state.builder.AddFunction(spv::OpLoad, TypeU32(state), value, pointer,
		                          spv::MemoryAccessAlignedMask |
		                              (coherent ? spv::MemoryAccessVolatileMask : spv::MemoryAccessMaskNone),
		                          alignment);
		return value;
	});
}

uint32_t LoadBda(ValueEmitContext& ctx, uint32_t address, uint32_t active, uint32_t bits,
                 bool coherent = false) {
	auto& state = ctx.state;
	return EmitValueOrZeroIfCondition(state, active, [&]() {
		const auto aligned = Binary(state, spv::OpBitwiseAnd, TypeU64(state), address,
		                            ConstantU64(state, ~uint64_t {3}));
		const auto first   = LoadBdaDword(ctx, aligned, coherent);
		const auto byte =
		    Binary(state, spv::OpBitwiseAnd, TypeU32(state),
		           Unary(state, spv::OpUConvert, TypeU32(state), address), ConstantU32(state, 3));
		const auto crosses =
		    bits == 8u ? ConstantBool(state, false)
		               : Binary(state, bits == 16u ? spv::OpUGreaterThan : spv::OpINotEqual,
		                        TypeBool(state), byte, ConstantU32(state, bits == 16u ? 2u : 0u));
		const auto second = EmitValueOrZeroIfCondition(state, crosses, [&]() {
			return LoadBdaDword(ctx, Binary(state, spv::OpIAdd, TypeU64(state), aligned,
			                                ConstantU64(state, sizeof(uint32_t))), coherent);
		});
		const auto shift =
		    Binary(state, spv::OpShiftLeftLogical, TypeU32(state), byte, ConstantU32(state, 3));
		const auto upper_shift =
		    Binary(state, spv::OpShiftLeftLogical, TypeU32(state),
		           Binary(state, spv::OpBitwiseAnd, TypeU32(state),
		                  Binary(state, spv::OpISub, TypeU32(state), ConstantU32(state, 4), byte),
		                  ConstantU32(state, 3)),
		           ConstantU32(state, 3));
		const auto merged =
		    Binary(state, spv::OpBitwiseOr, TypeU32(state),
		           Binary(state, spv::OpShiftRightLogical, TypeU32(state), first, shift),
		           Binary(state, spv::OpShiftLeftLogical, TypeU32(state), second, upper_shift));
		return bits == 32u ? merged
		                   : Binary(state, spv::OpBitwiseAnd, TypeU32(state), merged,
		                            ConstantU32(state, bits == 8u ? 0xffu : 0xffffu));
	});
}

// Experiment BdaLoadGroups (key bit 8192). A guest load of several DWORDs through an address
// (FLAT, GLOBAL, S_LOAD) is one LoadAddressU32 per DWORD, and each looks up its page and loads in
// branches of its own, one memory latency after another: the vertex shaders of the most drawn
// shadow pipelines had 32 of them in a row. Consecutive loads of consecutive DWORDs with the same
// address operands form a group, loaded at its first load: when the group (with the DWORD after
// it, for an unaligned address) is in one page, one lookup serves it and its loads issue
// together; otherwise each DWORD loads as before. Faults and values are the same either way.

// Loads whose own emission is LoadBdaDword (scalar) or LoadBda (vector), non-coherent.
bool BdaGroupable(const ValueEmitContext& ctx, const IR::Inst& inst) {
	if (inst.GetOpcode() != IR::ValueOpcode::LoadAddressU32) return false;
	const auto& mem = ctx.Memory(inst);
	if (ShaderBdaGroupCoalesce() && (ctx.state.program.info.bvh || mem.data_bits != 32u ||
	    mem.data_dwords != 1u || mem.formatted || mem.typed)) return false;
	return !mem.planning_only && !mem.coherent &&
	       (mem.kind == IR::ResourceKind::ScalarAddress || mem.kind == IR::ResourceKind::Flat ||
	        mem.kind == IR::ResourceKind::Global);
}

// The address offset GuestAddress() adds for the load.
int64_t BdaImmediate(const IR::MemoryInfo& mem) {
	auto immediate = mem.offset;
	if (mem.kind == IR::ResourceKind::ScalarAddress) immediate &= ~3u;
	return static_cast<int64_t>(static_cast<int32_t>(immediate));
}

// Whether `next` loads the DWORD after `previous`'s with the same address operands.
bool BdaGroupContinues(const ValueEmitContext& ctx, const IR::Inst& previous, const IR::Inst& next,
                       bool coalesce) {
	const auto& a = ctx.Memory(previous);
	const auto& b = ctx.Memory(next);
	if (a.kind != b.kind || a.address_is_full != b.address_is_full ||
	    previous.NumArgs() != next.NumArgs() || BdaImmediate(b) != BdaImmediate(a) + 4) {
		return false;
	}
	if (coalesce) {
		const auto pc = previous.Flags<IR::MemoryFlags>().pc;
		const auto next_pc = next.Flags<IR::MemoryFlags>().pc;
		if (next_pc == pc) {
			if (a.component_count != b.component_count || b.component_index != a.component_index + 1u) return false;
		} else if (uint64_t(pc) + 2u * sizeof(uint32_t) != next_pc ||
		           a.component_index + 1u != a.component_count || b.component_index != 0u) {
			return false;
		}
	}
	for (size_t arg = 0; arg < previous.NumArgs(); arg++) {
		const auto lhs = previous.Arg(arg).Resolve();
		const auto rhs = next.Arg(arg).Resolve();
		if (lhs == rhs) continue;
		if (!coalesce || arg != 0) return false;
		const auto* left = lhs.TryInstruction();
		const auto* right = rhs.TryInstruction();
		if (left == nullptr || right == nullptr || left->GetOpcode() != IR::ValueOpcode::GetAddressResource ||
		    right->GetOpcode() != IR::ValueOpcode::GetAddressResource || left->NumArgs() != 2u || right->NumArgs() != 2u ||
		    left->Arg(0).Resolve() != right->Arg(0).Resolve() || left->Arg(1).Resolve() != right->Arg(1).Resolve()) {
			return false;
		}
	}
	return true;
}

bool BdaGroupTransparent(IR::ValueOpcode op) {
	switch (op) {
		case IR::ValueOpcode::SelectU32:
		case IR::ValueOpcode::GetAddressResource:
		case IR::ValueOpcode::BitwiseAnd32:
		case IR::ValueOpcode::IAdd32: return true;
		default: return false;
	}
}

const std::unordered_map<const IR::Inst*, std::vector<const IR::Inst*>>&
BdaLoadGroups(ValueEmitContext& ctx) {
	auto& state = ctx.state;
	const bool coalesce = ShaderBdaGroupCoalesce();
	if (coalesce) {
		if (ctx.bda_scanned_block == state.current_block) return state.bda_load_groups;
		ctx.bda_scanned_block = state.current_block;
		state.bda_load_groups.clear();
	} else {
		if (state.bda_load_groups_built) return state.bda_load_groups;
		state.bda_load_groups_built = true;
	}
	constexpr size_t MaxGroup = 16;
	static const bool debug = std::getenv("KYTY_DBG_BDA_GROUPS") != nullptr;
	size_t            loads = 0;
	const auto scan = [&](const IR::Block* block) {
		std::vector<const IR::Inst*> group;
		const auto close = [&]() {
			if (group.size() >= 2) {
				loads += group.size();
				const auto* first = group.front();
				state.bda_load_groups.emplace(first, std::move(group));
			}
			group.clear();
		};
		for (const auto& inst: *block) {
			if (coalesce && ctx.bda_exec_boundaries.contains(&inst)) close();
			if (!BdaGroupable(ctx, inst)) {
				if (!coalesce || !BdaGroupTransparent(inst.GetOpcode())) close();
				continue;
			}
			if (group.size() == MaxGroup || (!group.empty() && !BdaGroupContinues(ctx, *group.back(), inst, coalesce))) {
				close();
			}
			group.push_back(&inst);
		}
		close();
	};
	if (coalesce) {
		scan(state.current_block);
	} else {
		for (const auto* block: state.program.blocks) scan(block);
	}
	if (debug && !state.bda_load_groups.empty()) {
		std::printf("NHL27BDAGROUP: hash=0x%016llx stage=%u groups=%zu loads=%zu\n",
		            static_cast<unsigned long long>(state.program.shader_hash),
		            static_cast<unsigned>(state.program.stage), state.bda_load_groups.size(), loads);
		std::fflush(stdout);
	}
	return state.bda_load_groups;
}

uint32_t LoadPhysicalDwords(EmitterState& state, uint32_t address, uint32_t components = 1u) {
	const auto pointer = state.builder.AllocateId();
	const auto type    = TypeU32Composite(state, components);
	state.builder.AddFunction(spv::OpConvertUToPtr,
	                          TypePointer(state, spv::StorageClassPhysicalStorageBuffer, type), pointer, address);
	const auto         value     = state.builder.AllocateId();
	constexpr uint32_t alignment = sizeof(uint32_t);
	state.builder.AddFunction(spv::OpLoad, type, value, pointer,
	                          spv::MemoryAccessAlignedMask, alignment);
	return value;
}

void ExtractDwords(EmitterState& state, uint32_t composite, uint32_t count,
                   std::vector<uint32_t>& values) {
	for (uint32_t index = 0; index < count; ++index) {
		const auto word = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), word, composite, index);
		values.push_back(word);
	}
}

// "if (condition) values = then(); else values = otherwise();" with a phi per value; without
// `otherwise` the values are 0 where the condition is false.
template <typename Then, typename Otherwise>
std::vector<uint32_t> EmitValuesIfElse(EmitterState& state, uint32_t condition, size_t count,
                                       Then&& then_values, Otherwise&& otherwise_values, uint32_t type = 0) {
	const auto then_label  = state.builder.AllocateId();
	const auto else_label  = state.builder.AllocateId();
	const auto merge_label = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpSelectionMerge, merge_label, spv::SelectionControlMaskNone);
	state.builder.AddFunction(spv::OpBranchConditional, condition, then_label, else_label);
	EmitLabel(state, then_label);
	const auto then_result = then_values();
	const auto then_exit   = state.current_label;
	state.builder.AddFunction(spv::OpBranch, merge_label);
	EmitLabel(state, else_label);
	const auto else_result = otherwise_values();
	const auto else_exit   = state.current_label;
	state.builder.AddFunction(spv::OpBranch, merge_label);
	EmitLabel(state, merge_label);
	std::vector<uint32_t> result(count);
	for (size_t index = 0; index < count; index++) {
		result[index] = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpPhi, type != 0 ? type : TypeU32(state), result[index], then_result[index],
		                          then_exit, else_result[index], else_exit);
	}
	return result;
}

template <typename Then>
std::vector<uint32_t> EmitValuesOrZerosIfCondition(EmitterState& state, uint32_t condition,
                                                   size_t count, Then&& then_values) {
	return EmitValuesIfElse(state, condition, count, std::forward<Then>(then_values), [&]() {
		return std::vector<uint32_t>(count, ConstantU32(state, 0));
	});
}

// Experiment BdaTwoLookups: a scalar load group (S_LOAD_DWORDX2..X16 through a pointer) that crosses
// into the next caching page looks up its first and its last page, and each DWORD reads at the host
// address of its own page (a missing page's DWORDs read 0; its fault is recorded). Looking up each
// DWORD by itself made the crossing branch of every group the larger one: most of the page lookups of
// NHL 27's heavy pixel shaders (268 lookups for 35 groups in 9eaaf80c).
std::vector<uint32_t> LoadCrossingScalarGroup(EmitterState& state, uint32_t address, uint32_t count) {
	const auto u64     = TypeU64(state);
	const auto u32     = TypeU32(state);
	const auto boolean = TypeBool(state);
	const auto bits    = ConstantU64(state, BufferCache::CACHING_PAGEBITS);
	// DWORDs before the next page.
	const auto next_page = Binary(state, spv::OpShiftLeftLogical, u64,
	                              Binary(state, spv::OpIAdd, u64, Binary(state, spv::OpShiftRightLogical, u64, address, bits),
	                                     ConstantU64(state, 1)),
	                              bits);
	const auto split = Unary(state, spv::OpUConvert, u32,
	                         Binary(state, spv::OpShiftRightLogical, u64, Binary(state, spv::OpISub, u64, next_page, address),
	                                ConstantU64(state, 2)));
	const auto last        = Binary(state, spv::OpIAdd, u64, address, ConstantU64(state, 4u * (count - 1u)));
	const auto first_bda   = GetBdaPointer(state, address);
	const auto last_bda    = GetBdaPointer(state, last);
	const auto first_found = Binary(state, spv::OpINotEqual, boolean, first_bda, ConstantU64(state, 0));
	const auto last_found  = Binary(state, spv::OpINotEqual, boolean, last_bda, ConstantU64(state, 0));
	std::vector<uint32_t> values;
	for (uint32_t index = 0; index < count; index++) {
		const auto on_first = Binary(state, spv::OpULessThan, boolean, ConstantU32(state, index), split);
		const auto host     = Select(state, u64, on_first,
		                             Binary(state, spv::OpIAdd, u64, first_bda, ConstantU64(state, 4u * index)),
		                             Binary(state, spv::OpISub, u64, last_bda, ConstantU64(state, 4u * (count - 1u - index))));
		// Not an OpSelect on booleans.
		const auto found = Binary(state, spv::OpLogicalOr, boolean, Binary(state, spv::OpLogicalAnd, boolean, on_first, first_found),
		                          Binary(state, spv::OpLogicalAnd, boolean, Unary(state, spv::OpLogicalNot, boolean, on_first),
		                                 last_found));
		values.push_back(EmitValueOrZeroIfCondition(state, found, [&]() { return LoadPhysicalDwords(state, host); }));
	}
	return values;
}

std::vector<uint32_t> MergeUnalignedVectorDwords(EmitterState& state, uint32_t count,
                                                 uint32_t byte, uint32_t crosses,
                                                 const std::vector<uint32_t>& dwords) {
	const auto u32   = TypeU32(state);
	const auto shift = Binary(state, spv::OpShiftLeftLogical, u32, byte, ConstantU32(state, 3));
	const auto upper_shift = Binary(
	    state, spv::OpShiftLeftLogical, u32,
	    Binary(state, spv::OpBitwiseAnd, u32,
	           Binary(state, spv::OpISub, u32, ConstantU32(state, 4), byte),
	           ConstantU32(state, 3)),
	    ConstantU32(state, 3));
	std::vector<uint32_t> values;
	values.reserve(count);
	for (uint32_t index = 0; index < count; index++) {
		const auto second = crosses != 0u
		                        ? Select(state, u32, crosses, dwords[index + 1], ConstantU32(state, 0))
		                        : dwords[index + 1];
		values.push_back(Binary(
		    state, spv::OpBitwiseOr, u32,
		    Binary(state, spv::OpShiftRightLogical, u32, dwords[index], shift),
		    Binary(state, spv::OpShiftLeftLogical, u32, second, upper_shift)));
	}
	return values;
}

// Two-lookup page-crossing path for vector FLAT/GLOBAL BDA groups (count <= 16 spans at most 2
// 16 KB caching pages). Replaces up to 16 per-dword LoadBda calls with 2 GetBdaPointer lookups.
// Requires exact page-end check (last = address + 4*count - 1), guaranteeing next_page is accessed.
std::vector<uint32_t> LoadCrossingVectorGroup(EmitterState& state, uint32_t address, uint32_t count) {
	const auto u64     = TypeU64(state);
	const auto u32     = TypeU32(state);
	const auto boolean = TypeBool(state);
	const auto bits    = ConstantU64(state, BufferCache::CACHING_PAGEBITS);
	const auto aligned = Binary(state, spv::OpBitwiseAnd, u64, address, ConstantU64(state, ~uint64_t {3}));
	const auto byte    = Binary(state, spv::OpBitwiseAnd, u32,
	                            Unary(state, spv::OpUConvert, u32, address), ConstantU32(state, 3));
	const auto crosses = Binary(state, spv::OpINotEqual, boolean, byte, ConstantU32(state, 0));
	const auto next_page = Binary(state, spv::OpShiftLeftLogical, u64,
	                              Binary(state, spv::OpIAdd, u64,
	                                     Binary(state, spv::OpShiftRightLogical, u64, aligned, bits),
	                                     ConstantU64(state, 1)),
	                              bits);
	const auto split = Unary(state, spv::OpUConvert, u32,
	                         Binary(state, spv::OpShiftRightLogical, u64,
	                                Binary(state, spv::OpISub, u64, next_page, aligned),
	                                ConstantU64(state, 2)));
	const auto first_bda   = GetBdaPointer(state, aligned);
	const auto last_bda    = GetBdaPointer(state, next_page);
	const auto first_found = Binary(state, spv::OpINotEqual, boolean, first_bda, ConstantU64(state, 0));
	const auto last_found  = Binary(state, spv::OpINotEqual, boolean, last_bda, ConstantU64(state, 0));
	std::vector<uint32_t> dwords;
	dwords.reserve(count + 1u);
	for (uint32_t index = 0; index < count; index++) {
		const auto on_first = Binary(state, spv::OpULessThan, boolean, ConstantU32(state, index), split);
		const auto second_offset = Binary(
		    state, spv::OpShiftLeftLogical, u64,
		    Unary(state, spv::OpUConvert, u64,
		          Binary(state, spv::OpISub, u32, ConstantU32(state, index), split)),
		    ConstantU64(state, 2));
		const auto host = Select(state, u64, on_first,
		                         Binary(state, spv::OpIAdd, u64, first_bda, ConstantU64(state, 4u * index)),
		                         Binary(state, spv::OpIAdd, u64, last_bda, second_offset));
		const auto found = Binary(state, spv::OpLogicalOr, boolean,
		                          Binary(state, spv::OpLogicalAnd, boolean, on_first, first_found),
		                          Binary(state, spv::OpLogicalAnd, boolean,
		                                 Unary(state, spv::OpLogicalNot, boolean, on_first), last_found));
		dwords.push_back(EmitValueOrZeroIfCondition(state, found, [&]() { return LoadPhysicalDwords(state, host); }));
	}
	// Trailing aligned DWORD when unaligned: !same_page with last = address + 4*count - 1 guarantees
	// aligned + 4*count == (last & ~3) >= next_page, so index == count always lives on the second page.
	const auto extra_cond = Binary(state, spv::OpLogicalAnd, boolean, crosses, last_found);
	dwords.push_back(EmitValueOrZeroIfCondition(state, extra_cond, [&]() {
		const auto extra_offset = Binary(
		    state, spv::OpShiftLeftLogical, u64,
		    Unary(state, spv::OpUConvert, u64,
		          Binary(state, spv::OpISub, u32, ConstantU32(state, count), split)),
		    ConstantU64(state, 2));
		return LoadPhysicalDwords(state, Binary(state, spv::OpIAdd, u64, last_bda, extra_offset));
	}));
	return MergeUnalignedVectorDwords(state, count, byte, crosses, dwords);
}

std::vector<uint32_t> LoadCrossingGroup(ValueEmitContext& ctx, uint32_t address, bool scalar, uint32_t count) {
	auto& state = ctx.state;
	if (scalar && ShaderBdaTwoLookups()) return LoadCrossingScalarGroup(state, address, count);
	if (!scalar && ShaderBdaTwoLookups() &&
	    (ShaderBdaGroupWideLoads() || ShaderBdaGroupHelpers()) && !state.program.info.bvh) {
		return LoadCrossingVectorGroup(state, address, count);
	}
	std::vector<uint32_t> values;
	for (uint32_t index = 0; index < count; ++index) {
		const auto component = index == 0 ? address : Binary(state, spv::OpIAdd, TypeU64(state), address,
		                                                      ConstantU64(state, 4u * index));
		values.push_back(scalar ? LoadBdaDword(ctx, component)
		                        : LoadBda(ctx, component, ConstantBool(state, true), 32u));
	}
	return values;
}

uint32_t BdaGroupResultType(EmitterState& state, uint32_t count) {
	if (count <= 4u) return TypeU32Composite(state, count);
	return state.builder.Type(spv::OpTypeArray, TypeU32(state), ConstantU32(state, count));
}

std::vector<uint32_t> CallBdaCrossingFunction(EmitterState& state, uint32_t address, bool scalar, uint32_t count) {
	if (scalar && count > 4u) {
		// Chunk into <=4-dword v4uint/v2uint calls so results return in registers without spilling
		// an OpTypeArray to local memory.
		std::vector<uint32_t> values;
		values.reserve(count);
		for (uint32_t base = 0; base < count;) {
			const uint32_t chunk = std::min(4u, count - base);
			const auto     addr  = base == 0u ? address
			                                  : Binary(state, spv::OpIAdd, TypeU64(state), address,
			                                           ConstantU64(state, 4u * base));
			auto& function = state.bda_crossing_functions[{true, chunk}];
			if (function == 0) function = state.builder.AllocateId();
			const auto result = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpFunctionCall, BdaGroupResultType(state, chunk), result, function, addr);
			if (chunk == 1u) {
				values.push_back(result);
			} else {
				ExtractDwords(state, result, chunk, values);
			}
			base += chunk;
		}
		return values;
	}
	auto& function = state.bda_crossing_functions[{scalar, count}];
	if (function == 0) function = state.builder.AllocateId();
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpFunctionCall, BdaGroupResultType(state, count), result, function, address);
	std::vector<uint32_t> values;
	if (count == 1u) {
		values.push_back(result);
	} else {
		ExtractDwords(state, result, count, values);
	}
	return values;
}

std::vector<uint32_t> LoadBdaGroup(ValueEmitContext& ctx, const std::vector<const IR::Inst*>& group) {
	auto&       state   = ctx.state;
	const auto& leader  = *group.front();
	const auto& mem     = ctx.Memory(leader);
	const bool  scalar  = mem.kind == IR::ResourceKind::ScalarAddress;
	const auto  count   = static_cast<uint32_t>(group.size());
	const bool  helpers = ShaderBdaGroupHelpers() && !state.program.info.bvh;
	const bool  wide    = (ShaderBdaGroupWideLoads() || helpers) && !state.program.info.bvh;
	const auto  u64     = TypeU64(state);
	const auto  address = GuestAddress(ctx, leader, mem);
	const auto  offset  = [&](uint32_t base, uint32_t bytes) {
		return bytes == 0 ? base : Binary(state, spv::OpIAdd, u64, base, ConstantU64(state, bytes));
	};
	const auto load = [&]() {
		// Scalar addresses are DWORD aligned already; a vector one may need the DWORD after the group.
		const auto aligned =
		    scalar ? address
		           : Binary(state, spv::OpBitwiseAnd, u64, address, ConstantU64(state, ~uint64_t {3}));
		const auto last      = wide && !scalar ? offset(address, 4u * count - 1u)
		                                       : offset(aligned, 4u * (scalar ? count - 1u : count));
		const auto same_page = Binary(state, spv::OpIEqual, TypeBool(state), BdaPageIndex(state, aligned),
		                              BdaPageIndex(state, last));
		return EmitValuesIfElse(
		    state, same_page, count,
		    [&]() {
			    const auto bda     = GetBdaPointer(state, aligned);
			    const auto present = Binary(state, spv::OpINotEqual, TypeBool(state), bda,
			                                ConstantU64(state, 0));
			    return EmitValuesOrZerosIfCondition(state, present, count, [&]() {
				    std::vector<uint32_t> dwords;
				    const auto words = count + (!wide && !scalar ? 1u : 0u);
				    uint32_t index = 0;
				    if (wide) {
					    // The whole span is in a present page, but its start may only be DWORD aligned.
					    for (; index + 4u <= words; index += 4u) {
						    const auto packed = LoadPhysicalDwords(state, offset(bda, 4u * index), 4u);
						    ExtractDwords(state, packed, 4u, dwords);
					    }
				    }
				    for (; index < words; ++index) {
					    dwords.push_back(LoadPhysicalDwords(state, offset(bda, 4u * index)));
				    }
				    if (scalar) return dwords;
				    // As LoadBda merges the two DWORDs an unaligned address spans.
				    const auto u32   = TypeU32(state);
				    const auto byte  = Binary(state, spv::OpBitwiseAnd, u32,
				                              Unary(state, spv::OpUConvert, u32, address),
				                              ConstantU32(state, 3));
				    const auto crosses =
				        Binary(state, spv::OpINotEqual, TypeBool(state), byte, ConstantU32(state, 0));
				    if (wide) {
					    // Aligned FLAT/GLOBAL loads (byte == 0) return dwords directly with zero shifts/ORs.
					    return EmitValuesIfElse(
					        state, crosses, count,
					        [&]() {
						        auto merged_dwords = dwords;
						        merged_dwords.push_back(LoadPhysicalDwords(state, offset(bda, 4u * count)));
						        return MergeUnalignedVectorDwords(state, count, byte, 0u, merged_dwords);
					        },
					        [&]() { return dwords; });
				    }
				    return MergeUnalignedVectorDwords(state, count, byte, crosses, dwords);
			    });
		    },
		    [&]() {
			    return helpers && scalar ? CallBdaCrossingFunction(state, address, true, count)
			                             : LoadCrossingGroup(ctx, address, scalar, count);
		    });
	};
	if (scalar) return load();
	return EmitValuesOrZerosIfCondition(state, ctx.Arg(leader, leader.NumArgs() - 1), count, load);
}

// The value of a grouped load, or 0 when it loads by itself.
uint32_t LoadGroupedBda(ValueEmitContext& ctx, const IR::Inst& inst) {
	if (!ShaderBdaLoadGroups() || ctx.state.lane_count != 1) return 0;
	if (const auto found = ctx.grouped_loads.find(&inst); found != ctx.grouped_loads.end()) {
		const auto [label, value] = found->second;
		ctx.grouped_loads.erase(found);
		if (label == ctx.state.current_label) return value;
		static const bool debug = std::getenv("KYTY_DBG_BDA_GROUPS") != nullptr;
		if (debug) {
			std::printf("NHL27BDAGROUP: hash=0x%016llx load emitted apart from its group\n",
			            static_cast<unsigned long long>(ctx.state.program.shader_hash));
		}
		return 0;
	}
	const auto& groups = BdaLoadGroups(ctx);
	const auto  group  = groups.find(&inst);
	if (group == groups.end()) return 0;
	const auto values = LoadBdaGroup(ctx, group->second);
	for (size_t index = 1; index < values.size(); index++) {
		ctx.grouped_loads.insert_or_assign(group->second[index],
		                                   std::pair {ctx.state.current_label, values[index]});
	}
	return values.front();
}

// Experiment MovRelArrays: an element of a register array's function-local variable.
uint32_t RegArrayElement(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state     = ctx.state;
	const auto array     = inst.Arg(0).Resolve();
	EXIT_IF(!array.IsImmediate());
	const auto found     = state.reg_array_variables.find(array.U32());
	EXIT_IF(found == state.reg_array_variables.end());
	const auto pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, TypeU32ElementPointer(state, spv::StorageClassFunction),
	                          pointer, found->second[state.lane_half], ctx.Def(inst.Arg(1)));
	return pointer;
}

uint32_t ByteAddress(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                     uint32_t prefix = 0) {
	if (mem.kind == IR::ResourceKind::Buffer) {
		const auto resource = ctx.state.program.info.buffers.at(mem.resource).descriptor_index;
		if (prefix == 0u) prefix = ctx.state.memory_byte_offsets[resource];
		const auto address = Binary(ctx.state, spv::OpIAdd, TypeU32(ctx.state),
		                            BufferByteAddress(ctx, inst, mem), prefix);
		// The host binding prefix must not wrap an out-of-range guest address into the buffer.
		return Select(ctx.state, TypeU32(ctx.state),
		              Binary(ctx.state, spv::OpUGreaterThanEqual, TypeBool(ctx.state), address, prefix),
		              address, ConstantU32(ctx.state, UINT32_MAX));
	}
	if (mem.kind == IR::ResourceKind::Lds && ctx.state.program.info.function_lds_lane_slots) {
		// Per-lane slots: drop the LaneId * 4 every access shares (see SpirvRequirements).
		uint32_t constant = 0;
		if (!MatchLaneSlotLdsAddress(inst.Arg(0), constant)) {
			EXIT("LDS lane slot address no longer matches\n");
		}
		return ConstantU32(ctx.state, (constant + mem.offset) & 0xffffu);
	}
	if (mem.kind == IR::ResourceKind::Lds || mem.kind == IR::ResourceKind::Gds) {
		if (mem.offset == 0u) {
			return ctx.Arg(inst, 0);
		}
		return Binary(ctx.state, spv::OpIAdd, TypeU32(ctx.state), ctx.Arg(inst, 0),
		              ConstantU32(ctx.state, mem.offset));
	}
	if (mem.kind != IR::ResourceKind::Scratch) {
		EXIT("physical address memory must use the BDA emitter\n");
	}
	return ScratchByteAddress(ctx, mem, ctx.Arg(inst, 1), ctx.Arg(inst, 2));
}

uint32_t DwordIndex(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                    uint32_t prefix = 0) {
	return Binary(ctx.state, spv::OpShiftRightLogical, TypeU32(ctx.state),
	              ByteAddress(ctx, inst, mem, prefix), ConstantU32(ctx.state, 2));
}

uint32_t LoadWordInBounds(ValueEmitContext& ctx, const MemoryResourceAccess& resource,
                          uint32_t index);

uint32_t LoadSubwordInBounds(ValueEmitContext& ctx, const MemoryResourceAccess& resource,
                             uint32_t address, uint32_t index, uint32_t bits);

// Experiment RobustLoads: storage-buffer reads out of range return zero on the device itself.
// Shaders that spill guest VGPRs (to LDS or scratch) keep their branches: unconditional loads made
// the one such NHL 27 pixel shader 16-27% slower (more live values), the others 8-23% faster.
bool RobustSpillEligible(const EmitterState& state, IR::ResourceKind kind) {
	const bool spills = state.program.info.function_lds || state.program.scratch_dwords != 0;
	return (kind == IR::ResourceKind::Buffer || kind == IR::ResourceKind::ScalarBuffer) &&
	       (!spills || (ShaderRobustSpillLoads() && state.program.stage != ShaderType::Pixel));
}

bool RobustLoad(const EmitterState& state, IR::ResourceKind kind) {
	return RobustSpillEligible(state, kind) && ShaderRobustWordLoads();
}

bool CanBypassBufferAccess(const EmitterState& state, const IR::MemoryInfo& mem) {
	if (mem.kind != IR::ResourceKind::Buffer) return true;
	const auto& buffer = state.program.info.buffers[mem.resource];
	if (buffer.indirect_root == mem.resource) return false;
	if (buffer.packed_stride == 0u &&
	    buffer.source < state.program.descriptor_sources.size() &&
	    state.program.descriptor_sources[buffer.source].indirect_descriptor) {
		return false;
	}
	return true;
}

template <typename Fn>
auto EmitBufferAccess(ValueEmitContext& ctx, const IR::Inst& inst, IR::MemoryInfo mem,
                      uint32_t components, Fn&& emit) {
	auto& state = ctx.state;
	constexpr bool has_result = !std::is_void_v<
	    std::invoke_result_t<Fn, const IR::MemoryInfo&, const MemoryResourceAccess&>>;
	const auto access = [&](uint32_t resource) {
		mem.resource = resource;
		if (mem.kind == IR::ResourceKind::Buffer) {
			const auto& buffer = state.program.info.buffers[resource];
			if (buffer.packed_stride == 0u &&
			    buffer.source < state.program.descriptor_sources.size() &&
			    state.program.descriptor_sources[buffer.source].indirect_descriptor) {
				// Empty candidates still carry the format/swizzle needed for OOB loads.
				return emit(mem, MemoryResourceAccess{});
			}
		}
		return emit(mem, PrepareMemoryResourceAccess(state, mem));
	};
	if (mem.kind != IR::ResourceKind::Buffer ||
	    state.program.info.buffers[mem.resource].indirect_root != mem.resource) {
		return access(mem.resource);
	}
	const auto root_resource = mem.resource;
	const auto& buffer = state.program.info.buffers[root_resource];
	const auto& handle = *inst.Arg(0).ResolveInstruction();
	const auto selected = ctx.Arg(handle, 0);
	const auto representative = SharedIndirectBufferResource(state, root_resource);
	const auto shared = representative != UINT32_MAX;
	const auto empty_root = shared && buffer.packed_stride == 0u;
	const auto selected_access = [&]() {
		if (shared) {
			const auto root_slot = buffer.descriptor_index;
			const auto child_slot = state.program.info.buffers[buffer.indirect_resources[1]].descriptor_index;
			auto slot = EmitAddU32(state, selected, ConstantU32(state, child_slot - 1u));
			if (!empty_root && child_slot != root_slot + 1u) {
				slot = Select(state, TypeU32(state),
				    Binary(state, spv::OpIEqual, TypeBool(state), selected, ConstantU32(state, 0u)),
				    ConstantU32(state, root_slot), slot);
			}
			mem.resource = representative;
			return emit(mem, PrepareMemoryResourceAccess(state, mem, slot));
		}
		return EmitIndexSwitch(state, selected, buffer.indirect_resources.size(),
		                       has_result ? TypeU32Composite(state, components) : 0u,
		                       [&](uint32_t item) { return access(buffer.indirect_resources[item]); });
	};
	if constexpr (!has_result) {
		if (!shared) return selected_access();
	}
	auto valid = Binary(state, spv::OpULessThan, TypeBool(state), selected,
	                          ConstantU32(state, buffer.indirect_resources.size()));
	if constexpr (has_result) {
		return EmitValueOrDefaultIfCondition(state, valid, TypeU32Composite(state, components),
		    ConstantU32CompositeZero(state, components), [&]() {
			    if (!empty_root) return selected_access();
			    return EmitValueOrDefaultIfCondition(state,
			        Binary(state, spv::OpINotEqual, TypeBool(state), selected, ConstantU32(state, 0u)),
			        TypeU32Composite(state, components), access(root_resource), selected_access);
		    });
	} else {
		if (empty_root) valid = AndCondition(state, valid,
		    Binary(state, spv::OpINotEqual, TypeBool(state), selected, ConstantU32(state, 0u)));
		EmitIfCondition(state, valid, selected_access);
	}
}

uint32_t BufferIndexInBounds(ValueEmitContext& ctx, const IR::Inst& inst,
                             const IR::MemoryInfo& mem, const MemoryResourceAccess& resource,
                             uint32_t payload_in_bounds) {
	if (mem.kind != IR::ResourceKind::Buffer) return payload_in_bounds;
	auto& state = ctx.state;
	const auto& buffer = state.program.info.buffers[mem.resource];
	const auto& sources = state.program.descriptor_sources;
	if (buffer.source >= sources.size() || !sources[buffer.source].indirect_descriptor ||
	    !sources[buffer.source].indirect_descriptor->indexed) return payload_in_bounds;
	const auto bytes = Binary(state, spv::OpIMul, TypeU32(state), resource.length,
	                          ConstantU32(state, resource.element_bits / 8u));
	const auto first_byte = mem.offset == 0u ? resource.byte_offset
	    : EmitAddU32(state, resource.byte_offset, ConstantU32(state, mem.offset));
	const auto available = Binary(state, spv::OpISub, TypeU32(state), bytes, first_byte);
	// Bound the original index before multiplying by the stride and adding the field offset.
	const auto last_record = Binary(state, spv::OpUDiv, TypeU32(state),
	    Binary(state, spv::OpISub, TypeU32(state), available, ConstantU32(state, 1u)),
	    ConstantU32(state, buffer.packed_stride & 0x3fffu));
	return AndCondition(state, payload_in_bounds,
	    AndCondition(state,
	        Binary(state, spv::OpUGreaterThan, TypeBool(state), bytes, first_byte),
	        Binary(state, spv::OpULessThanEqual, TypeBool(state), ctx.Arg(inst, 1), last_record)));
}

uint32_t LoadWordPrepared(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                          const MemoryResourceAccess& resource) {
	const auto index = DwordIndex(ctx, inst, mem, resource.byte_offset);
	if (RobustLoad(ctx.state, resource.kind)) {
		return LoadWordInBounds(ctx, resource, index);
	}
	return EmitValueOrZeroIfCondition(
	    ctx.state, EmitStorageElementInBounds(ctx.state, resource, index),
	    [&]() { return LoadWordInBounds(ctx, resource, index); });
}

uint32_t LoadWord(ValueEmitContext& ctx, const IR::Inst& inst, IR::MemoryInfo mem) {
	if (RobustLoad(ctx.state, mem.kind) && !ShaderRobustLoadsKeepExec() &&
	    CanBypassBufferAccess(ctx.state, mem)) {
		// Lanes outside EXEC load too; their result is discarded where the register is written.
		const auto resource = PrepareMemoryResourceAccess(ctx.state, mem);
		if (resource.object_pointer == 0u) return ConstantU32(ctx.state, 0u);
		return LoadWordPrepared(ctx, inst, mem, resource);
	}
	return EmitValueOrZeroIfCondition(ctx.state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		const auto resource = PrepareMemoryResourceAccess(ctx.state, mem);
		return LoadWordPrepared(ctx, inst, mem, resource);
	});
}

uint32_t LoadSubwordPrepared(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                             const MemoryResourceAccess& resource, uint32_t bits) {
	const auto address = ByteAddress(ctx, inst, mem, resource.byte_offset);
	const auto index = Binary(
	    ctx.state, spv::OpShiftRightLogical, TypeU32(ctx.state), address,
	    ConstantU32(ctx.state, std::countr_zero(resource.element_bits / 8u)));
	if (RobustLoad(ctx.state, resource.kind)) {
		return LoadSubwordInBounds(ctx, resource, address, index, bits);
	}
	return EmitValueOrZeroIfCondition(
	    ctx.state, EmitStorageElementInBounds(ctx.state, resource, index),
	    [&]() { return LoadSubwordInBounds(ctx, resource, address, index, bits); });
}

uint32_t LoadWordInBounds(ValueEmitContext& ctx, const MemoryResourceAccess& resource,
                          uint32_t index) {
	const auto value   = ctx.state.builder.AllocateId();
	const auto pointer = EmitMemoryElementPointer(ctx.state, resource, index);
	ctx.state.builder.AddFunction(spv::OpLoad, TypeU32(ctx.state), value, pointer,
	                              resource.memory_access);
	return value;
}

uint32_t LoadSubwordInBounds(ValueEmitContext& ctx, const MemoryResourceAccess& resource,
                             uint32_t address, uint32_t index, uint32_t bits) {
	uint32_t value;
	if (resource.element_bits < 32u) {
		const auto loaded = ctx.state.builder.AllocateId();
		ctx.state.builder.AddFunction(spv::OpLoad,
		                              ctx.state.storage_buffers[bits == 8u ? 0 : 1].element_type, loaded,
		                              EmitMemoryElementPointer(ctx.state, resource, index),
		                              resource.memory_access);
		value = Unary(ctx.state, spv::OpUConvert, TypeU32(ctx.state), loaded);
	} else {
		const auto word = LoadWordInBounds(ctx, resource, index);
		const auto byte = Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), address,
		                         ConstantU32(ctx.state, 3));
		const auto shift = Binary(ctx.state, spv::OpShiftLeftLogical, TypeU32(ctx.state), byte,
		                          ConstantU32(ctx.state, 3));
		value = Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state),
		               Binary(ctx.state, spv::OpShiftRightLogical, TypeU32(ctx.state), word, shift),
		               ConstantU32(ctx.state, bits == 8u ? 0xffu : 0xffffu));
	}
	return value;
}

uint32_t LoadSubword(ValueEmitContext& ctx, const IR::Inst& inst, IR::MemoryInfo mem,
                     uint32_t bits) {
	if (RobustLoad(ctx.state, mem.kind) && !ShaderRobustLoadsKeepExec() &&
	    CanBypassBufferAccess(ctx.state, mem)) {
		const auto resource = PrepareMemoryResourceAccess(ctx.state, mem);
		if (resource.object_pointer == 0u) return ConstantU32(ctx.state, 0u);
		return LoadSubwordPrepared(ctx, inst, mem, resource, bits);
	}
	return EmitValueOrZeroIfCondition(ctx.state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		const auto resource = PrepareMemoryResourceAccess(ctx.state, mem);
		return LoadSubwordPrepared(ctx, inst, mem, resource, bits);
	});
}

Prospero::BufferFormat BufferFormat(const ValueEmitContext& ctx, const IR::MemoryInfo& mem) {
	return mem.typed ? Format::DecodeTBufferFormat(mem.data_format, mem.number_format)
	                 : StorageBufferFormat(ctx.state, mem);
}

IR::MemoryInfo RebaseRawComponent(IR::MemoryInfo mem, uint32_t component) {
	mem.offset += component * 4u;
	mem.data_dwords     = 1u;
	mem.component_index = component;
	return mem;
}

using Format::FormattedSource;
using Format::FormattedSourceKind;

FormattedSource ResolveFormattedSource(ValueEmitContext& ctx, const IR::MemoryInfo& mem,
                                       const Format::BufferFormatInfo& info,
                                       uint32_t                        output_component) {
	if (mem.typed) {
		return output_component < info.component_count
		           ? FormattedSource {FormattedSourceKind::Memory, output_component}
		           : FormattedSource {};
	}
	const auto selector = GetDstSel(ctx.state.program.info.buffers[mem.resource].descriptor_swizzle,
	                                output_component);
	const auto source = Format::ResolveFormattedSource(info, selector);
	if (source.kind == FormattedSourceKind::Invalid) {
		ExitDescriptorBindingFailure(ctx.state, IR::DescriptorBindingKind::Buffers, mem.resource,
		                             "buffer descriptor has reserved dst_sel");
	}
	return source;
}

uint32_t FormattedConstant(ValueEmitContext& ctx, const Format::BufferFormatInfo& info,
                           FormattedSourceKind kind) {
	return ConstantU32(ctx.state, Format::FormattedConstantBits(info, kind));
}

template <typename LoadWordFn, typename LoadSubwordFn>
uint32_t LoadFormattedComponent(ValueEmitContext& ctx, const Format::BufferFormatInfo& info,
                                FormattedSource source, LoadWordFn&& load_word,
                                LoadSubwordFn&& load_subword) {
	if (source.kind != FormattedSourceKind::Memory) {
		return FormattedConstant(ctx, info, source.kind);
	}
	const auto component = source.component;
	const auto bits      = info.component_bits[component];
	auto raw = info.packed_bitfield || bits == 32u ? load_word(component)
	                                                : load_subword(component, bits);
	if (info.packed_bitfield || (bits < 32u && IsSignedFormatComponent(info.type))) {
		const auto type =
		    IsSignedFormatComponent(info.type) ? TypeI32(ctx.state) : TypeU32(ctx.state);
		const auto source_value =
		    type == TypeI32(ctx.state) ? Unary(ctx.state, spv::OpBitcast, type, raw) : raw;
		const auto extracted = ctx.state.builder.AllocateId();
		ctx.state.builder.AddFunction(IsSignedFormatComponent(info.type) ? spv::OpBitFieldSExtract
		                                                                 : spv::OpBitFieldUExtract,
		                              type, extracted, source_value,
		                              ConstantU32(ctx.state, info.packed_bitfield
		                                                         ? info.component_bit_offset[component]
		                                                         : 0u),
		                              ConstantU32(ctx.state, bits));
		raw = type == TypeI32(ctx.state)
		          ? Unary(ctx.state, spv::OpBitcast, TypeU32(ctx.state), extracted)
		          : extracted;
	}
	return NormalizeFormatComponent(ctx.state, info, component, raw);
}

void StoreSubwordInBounds(ValueEmitContext& ctx, const IR::MemoryInfo& mem,
                          const MemoryResourceAccess& resource, uint32_t address, uint32_t index,
                          uint32_t bits, uint32_t data) {
	const auto pointer = EmitMemoryElementPointer(ctx.state, resource, index);
	if (resource.element_bits < 32u) {
		ctx.state.builder.AddFunction(
		    spv::OpStore, pointer,
		    Unary(ctx.state, spv::OpUConvert,
		          ctx.state.storage_buffers[bits == 8u ? 0 : 1].element_type, data),
		    resource.memory_access);
		return;
	}
	const auto shift   = Binary(ctx.state, spv::OpShiftLeftLogical, TypeU32(ctx.state),
	                            Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), address,
	                                   ConstantU32(ctx.state, 3)),
	                            ConstantU32(ctx.state, 3));
	const auto mask    = Binary(ctx.state, spv::OpShiftLeftLogical, TypeU32(ctx.state),
	                            ConstantU32(ctx.state, bits == 8u ? 0xffu : 0xffffu), shift);
	const auto value   = Binary(ctx.state, spv::OpShiftLeftLogical, TypeU32(ctx.state),
	                            Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), data,
	                                   ConstantU32(ctx.state, bits == 8u ? 0xffu : 0xffffu)),
	                            shift);
	const auto merge   = [&](uint32_t old) {
		return Binary(ctx.state, spv::OpBitwiseOr, TypeU32(ctx.state),
		              Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), old,
		                     Unary(ctx.state, spv::OpNot, TypeU32(ctx.state), mask)),
		              value);
	};
	if (mem.kind == IR::ResourceKind::Scratch) {
		const auto old = ctx.state.builder.AllocateId();
		ctx.state.builder.AddFunction(spv::OpLoad, TypeU32(ctx.state), old, pointer);
		ctx.state.builder.AddFunction(spv::OpStore, pointer, merge(old));
	} else {
		AtomicUpdate(ctx.state, pointer, mem.kind, merge);
	}
}

void StoreSubwordPrepared(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                          const MemoryResourceAccess& resource, uint32_t bits, uint32_t data) {
	if (resource.object_pointer == 0u) return;
	const auto address = ByteAddress(ctx, inst, mem, resource.byte_offset);
	const auto index = Binary(
	    ctx.state, spv::OpShiftRightLogical, TypeU32(ctx.state), address,
	    ConstantU32(ctx.state, std::countr_zero(resource.element_bits / 8u)));
	// 32-bit views merge subwords in a compare-exchange loop, and out-of-range atomics return
	// undefined values.
	const bool robust_plain = resource.element_bits < 32u &&
	                          RobustSpillEligible(ctx.state, resource.kind) && ShaderRobustStores();
	const auto in_bounds = resource.element_bits < 32u
	                           ? (robust_plain
	                                  ? ConstantBool(ctx.state, true)
	                                  : EmitStorageElementInBounds(ctx.state, resource, index))
	                           : EmitMemoryElementInBounds(ctx.state, resource, index);
	EmitIfCondition(ctx.state, BufferIndexInBounds(ctx, inst, mem, resource, in_bounds), [&]() {
		StoreSubwordInBounds(ctx, mem, resource, address, index, bits, data);
	});
}

void StoreSubword(ValueEmitContext& ctx, const IR::Inst& inst, IR::MemoryInfo mem, uint32_t bits) {
	EmitIfCondition(ctx.state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		EmitBufferAccess(ctx, inst, mem, 0u, [&](const auto& selected, const auto& resource) {
			StoreSubwordPrepared(ctx, inst, selected, resource, bits, ctx.Arg(inst, inst.NumArgs() - 2));
		});
	});
}

void StoreWordInBounds(ValueEmitContext& ctx, const MemoryResourceAccess& resource, uint32_t index,
                       uint32_t data) {
	ctx.state.builder.AddFunction(spv::OpStore,
	                              EmitMemoryElementPointer(ctx.state, resource, index), data,
	                              resource.memory_access);
}

template <typename Fn>
void ForEachLocalFlatAccess(ValueEmitContext& ctx, const IR::Inst& inst, Fn&& emit) {
	auto& state = ctx.state;
	auto mem = ctx.Memory(inst);
	auto high = ctx.Arg(inst, 2);
	const auto low = AddAddressOffset(state, mem, ctx.Arg(inst, 1), high);
	const auto index = Binary(state, spv::OpShiftRightLogical, TypeU32(state), low, ConstantU32(state, 2));
	const auto aligned = Binary(state, spv::OpIEqual, TypeBool(state), ConstantU32(state, 0),
	    Binary(state, spv::OpBitwiseAnd, TypeU32(state), low, ConstantU32(state, 3)));
	for (const auto kind: {IR::ResourceKind::Scratch, IR::ResourceKind::Lds}) {
		mem.kind = kind;
		const auto resource = PrepareMemoryResourceAccess(state, mem);
		const auto aperture = kind == IR::ResourceKind::Scratch ? Decoder::PrivateApertureHigh
		                                                       : Decoder::SharedApertureHigh;
		const auto selected = Binary(state, spv::OpIEqual, TypeBool(state), high, ConstantU32(state, aperture));
		const auto valid = AndCondition(state, aligned,
		    AndCondition(state, selected, EmitMemoryElementInBounds(state, resource, index)));
		emit(resource, index, valid);
	}
}

uint32_t LoadLocalFlat(ValueEmitContext& ctx, const IR::Inst& inst) {
	return EmitValueOrZeroIfCondition(ctx.state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		uint32_t result = 0;
		ForEachLocalFlatAccess(ctx, inst, [&](const auto& resource, uint32_t index, uint32_t valid) {
			const auto value = EmitValueOrZeroIfCondition(ctx.state, valid, [&]() {
				return LoadWordInBounds(ctx, resource, index);
			});
			result = result == 0 ? value : Binary(ctx.state, spv::OpBitwiseOr, TypeU32(ctx.state), result, value);
		});
		return result;
	});
}

void StoreLocalFlat(ValueEmitContext& ctx, const IR::Inst& inst) {
	EmitIfCondition(ctx.state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		ForEachLocalFlatAccess(ctx, inst, [&](const auto& resource, uint32_t index, uint32_t valid) {
			EmitIfCondition(ctx.state, valid, [&]() {
				StoreWordInBounds(ctx, resource, index, ctx.Arg(inst, inst.NumArgs() - 2));
			});
		});
	});
}

void StoreWordPrepared(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                       const MemoryResourceAccess& resource, uint32_t data) {
	if (resource.object_pointer == 0u) return;
	const auto index = DwordIndex(ctx, inst, mem, resource.byte_offset);
	const auto storage_in_bounds =
	    (RobustSpillEligible(ctx.state, resource.kind) && ShaderRobustStores())
	        ? ConstantBool(ctx.state, true)
	        : EmitStorageElementInBounds(ctx.state, resource, index);
	const auto in_bounds = BufferIndexInBounds(ctx, inst, mem, resource, storage_in_bounds);
	EmitIfCondition(ctx.state, in_bounds, [&]() {
		StoreWordInBounds(ctx, resource, index, data);
	});
}

void StoreWord(ValueEmitContext& ctx, const IR::Inst& inst, IR::MemoryInfo mem) {
	EmitIfCondition(ctx.state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		EmitBufferAccess(ctx, inst, mem, 0u, [&](const auto& selected, const auto& resource) {
			StoreWordPrepared(ctx, inst, selected, resource, ctx.Arg(inst, inst.NumArgs() - 2));
		});
	});
}

template <typename Fn>
uint32_t EmitAtomicAccess(ValueEmitContext& ctx, const IR::Inst& inst,
                          const IR::MemoryInfo& mem, Fn&& operation) {
	return EmitValueOrZeroIfCondition(ctx.state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		auto index = DwordIndex(ctx, inst, mem);
		if (mem.kind == IR::ResourceKind::Lds || mem.kind == IR::ResourceKind::Gds) {
			// Keep region-address truncation local to DS atomics.
			index = Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), index,
			               ConstantU32(ctx.state, 0x3fffu));
		}
		const auto resource = PrepareMemoryResourceAccess(ctx.state, mem);
		return EmitValueOrZeroIfCondition(
		    ctx.state, EmitMemoryElementInBounds(ctx.state, resource, index), [&]() {
			    return operation(EmitMemoryElementPointer(ctx.state, resource, index));
		    });
	});
}

template <typename Fn>
uint32_t EmitAtomicUpdate(ValueEmitContext& ctx, const IR::Inst& inst,
                          const IR::MemoryInfo& mem, Fn&& replacement) {
	const auto value = ctx.Arg(inst, inst.NumArgs() - 2);
	return EmitAtomicAccess(ctx, inst, mem, [&](uint32_t pointer) {
		return AtomicUpdate(ctx.state, pointer, mem.kind, [&](uint32_t old) {
			return replacement(ctx.state, old, value);
		});
	});
}

uint32_t AtomicIncrement(EmitterState& state, uint32_t old, uint32_t limit) {
	// old >= limit ? 0 : old + 1 (unsigned).
	const auto wrap = Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), old, limit);
	const auto next = Binary(state, spv::OpIAdd, TypeU32(state), old, ConstantU32(state, 1));
	return Select(state, TypeU32(state), wrap, ConstantU32(state, 0), next);
}

uint32_t AtomicDecrement(EmitterState& state, uint32_t old, uint32_t limit) {
	// old == 0 || old > limit ? limit : old - 1 (unsigned).
	const auto zero  = Binary(state, spv::OpIEqual, TypeBool(state), old, ConstantU32(state, 0));
	const auto above = Binary(state, spv::OpUGreaterThan, TypeBool(state), old, limit);
	const auto wrap  = Binary(state, spv::OpLogicalOr, TypeBool(state), zero, above);
	const auto next  = Binary(state, spv::OpISub, TypeU32(state), old, ConstantU32(state, 1));
	return Select(state, TypeU32(state), wrap, limit, next);
}

struct PreparedFormattedMemory {
	Format::BufferFormatInfo info;
	MemoryResourceAccess     resource;
	uint32_t                 base = 0;
	uint32_t                 in_bounds = 0;
};

PreparedFormattedMemory PrepareFormattedMemory(ValueEmitContext& ctx, const IR::Inst& inst,
                                               const IR::MemoryInfo& mem,
                                               const MemoryResourceAccess& resource,
                                               const Format::BufferFormatInfo& info) {
	PreparedFormattedMemory plan;
	plan.info      = info;
	plan.resource  = resource;
	const auto start = ByteAddress(ctx, inst, mem, resource.byte_offset);
	// Check the whole, unaligned format span before aligning the actual memory address.
	const auto end = Binary(ctx.state, spv::OpIAdd, TypeU32(ctx.state), start,
	                        ConstantU32(ctx.state, info.byte_size - 1u));
	const auto last_index = Binary(ctx.state, spv::OpShiftRightLogical, TypeU32(ctx.state), end,
	                               ConstantU32(ctx.state, std::countr_zero(resource.element_bits / 8u)));
	plan.in_bounds = BufferIndexInBounds(ctx, inst, mem, resource, AndCondition(
	    ctx.state, Binary(ctx.state, spv::OpUGreaterThanEqual, TypeBool(ctx.state), end, start),
	    EmitMemoryElementInBounds(ctx.state, plan.resource, last_index)));
	plan.base = Binary(ctx.state, spv::OpBitwiseAnd, TypeU32(ctx.state), start,
	                   ConstantU32(ctx.state, ~(std::min(4u, info.byte_size) - 1u)));
	return plan;
}

std::pair<uint32_t, uint32_t> FormattedComponentAddress(EmitterState& state,
                                                       const PreparedFormattedMemory& plan,
                                                       uint32_t component) {
	// Components advance sequentially from one address; do not reapply buffer swizzling.
	const auto offset = Format::GetFormatComponentByteOffset(plan.info, component);
	const auto address = offset == 0u ? plan.base : Binary(
	    state, spv::OpIAdd, TypeU32(state), plan.base, ConstantU32(state, offset));
	return {address, Binary(state, spv::OpShiftRightLogical, TypeU32(state), address,
	                        ConstantU32(state, std::countr_zero(plan.resource.element_bits / 8u)))};
}

uint32_t ConstructU32Composite(EmitterState& state, uint32_t components,
                               const std::array<uint32_t, 4>& values) {
	if (components == 1u) return values[0];
	const auto            result = state.builder.AllocateId();
	std::vector<uint32_t> words {spv::OpCompositeConstruct, TypeU32Composite(state, components),
	                             result};
	words.insert(words.end(), values.begin(), values.begin() + components);
	state.builder.AddFunction(words);
	return result;
}

uint32_t LoadFormattedComponents(ValueEmitContext& ctx, const IR::MemoryInfo& mem,
                                 const Format::BufferFormatInfo& info, uint32_t components,
                                 const auto& load_word, const auto& load_subword) {
	std::array<uint32_t, 4> values {};
	for (uint32_t output = 0; output < components; ++output) {
		const auto source = ResolveFormattedSource(ctx, mem, info, output);
		values[output] = LoadFormattedComponent(ctx, info, source, load_word, load_subword);
	}
	return ConstructU32Composite(ctx.state, components, values);
}

uint32_t FormattedOutOfBoundsValue(ValueEmitContext& ctx, const IR::MemoryInfo& mem,
                                   const PreparedFormattedMemory& plan, uint32_t components) {
	std::array<uint32_t, 4> values {};
	for (uint32_t component = 0; component < components; component++) {
		const auto source = ResolveFormattedSource(ctx, mem, plan.info, component);
		values[component] = FormattedConstant(ctx, plan.info, source.kind);
	}
	return ConstructU32Composite(ctx.state, components, values);
}

// Robust loads: a formatted load reads its components unconditionally (an out-of-range element
// reads zeros on the device) and selects the out-of-bounds value instead of branching around the
// loads (the crowd vertex shaders had ~400 such branches around 16-bit vertex loads). Lanes outside
// EXEC load too; the register write discards their result.
bool BranchlessFormattedLoad(const EmitterState& state, const IR::MemoryInfo& mem) {
	return RobustSpillEligible(state, mem.kind) && !ShaderRobustLoadsKeepExec() &&
	       ShaderBranchlessFormattedLoads() && CanBypassBufferAccess(state, mem);
}

uint32_t LoadFormattedInBounds(ValueEmitContext& ctx, const IR::MemoryInfo& mem,
                               const MemoryResourceAccess& resource,
                               const PreparedFormattedMemory& plan, uint32_t component) {
	auto& state = ctx.state;
	const auto source = ResolveFormattedSource(ctx, mem, plan.info, component);
	return LoadFormattedComponent(
	    ctx, plan.info, source,
	    [&](uint32_t comp) {
		    return LoadWordInBounds(ctx, resource, FormattedComponentAddress(state, plan, comp).second);
	    },
	    [&](uint32_t comp, uint32_t bits) {
		    const auto [address, index] = FormattedComponentAddress(state, plan, comp);
		    return LoadSubwordInBounds(ctx, resource, address, index, bits);
	    });
}

bool CanLoadFormattedF16Words(const EmitterState& state, const IR::MemoryInfo& mem,
                              const MemoryResourceAccess& resource,
                              const Format::BufferFormatInfo& info) {
	return ShaderF16LoadOpt() && ShaderF16Converts() &&
	       mem.kind == IR::ResourceKind::Buffer &&
	       mem.data_bits != 16u &&
	       resource.object_pointer != 0u &&
	       !info.packed_bitfield &&
	       info.type == Format::ComponentType::Float &&
	       info.component_bits[0] == 16u &&
	       (info.component_count == 2u || info.component_count == 4u) &&
	       state.storage_buffers[2].variable != 0u;
}

uint32_t LoadFormattedF16Words(ValueEmitContext& ctx, const IR::Inst& inst,
                               const IR::MemoryInfo& mem, const MemoryResourceAccess& resource,
                               const PreparedFormattedMemory& plan, uint32_t components,
                               bool branchless) {
	auto& state = ctx.state;
	std::array<FormattedSource, 4> sources {};
	std::array<bool, 2>            need_pair {};
	for (uint32_t output = 0; output < components; ++output) {
		sources[output] = ResolveFormattedSource(ctx, mem, plan.info, output);
		if (sources[output].kind == FormattedSourceKind::Memory) {
			need_pair[sources[output].component >> 1u] = true;
		}
	}
	auto& word_buf = state.storage_buffers[2];
	if (word_buf.pointer_type == 0) {
		word_buf.pointer_type = TypePointer(state, spv::StorageClassStorageBuffer, word_buf.type);
	}
	MemoryResourceAccess word_res = resource;
	word_res.element_bits         = 32u;
	if (need_pair[0] || need_pair[1]) {
		word_res.object_pointer = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAccessChain, word_buf.pointer_type,
		                          word_res.object_pointer, word_buf.variable,
		                          resource.descriptor_index);
		if (resource.non_uniform) {
			state.builder.AddAnnotation(spv::OpDecorate, word_res.object_pointer,
			                            spv::DecorationNonUniform);
		}
	}
	state.builder.RequireCapability(spv::CapabilityFloat16);
	const auto half_type   = state.builder.Type(spv::OpTypeFloat, 16u);
	const auto v2half_type = state.builder.Type(spv::OpTypeVector, half_type, 2u);
	std::array<uint32_t, 2> vec_f16 {};
	for (uint32_t pair = 0; pair < 2u; ++pair) {
		if (!need_pair[pair]) continue;
		const auto addr = pair == 0u
		                      ? plan.base
		                      : Binary(state, spv::OpIAdd, TypeU32(state), plan.base,
		                               ConstantU32(state, 4u));
		const auto index = Binary(state, spv::OpShiftRightLogical, TypeU32(state), addr,
		                          ConstantU32(state, 2u));
		auto word = LoadWordInBounds(ctx, word_res, index);
		if (branchless) {
			word = Select(state, TypeU32(state), plan.in_bounds, word, ConstantU32(state, 0u));
		}
		vec_f16[pair] = Unary(state, spv::OpBitcast, v2half_type, word);
	}
	std::array<uint32_t, 4> values {};
	std::array<uint32_t, 4> half_lanes {};
	for (uint32_t output = 0; output < components; ++output) {
		const auto src = sources[output];
		if (src.kind == FormattedSourceKind::Memory) {
			const auto half = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeExtract, half_type, half,
			                          vec_f16[src.component >> 1u], src.component & 1u);
			half_lanes[output] = half;
			const auto f32     = Unary(state, spv::OpFConvert, TypeF32(state), half);
			values[output]     = Unary(state, spv::OpBitcast, TypeU32(state), f32);
		} else if (src.kind == FormattedSourceKind::One) {
			half_lanes[output] = state.builder.Constant(spv::OpConstant, half_type, 0x3c00u);
			values[output]     = ConstantU32(state, 0x3f800000u);
		} else {
			half_lanes[output] = state.builder.Constant(spv::OpConstant, half_type, 0x0000u);
			values[output]     = ConstantU32(state, 0u);
		}
	}
	if (branchless) {
		ctx.exact_f16_vectors.insert_or_assign(
		    &inst, ValueEmitContext::ExactF16Vector {state.current_block,
		                                             ctx.active_exec_branch_label, half_lanes});
	}
	return ConstructU32Composite(state, components, values);
}

uint32_t FormattedLoadSelect(ValueEmitContext& ctx, const IR::Inst& inst,
                             const IR::MemoryInfo& mem, const MemoryResourceAccess& resource,
                             const PreparedFormattedMemory& plan, uint32_t components) {
	if (CanLoadFormattedF16Words(ctx.state, mem, resource, plan.info)) {
		return LoadFormattedF16Words(ctx, inst, mem, resource, plan, components, true);
	}
	std::array<uint32_t, 4> values {};
	for (uint32_t component = 0; component < components; component++) {
		const auto loaded = LoadFormattedInBounds(ctx, mem, resource, plan, component);
		const auto source = ResolveFormattedSource(ctx, mem, plan.info, component);
		values[component] = Select(ctx.state, TypeU32(ctx.state), plan.in_bounds, loaded,
		                           FormattedConstant(ctx, plan.info, source.kind));
	}
	return ConstructU32Composite(ctx.state, components, values);
}

uint32_t FormattedLoad(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem) {
	if (BranchlessFormattedLoad(ctx.state, mem)) {
		const auto resource = PrepareMemoryResourceAccess(ctx.state, mem);
		const auto info     = Format::GetFormatInfo(BufferFormat(ctx, mem));
		if (info.type != Format::ComponentType::Unknown) {
			const auto plan  = PrepareFormattedMemory(ctx, inst, mem, resource, info);
			const auto value = FormattedLoadSelect(ctx, inst, mem, resource, plan, 1u);
			if (mem.data_bits != 16u) {
				return value;
			}
			if (info.type == Format::ComponentType::Uint) {
				return EmitUMin32(ctx.state, value, ConstantU32(ctx.state, 0xffffu));
			}
			if (info.type == Format::ComponentType::Sint) {
				const auto lower = EmitSMax32(ctx.state, value, ConstantU32(ctx.state, 0xffff8000u));
				return EmitSMin32(ctx.state, lower, ConstantU32(ctx.state, 0x7fffu));
			}
			return EmitConvertF16F32(ctx.state, EmitBitCastF32U32(ctx.state, value));
		}
	}
	return EmitValueOrZeroIfCondition(ctx.state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		const auto resource = PrepareMemoryResourceAccess(ctx.state, mem);
		const auto info = Format::GetFormatInfo(BufferFormat(ctx, mem));
		if (info.type == Format::ComponentType::Unknown) {
			return LoadWordPrepared(ctx, inst, RebaseRawComponent(mem, 0u), resource);
		}
		const auto plan = PrepareFormattedMemory(ctx, inst, mem, resource, info);
		const auto value = EmitValueOrDefaultIfCondition(
		    ctx.state, plan.in_bounds, TypeU32(ctx.state),
		    FormattedOutOfBoundsValue(ctx, mem, plan, 1u),
		    [&]() { return LoadFormattedInBounds(ctx, mem, resource, plan, 0u); });
		if (mem.data_bits != 16u) {
			return value;
		}
		if (info.type == Format::ComponentType::Uint) {
			return EmitUMin32(ctx.state, value, ConstantU32(ctx.state, 0xffffu));
		}
		if (info.type == Format::ComponentType::Sint) {
			const auto lower = EmitSMax32(ctx.state, value, ConstantU32(ctx.state, 0xffff8000u));
			return EmitSMin32(ctx.state, lower, ConstantU32(ctx.state, 0x7fffu));
		}
		return EmitConvertF16F32(ctx.state, EmitBitCastF32U32(ctx.state, value));
	});
}

uint32_t LoadFormattedPrepared(ValueEmitContext& ctx, const IR::Inst& inst,
                               const IR::MemoryInfo& mem, const MemoryResourceAccess& resource,
                               const Format::BufferFormatInfo& info, uint32_t components) {
	auto&      state = ctx.state;
	const auto count = mem.data_bits == 16u ? mem.component_count : components;
	const auto plan = resource.object_pointer == 0u ? PreparedFormattedMemory{.info = info}
	                                              : PrepareFormattedMemory(ctx, inst, mem, resource, info);
	const auto out_of_bounds = FormattedOutOfBoundsValue(ctx, mem, plan, count);
	const auto value = resource.object_pointer == 0u ? out_of_bounds : EmitValueOrDefaultIfCondition(
	    state, plan.in_bounds, TypeU32Composite(state, count), out_of_bounds, [&]() {
		    if (CanLoadFormattedF16Words(state, mem, resource, info)) {
			    return LoadFormattedF16Words(ctx, inst, mem, resource, plan, count, false);
		    }
		    return LoadFormattedComponents(ctx, mem, info, count, [&](uint32_t component) {
			    return LoadWordInBounds(ctx, resource, FormattedComponentAddress(state, plan, component).second);
		    }, [&](uint32_t component, uint32_t bits) {
			    const auto [address, index] = FormattedComponentAddress(state, plan, component);
			    return LoadSubwordInBounds(ctx, resource, address, index, bits);
		    });
	    });
	if (mem.data_bits != 16u) return value;
	const bool integer = info.type == Format::ComponentType::Uint ||
	                     info.type == Format::ComponentType::Sint;
	const auto scalar = [&](uint32_t component) {
		if (component >= count) return integer ? ConstantU32(state, 0u) : ConstantF32(state, 0);
		auto result = value;
		if (count != 1u) {
			result = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), result, value,
			                          component);
		}
		if (info.type == Format::ComponentType::Uint) {
			return EmitUMin32(state, result, ConstantU32(state, 0xffffu));
		}
		if (info.type == Format::ComponentType::Sint) {
			const auto lower = EmitSMax32(state, result, ConstantU32(state, 0xffff8000u));
			return EmitSMin32(state, lower, ConstantU32(state, 0x7fffu));
		}
		return EmitBitCastF32U32(state, result);
	};
	std::array<uint32_t, 4> packed {};
	for (uint32_t word = 0; word < components; word++) {
		const auto low  = scalar(word * 2u);
		const auto high = scalar(word * 2u + 1u);
		if (integer) {
			packed[word] = Binary(
			    state, spv::OpBitwiseOr, TypeU32(state),
			    Binary(state, spv::OpBitwiseAnd, TypeU32(state), low, ConstantU32(state, 0xffffu)),
			    Binary(state, spv::OpShiftLeftLogical, TypeU32(state), high, ConstantU32(state, 16u)));
		} else {
			const auto pair = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeConstruct, TypeF32Vector(state, 2), pair,
			                          low, high);
			packed[word] = EmitPackHalf2x16(state, pair);
		}
	}
	return ConstructU32Composite(state, components, packed);
}

void StoreFormattedPrepared(ValueEmitContext& ctx, const IR::Inst& inst,
                             const IR::MemoryInfo& mem, const MemoryResourceAccess& resource,
                             const Format::BufferFormatInfo& info, uint32_t data,
                             uint32_t components) {
	if (resource.object_pointer == 0u) return;
	// RDNA2 formatted stores transfer the entire format, zero-filling missing VGPRs.
	const auto count = mem.data_bits == 16u ? mem.component_count : components;
	const auto plan = PrepareFormattedMemory(ctx, inst, mem, resource, info);
	EmitIfCondition(ctx.state, plan.in_bounds, [&]() {
		auto packed = ConstantU32(ctx.state, 0);
		for (uint32_t component = 0; component < info.component_count; component++) {
			auto value = ConstantU32(ctx.state, 0);
			if (component < count) {
				const auto word = mem.data_bits == 16u ? component / 2u : component;
				value = data;
				if (components != 1u) {
					value = ctx.state.builder.AllocateId();
					ctx.state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(ctx.state),
					                              value, data, word);
				}
				if (mem.data_bits == 16u && (component & 1u) != 0u)
					value = Binary(ctx.state, spv::OpShiftRightLogical, TypeU32(ctx.state), value,
					               ConstantU32(ctx.state, 16u));
			}
			value = EncodeFormattedStoreComponent(ctx.state, info, component, value, mem.data_bits);
			const auto bits = info.component_bits[component];
			if (info.packed_bitfield) {
				packed = EmitBitFieldInsert(
				    ctx.state, packed, value,
				    ConstantU32(ctx.state, info.component_bit_offset[component]),
				    ConstantU32(ctx.state, bits));
			} else {
				const auto [address, index] = FormattedComponentAddress(ctx.state, plan, component);
				if (bits == 8u || bits == 16u) {
					StoreSubwordInBounds(ctx, mem, plan.resource, address, index, bits, value);
				} else {
					StoreWordInBounds(ctx, plan.resource, index, value);
				}
			}
		}
		if (info.packed_bitfield) {
			StoreWordInBounds(ctx, plan.resource,
			                  FormattedComponentAddress(ctx.state, plan, 0u).second, packed);
		}
	});
}

uint32_t LoadIndirectScalarBuffer(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&       state  = ctx.state;
	const auto& handle = *inst.Arg(0).ResolveInstruction();
	const auto  word1  = ctx.Arg(handle, 1);
	const auto  stride = EmitBitFieldUExtract(state, word1, ConstantU32(state, 16),
	                                         ConstantU32(state, 14));
	const auto  size   = Binary(state, spv::OpIMul, TypeU64(state),
	                            Unary(state, spv::OpUConvert, TypeU64(state),
	                                  EmitUMax32(state, stride, ConstantU32(state, 1))),
	                            Unary(state, spv::OpUConvert, TypeU64(state), ctx.Arg(handle, 2)));
	const auto  offset = Binary(state, spv::OpIAdd, TypeU64(state),
	                            Unary(state, spv::OpUConvert, TypeU64(state),
	                                  Binary(state, spv::OpBitwiseAnd, TypeU32(state),
	                                         ctx.Arg(inst, 1), ConstantU32(state, ~3u))),
	                            ConstantU64(state, ctx.Memory(inst).offset & ~3u));
	const auto  end =
	    Binary(state, spv::OpIAdd, TypeU64(state), offset, ConstantU64(state, sizeof(uint32_t)));
	return EmitValueOrZeroIfCondition(
	    state, Binary(state, spv::OpULessThanEqual, TypeBool(state), end, size), [&]() {
		    const auto base = PackU64(state,
		                              Binary(state, spv::OpBitwiseAnd, TypeU32(state),
		                                     ctx.Arg(handle, 0), ConstantU32(state, ~3u)),
		                              Binary(state, spv::OpBitwiseAnd, TypeU32(state), word1,
		                                     ConstantU32(state, 0xffffu)));
		    return LoadBdaDword(ctx, Binary(state, spv::OpIAdd, TypeU64(state), base, offset));
	    });
}

struct IndirectBufferAccess {
	uint32_t address;
	uint32_t offset;
	uint32_t stride;
	uint32_t swizzle;
	uint32_t format;
	uint32_t selectors;
	uint32_t mode;
	uint32_t records;
	uint32_t index_in_bounds;
	uint32_t scalar_in_bounds;
	uint32_t raw_records;
	uint32_t raw_index_in_bounds;
};

std::array<uint32_t, 8> IndirectBufferArgs(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	const auto& handle = *inst.Arg(0).ResolveInstruction();
	auto offset = ctx.Arg(inst, 2);
	if (ctx.Memory(inst).offset != 0u) {
		const auto immediate = ConstantU32(state, ctx.Memory(inst).offset);
		offset = offset == ConstantU32(state, 0) ? immediate
		    : Binary(state, spv::OpIAdd, TypeU32(state), offset, immediate);
	}
	return {ctx.Arg(handle, 0), ctx.Arg(handle, 1), ctx.Arg(handle, 2), ctx.Arg(handle, 3),
	        ctx.Arg(inst, 1), offset, ctx.Arg(inst, 3), BufferLane(state)};
}

IndirectBufferAccess PrepareIndirectBuffer(EmitterState& state,
                                           const std::array<uint32_t, 8>& args) {
	const auto& [word0, word1, records, word3, input_index, offset, soffset, lane] = args;
	const auto field = [&](uint32_t word, uint32_t first, uint32_t count) {
		return EmitBitFieldUExtract(state, word, ConstantU32(state, first), ConstantU32(state, count));
	};
	const auto nonzero = [&](uint32_t value) {
		return Binary(state, spv::OpINotEqual, TypeBool(state), value, ConstantU32(state, 0));
	};
	const auto stride  = field(word1, 16, 14);
	const auto swizzle = AndCondition(state, nonzero(stride), nonzero(field(word1, 31, 1)));
	const auto index = Binary(
	    state, spv::OpIAdd, TypeU32(state), input_index,
	    Select(state, TypeU32(state), nonzero(field(word3, 23, 1)), lane,
	           ConstantU32(state, 0)));
	const auto address = CalculateBufferAddress(state, index, offset, soffset, 0u, stride, swizzle,
	                                            field(word3, 21, 2));
	const auto base        = PackU64(state, word0, field(word1, 0, 16));
	const auto raw_records = Binary(state, spv::OpISub, TypeU32(state), records, soffset);
	return {
	    .address          = Binary(state, spv::OpIAdd, TypeU64(state), base,
	                               Unary(state, spv::OpUConvert, TypeU64(state), address.byte)),
	    .offset           = address.offset,
	    .stride           = stride,
	    .swizzle          = swizzle,
	    .format           = field(word3, 12, 7),
	    .selectors        = word3,
	    .mode             = field(word3, 28, 2),
	    .records          = records,
	    .index_in_bounds  = Binary(state, spv::OpULessThan, TypeBool(state), index, records),
	    .scalar_in_bounds = Binary(state, spv::OpULessThanEqual, TypeBool(state), soffset, records),
	    .raw_records      = raw_records,
	    .raw_index_in_bounds = Binary(state, spv::OpULessThan, TypeBool(state), index, raw_records),
	};
}

uint32_t IndirectBufferInBounds(EmitterState& state, const IndirectBufferAccess& buffer,
                                uint32_t displacement, uint32_t bytes, bool formatted) {
	const auto offset = displacement == 0u ? buffer.offset : Binary(
	    state, spv::OpIAdd, TypeU32(state), buffer.offset, ConstantU32(state, displacement));
	const auto has_payload = [&](uint32_t size) {
		return AndCondition(
		    state, Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), size, bytes),
		    Binary(state, spv::OpULessThanEqual, TypeBool(state), offset,
		           Binary(state, spv::OpISub, TypeU32(state), size, bytes)));
	};
	const auto structured = AndCondition(
	    state, buffer.index_in_bounds,
	    formatted ? has_payload(buffer.stride)
	              : Binary(state, spv::OpULessThan, TypeBool(state), offset, buffer.stride));
	// OOB_SELECT=3 reduces NUM_RECORDS by SOFFSET before its offset/index checks.
	const auto raw = AndCondition(
	    state, buffer.scalar_in_bounds,
	    Select(state, TypeBool(state), buffer.swizzle,
	           AndCondition(state, buffer.raw_index_in_bounds, has_payload(buffer.stride)),
	           has_payload(buffer.raw_records)));
	auto in_bounds = Select(
	    state, TypeBool(state),
	    Binary(state, spv::OpIEqual, TypeBool(state), buffer.mode, ConstantU32(state, 0)),
	    structured, buffer.index_in_bounds);
	in_bounds = Select(
	    state, TypeBool(state),
	    Binary(state, spv::OpULessThan, TypeBool(state), buffer.mode, ConstantU32(state, 2)),
	    in_bounds,
	    Select(state, TypeBool(state),
	           Binary(state, spv::OpIEqual, TypeBool(state), buffer.mode, ConstantU32(state, 2)),
	           Binary(state, spv::OpINotEqual, TypeBool(state), buffer.records, ConstantU32(state, 0)),
	           raw));
	return in_bounds;
}

uint32_t LoadIndirectBuffer(ValueEmitContext& ctx, const IndirectBufferAccess& buffer,
                            uint32_t bits, uint32_t components, bool coherent) {
	auto& state = ctx.state;
	const auto valid_format = Binary(state, spv::OpINotEqual, TypeBool(state), buffer.format,
	                                  ConstantU32(state, 0));
	const auto base         = Binary(state, spv::OpBitwiseAnd, TypeU64(state), buffer.address,
	                                 ConstantU64(state, ~uint64_t {3}));
	std::array<uint32_t, 4> values {};
	for (uint32_t component = 0; component < components; ++component) {
		const auto address = component == 0u ? base
		                                     : Binary(state, spv::OpIAdd, TypeU64(state), base,
		                                              ConstantU64(state, component * 4u));
		values[component] = EmitValueOrZeroIfCondition(
		    state, AndCondition(state, valid_format,
		                        IndirectBufferInBounds(state, buffer, component * 4u,
		                                               ConstantU32(state, bits / 8u), false)),
		    [&]() {
			    const auto value = LoadBdaDword(ctx, address, coherent);
			    if (bits == 32u) return value;
			    const auto byte = Binary(
			        state, spv::OpBitwiseAnd, TypeU32(state),
			        Unary(state, spv::OpUConvert, TypeU32(state), buffer.address),
			        ConstantU32(state, bits == 8u ? 3u : 2u));
			    return EmitBitFieldUExtract(
			        state, value,
			        Binary(state, spv::OpShiftLeftLogical, TypeU32(state), byte, ConstantU32(state, 3u)),
			        ConstantU32(state, bits));
		    });
	}
	return ConstructU32Composite(state, components, values);
}

void StoreBdaDword(ValueEmitContext& ctx, uint32_t address, uint32_t active, uint32_t value) {
	auto& state = ctx.state;
	EmitIfCondition(state, active, [&]() {
		// RDNA2 DWORD accesses ignore the two low address bits.
		const auto aligned = Binary(state, spv::OpBitwiseAnd, TypeU64(state), address,
		                            ConstantU64(state, ~uint64_t {3}));
		const auto bda     = GetBdaPointer(state, aligned);
		const auto present =
		    Binary(state, spv::OpINotEqual, TypeBool(state), bda, ConstantU64(state, 0));
		EmitIfCondition(state, present, [&]() {
			const auto pointer = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), pointer,
			                          bda);
			constexpr uint32_t alignment = sizeof(uint32_t);
			state.builder.AddFunction(spv::OpStore, pointer, value, spv::MemoryAccessAlignedMask,
			                          alignment);
			RecordBdaWrite(state, BdaPageIndex(state, aligned));
		});
	});
}

void StoreIndirectBuffer(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t components) {
	auto& state = ctx.state;
	EmitIfCondition(state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		const auto buffer       = PrepareIndirectBuffer(state, IndirectBufferArgs(ctx, inst));
		const auto valid_format = Binary(state, spv::OpINotEqual, TypeBool(state), buffer.format,
		                                 ConstantU32(state, 0));
		const auto base = Binary(state, spv::OpBitwiseAnd, TypeU64(state), buffer.address,
		                         ConstantU64(state, ~uint64_t {3}));
		const auto data = ctx.Arg(inst, inst.NumArgs() - 2);
		for (uint32_t component = 0; component < components; component++) {
			auto value = data;
			if (components != 1u) {
				value = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), value, data,
				                          component);
			}
			const auto address = component == 0u ? base : Binary(
			    state, spv::OpIAdd, TypeU64(state), base,
			    ConstantU64(state, component * 4u));
			StoreBdaDword(ctx, address,
			              AndCondition(state, valid_format,
			                           IndirectBufferInBounds(state, buffer, component * 4u,
			                                                  ConstantU32(state, 4u), false)),
			              value);
		}
	});
}

uint32_t LoadIndirectTyped(ValueEmitContext& ctx, const IndirectBufferAccess& buffer,
                           const IR::MemoryInfo& mem, uint32_t components) {
	auto& state = ctx.state;
	const auto info = Format::GetFormatInfo(BufferFormat(ctx, mem));
	const auto zero = ConstantU32CompositeZero(state, components);
	if (info.byte_size == 0u) return zero;
	// MTBUF overrides the format and selects channels in order. An invalid V# is still unbound.
	const auto valid = Binary(state, spv::OpINotEqual, TypeBool(state), buffer.format,
	                          ConstantU32(state, 0u));
	const auto in_bounds = IndirectBufferInBounds(state, buffer, 0u, ConstantU32(state, info.byte_size), true);
	return EmitValueOrDefaultIfCondition(state, AndCondition(state, valid, in_bounds),
	                                    TypeU32Composite(state, components), zero, [&] {
		const auto base = Binary(state, spv::OpBitwiseAnd, TypeU64(state), buffer.address,
		                         ConstantU64(state, ~uint64_t {3}));
		std::array<uint32_t, 4> words {};
		const auto load_word = [&](uint32_t component) {
			const auto slot = Format::GetFormatComponentByteOffset(info, component) / 4u;
			auto& word = words[slot];
			if (word != 0u) return word;
			const auto address = slot == 0u ? base : Binary(
			    state, spv::OpIAdd, TypeU64(state), base, ConstantU64(state, slot * 4u));
			word = LoadBdaDword(ctx, address, mem.coherent);
			if (info.byte_size < 4u) {
				const auto byte = Binary(state, spv::OpBitwiseAnd, TypeU32(state),
				    Unary(state, spv::OpUConvert, TypeU32(state), buffer.address),
				    ConstantU32(state, 4u - info.byte_size));
				word = Binary(state, spv::OpShiftRightLogical, TypeU32(state), word,
				    Binary(state, spv::OpShiftLeftLogical, TypeU32(state), byte, ConstantU32(state, 3)));
			}
			return word;
		};
		const auto load_subword = [&](uint32_t component, uint32_t bits) {
			const auto byte = Format::GetFormatComponentByteOffset(info, component) % 4u;
			return EmitBitFieldUExtract(state, load_word(component), ConstantU32(state, byte * 8u),
			                            ConstantU32(state, bits));
		};
		return LoadFormattedComponents(ctx, mem, info, components, load_word, load_subword);
	});
}

uint32_t LoadIndirectFormatted(ValueEmitContext& ctx, const IndirectBufferAccess& buffer,
                               uint32_t components, bool coherent) {
	auto& state = ctx.state;
	const auto geometry = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpFunctionCall, TypeU32Composite(state, 4), geometry,
	                          state.indirect_format_geometry_function, buffer.format);
	const auto field = [&](uint32_t index) {
		const auto value = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), value, geometry, index);
		return value;
	};
	const auto bytes = field(0);
	const auto alignment = Unary(state, spv::OpUConvert, TypeU64(state), field(3));
	const auto base = Binary(state, spv::OpBitwiseAnd, TypeU64(state), buffer.address,
	                         Unary(state, spv::OpNot, TypeU64(state), alignment));
	const auto count = field(1);
	const auto spacing = field(2);
	const auto in_bounds = AndCondition(
	    state, Binary(state, spv::OpINotEqual, TypeBool(state), bytes, ConstantU32(state, 0)),
	    IndirectBufferInBounds(state, buffer, 0u, bytes, true));
	std::array<uint32_t, 4> values {};
	for (uint32_t output = 0; output < components; ++output) {
		const auto selector = EmitBitFieldUExtract(state, buffer.selectors,
		    ConstantU32(state, output * 3u), ConstantU32(state, 3u));
		const auto component = Binary(
		    state, spv::OpUMod, TypeU32(state),
		    Binary(state, spv::OpISub, TypeU32(state), selector, ConstantU32(state, 4)), count);
		const auto address = Binary(
		    state, spv::OpIAdd, TypeU64(state), base,
		    Unary(state, spv::OpUConvert, TypeU64(state),
		          Binary(state, spv::OpIMul, TypeU32(state), component, spacing)));
		const auto from_memory = Binary(state, spv::OpUGreaterThanEqual, TypeBool(state),
		                                selector, ConstantU32(state, 4));
		const auto raw = EmitValueOrZeroIfCondition(
		    state, AndCondition(state, from_memory, in_bounds),
		    [&]() {
			    // Format alignment and component spacing keep every selected component within one DWORD.
			    const auto word = LoadBdaDword(
			        ctx, Binary(state, spv::OpBitwiseAnd, TypeU64(state), address,
			                    ConstantU64(state, ~uint64_t {3})), coherent);
			    const auto byte = Binary(
			        state, spv::OpBitwiseAnd, TypeU32(state),
			        Unary(state, spv::OpUConvert, TypeU32(state), address), ConstantU32(state, 3));
			    return Binary(state, spv::OpShiftRightLogical, TypeU32(state), word,
			                  Binary(state, spv::OpShiftLeftLogical, TypeU32(state), byte,
			                         ConstantU32(state, 3)));
		    });
		values[output] = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpFunctionCall, TypeU32(state), values[output],
		                          state.indirect_format_function, buffer.format, selector,
		                          component, raw);
	}
	return ConstructU32Composite(state, components, values);
}

uint32_t LoadRawBuffer(ValueEmitContext& ctx, const IR::Inst& inst, const IR::MemoryInfo& mem,
                       const MemoryResourceAccess& resource, uint32_t components) {
	auto&      state  = ctx.state;
	const auto scalar = [&] {
		std::array<uint32_t, 4> values {};
		for (uint32_t component = 0; component < components; component++) {
			values[component] =
			    LoadWordPrepared(ctx, inst, RebaseRawComponent(mem, component), resource);
		}
		return ConstructU32Composite(state, components, values);
	};
	if (!mem.IsCoherentBufferPairLoad(inst.GetOpcode())) return scalar();

	const auto first  = ByteAddress(ctx, inst, mem, resource.byte_offset);
	const auto second = ByteAddress(ctx, inst, RebaseRawComponent(mem, 1), resource.byte_offset);
	const auto wide =
	    PrepareStorageBufferResourceAccess(state, mem, state.storage_buffers[3],
	                                       resource.non_uniform ? resource.descriptor_index : 0u);
	const auto index =
	    Binary(state, spv::OpShiftRightLogical, TypeU32(state), first, ConstantU32(state, 3));
	auto atomic =
	    Binary(state, spv::OpIEqual, TypeBool(state),
	           Binary(state, spv::OpBitwiseAnd, TypeU32(state), first, ConstantU32(state, 7)),
	           ConstantU32(state, 0));
	atomic = AndCondition(state, atomic,
	                      Binary(state, spv::OpIEqual, TypeBool(state), second,
	                             EmitAddU32(state, first, ConstantU32(state, 4))));
	// The 64-bit alias requires the entire pair; partial and swizzled reads retain DWORD bounds.
	atomic = AndCondition(state, atomic, EmitMemoryElementInBounds(state, wide, index));
	const auto atomic_label = state.builder.AllocateId(), scalar_label = state.builder.AllocateId();
	const auto merge = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpSelectionMerge, merge, spv::SelectionControlMaskNone);
	state.builder.AddFunction(spv::OpBranchConditional, atomic, atomic_label, scalar_label);
	EmitLabel(state, atomic_label);
	const auto pointer = EmitStorageBufferElementPointer(
	    state, wide, index, TypeStorageBufferElementPointer(state, 64));
	const auto snapshot = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAtomicLoad, TypeU64(state), snapshot, pointer,
	                          ConstantU32(state, spv::ScopeDevice),
	                          ConstantU32(state, spv::MemorySemanticsAcquireMask |
	                                                 spv::MemorySemanticsUniformMemoryMask));
	const std::array<uint32_t, 4> words {
	    EmitCompositeExtractU64(state, snapshot, IR::Value(0u)),
	    EmitCompositeExtractU64(state, snapshot, IR::Value(1u))};
	const auto pair = ConstructU32Composite(state, 2, words);
	state.builder.AddFunction(spv::OpBranch, merge);
	EmitLabel(state, scalar_label);
	const auto fallback    = scalar();
	const auto scalar_exit = state.current_label;
	state.builder.AddFunction(spv::OpBranch, merge);
	EmitLabel(state, merge);
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpPhi, TypeU32Composite(state, 2), result, pair, atomic_label,
	                          fallback, scalar_exit);
	return result;
}

std::array<uint32_t, 5> IndirectBufferLoadKey(const IR::MemoryInfo& mem, uint32_t components) {
	return {mem.data_bits, components, uint32_t(mem.coherent), uint32_t(mem.formatted),
	        mem.typed ? uint32_t(Format::DecodeTBufferFormat(mem.data_format, mem.number_format)) : UINT32_MAX};
}

uint32_t LoadBuffer(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t components) {
	auto& state = ctx.state;
	const auto mem = ctx.Memory(inst);
	if (RobustLoad(state, mem.kind) && !mem.formatted && !ShaderRobustLoadsKeepExec() &&
	    CanBypassBufferAccess(state, mem)) {
		const auto resource = PrepareMemoryResourceAccess(state, mem);
		if (resource.object_pointer == 0u) return ConstantU32CompositeZero(state, components);
		return LoadRawBuffer(ctx, inst, mem, resource, components);
	}
	if (mem.formatted && mem.kind != IR::ResourceKind::IndirectBuffer && BranchlessFormattedLoad(state, mem)) {
		const auto resource = PrepareMemoryResourceAccess(state, mem);
		const auto info     = Format::GetFormatInfo(BufferFormat(ctx, mem));
		if (info.type != Format::ComponentType::Unknown) {
			return FormattedLoadSelect(ctx, inst, mem, resource, PrepareFormattedMemory(ctx, inst, mem, resource, info), components);
		}
	}
	return EmitValueOrDefaultIfCondition(
	    state, ctx.Arg(inst, inst.NumArgs() - 1), TypeU32Composite(state, components),
	    ConstantU32CompositeZero(state, components), [&]() {
		    if (mem.kind == IR::ResourceKind::IndirectBuffer) {
			    const auto function = state.indirect_buffer_load_functions.at(IndirectBufferLoadKey(mem, components));
			    const auto args = IndirectBufferArgs(ctx, inst);
			    const auto result = state.builder.AllocateId();
			    state.builder.AddFunction(spv::OpFunctionCall, TypeU32Composite(state, components),
			                              result, function, args);
			    return result;
		    }
		    return EmitBufferAccess(ctx, inst, mem, components, [&](const auto& selected, const auto& resource) {
			    const auto info = Format::GetFormatInfo(
			        selected.formatted ? BufferFormat(ctx, selected) : Prospero::BufferFormat::kInvalid);
			    if (info.type != Format::ComponentType::Unknown) {
				    return LoadFormattedPrepared(ctx, inst, selected, resource, info, components);
			    }
			    if (resource.object_pointer == 0u) return ConstantU32CompositeZero(state, components);
			    return LoadRawBuffer(ctx, inst, selected, resource, components);
		    });
	    });
}

void StoreBuffer(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t components) {
	auto& state = ctx.state;
	EmitIfCondition(state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		const auto mem = ctx.Memory(inst);
		const auto composite = ctx.Arg(inst, inst.NumArgs() - 2);
		EmitBufferAccess(ctx, inst, mem, 0u, [&](const auto& selected, const auto& resource) {
			const auto info = Format::GetFormatInfo(
			    selected.formatted ? BufferFormat(ctx, selected) : Prospero::BufferFormat::kInvalid);
			if (info.type != Format::ComponentType::Unknown) {
				StoreFormattedPrepared(ctx, inst, selected, resource, info, composite, components);
				return;
			}
			for (uint32_t component = 0; component < components; component++) {
				auto data = composite;
				if (components != 1u) {
					data = state.builder.AllocateId();
					state.builder.AddFunction(spv::OpCompositeExtract, TypeU32(state), data, composite,
					                          component);
				}
				StoreWordPrepared(ctx, inst, RebaseRawComponent(selected, component), resource, data);
			}
		});
	});
}

uint32_t LoadWideShared(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t components) {
	auto& state = ctx.state;
	return EmitValueOrDefaultIfCondition(
	    state, ctx.Arg(inst, inst.NumArgs() - 1), TypeU32Composite(state, components),
	    ConstantU32CompositeZero(state, components), [&]() {
		    const auto              mem      = ctx.Memory(inst);
		    const auto              resource = PrepareMemoryResourceAccess(state, mem);
		    const auto              base     = ByteAddress(ctx, inst, mem);
		    std::array<uint32_t, 4> values {};
		    for (uint32_t component = 0; component < components; component++) {
			    const auto address   = component == 0u
			                               ? base
			                               : Binary(state, spv::OpIAdd, TypeU32(state), base,
			                                        ConstantU32(state, component * 4u));
			    const auto index = Binary(state, spv::OpShiftRightLogical, TypeU32(state),
			                                  address, ConstantU32(state, 2));
			    values[component]    = EmitValueOrZeroIfCondition(
			        state, EmitMemoryElementInBounds(state, resource, index),
			        [&]() { return LoadWordInBounds(ctx, resource, index); });
		    }
		    return ConstructU32Composite(state, components, values);
	    });
}

void StoreWideShared(ValueEmitContext& ctx, const IR::Inst& inst, uint32_t components) {
	auto& state = ctx.state;
	EmitIfCondition(state, ctx.Arg(inst, inst.NumArgs() - 1), [&]() {
		const auto mem      = ctx.Memory(inst);
		const auto resource = PrepareMemoryResourceAccess(state, mem);
		const auto base     = ByteAddress(ctx, inst, mem);
		for (uint32_t component = 0; component < components; component++) {
			const auto address = component == 0u ? base
			                                     : Binary(state, spv::OpIAdd, TypeU32(state), base,
			                                              ConstantU32(state, component * 4u));
			const auto index = Binary(state, spv::OpShiftRightLogical, TypeU32(state), address,
			                              ConstantU32(state, 2));
			EmitIfCondition(state, EmitMemoryElementInBounds(state, resource, index),
			                [&]() {
				                StoreWordInBounds(ctx, resource, index, ctx.Arg(inst, component + 1u));
			                });
		}
	});
}

void DefineIndirectBufferFormats(ValueEmitContext& ctx) {
	auto& state = ctx.state;
	const auto type = TypeU32(state);
	constexpr auto format_count =
	    static_cast<uint32_t>(Prospero::BufferFormat::k32_32_32_32Float) + 1u;
	{
		const auto result_type = TypeU32Composite(state, 4);
		const auto function_type = state.builder.Type(spv::OpTypeFunction, result_type, type);
		state.indirect_format_geometry_function = state.builder.AllocateId();
		const auto format = state.builder.AllocateId();
		state.builder.AddName(state.indirect_format_geometry_function,
		                      "indirect_buffer_format_geometry");
		state.builder.AddFunction(spv::OpFunction, result_type,
		                          state.indirect_format_geometry_function,
		                          spv::FunctionControlMaskNone, function_type);
		state.builder.AddFunction(spv::OpFunctionParameter, type, format);
		EmitLabel(state, state.builder.AllocateId());
		const auto result = EmitIndexSwitch(
		    state, format, format_count, result_type, [&](uint32_t format) {
			    const auto info = Format::GetFormatInfo(static_cast<Prospero::BufferFormat>(format));
			    return state.builder.Constant(
			        spv::OpConstantComposite, result_type, ConstantU32(state, info.byte_size),
			        ConstantU32(state, std::max(1u, info.component_count)),
			        ConstantU32(state, info.packed_bitfield ? 0u : info.component_bits[0] / 8u),
			        ConstantU32(state, info.byte_size == 0u ? 0u : std::min(4u, info.byte_size) - 1u));
		    });
		state.builder.AddFunction(spv::OpReturnValue, result);
		state.builder.AddFunction(spv::OpFunctionEnd);
	}
	const auto function_type = state.builder.Type(spv::OpTypeFunction, type, type, type, type, type);
	state.indirect_format_function = state.builder.AllocateId();
	const auto format = state.builder.AllocateId();
	const auto selector = state.builder.AllocateId();
	const auto component = state.builder.AllocateId();
	const auto raw = state.builder.AllocateId();
	state.builder.AddName(state.indirect_format_function, "convert_indirect_buffer_format");
	state.builder.AddFunction(spv::OpFunction, type, state.indirect_format_function,
	                          spv::FunctionControlMaskNone, function_type);
	state.builder.AddFunction(spv::OpFunctionParameter, type, format);
	state.builder.AddFunction(spv::OpFunctionParameter, type, selector);
	state.builder.AddFunction(spv::OpFunctionParameter, type, component);
	state.builder.AddFunction(spv::OpFunctionParameter, type, raw);
	EmitLabel(state, state.builder.AllocateId());
	const auto result = EmitIndexSwitch(
	    state, format, format_count, TypeU32(state), [&](uint32_t format) {
		    const auto info = Format::GetFormatInfo(static_cast<Prospero::BufferFormat>(format));
		    if (info.type == Format::ComponentType::Unknown) return ConstantU32(state, 0);
		    const auto constant = Select(
		        state, TypeU32(state),
		        Binary(state, spv::OpIEqual, TypeBool(state), selector, ConstantU32(state, 1)),
		        FormattedConstant(ctx, info, FormattedSourceKind::One), ConstantU32(state, 0));
		    return EmitValueOrDefaultIfCondition(
		        state, Binary(state, spv::OpUGreaterThanEqual, TypeBool(state), selector,
		                      ConstantU32(state, 4)),
		        TypeU32(state), constant, [&]() {
			        const auto emit_component = [&](uint32_t component) {
				        return LoadFormattedComponent(
				            ctx, info, {FormattedSourceKind::Memory, component},
				            [&](uint32_t) { return raw; },
				            [&](uint32_t, uint32_t bits) {
					            return Binary(state, spv::OpBitwiseAnd, TypeU32(state), raw,
					                          ConstantU32(state, bits == 8u ? 0xffu : 0xffffu));
				            });
			        };
			        if (!info.packed_bitfield) return emit_component(0u);
			        return EmitIndexSwitch(state, component, info.component_count, TypeU32(state),
			                               emit_component);
		        });
	    });
	state.builder.AddFunction(spv::OpReturnValue, result);
	state.builder.AddFunction(spv::OpFunctionEnd);
}

} // namespace

uint32_t GetBdaPointer(EmitterState& state, uint32_t address) {
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpFunctionCall, TypeU64(state), result,
	                          state.bda_pointer_function, address);
	return result;
}

void DefineBdaCrossingFunctions(ValueEmitContext& ctx) {
	auto& state = ctx.state;
	for (const auto& [key, function]: state.bda_crossing_functions) {
		const auto [scalar, count] = key;
		const auto result_type = BdaGroupResultType(state, count);
		const auto signature = state.builder.Type(spv::OpTypeFunction, result_type, TypeU64(state));
		const auto name = std::string(scalar ? "bda_crossing_scalar_" : "bda_crossing_vector_") + std::to_string(count);
		state.builder.AddName(function, name.c_str());
		state.builder.AddFunction(spv::OpFunction, result_type, function, spv::FunctionControlDontInlineMask, signature);
		const auto address = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpFunctionParameter, TypeU64(state), address);
		EmitLabel(state, state.builder.AllocateId());
		const auto words = LoadCrossingGroup(ctx, address, scalar, count);
		uint32_t   result = 0;
		if (count == 1u) {
			result = words[0];
		} else {
			result = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpCompositeConstruct, result_type, result, std::span<const uint32_t>(words));
		}
		state.builder.AddFunction(spv::OpReturnValue, result);
		state.builder.AddFunction(spv::OpFunctionEnd);
	}
}

void DefineIndirectBufferLoads(ValueEmitContext& ctx) {
	auto& state = ctx.state;
	for (const auto* block: state.program.blocks) {
		for (const auto& inst: *block) {
			const auto components = IR::BufferComponentCount(inst.GetOpcode());
			if (components == 0u || inst.GetOpcode() == IR::ValueOpcode::ReadConstBuffer) continue;
			const auto& memory = ctx.Memory(inst);
			if (memory.kind != IR::ResourceKind::IndirectBuffer ||
			    !memory.SupportsIndirectBufferLoad(inst.GetOpcode())) continue;
			auto [entry, inserted] = state.indirect_buffer_load_functions.try_emplace(
			    IndirectBufferLoadKey(memory, components), 0u);
			if (!inserted) continue;
			if (memory.formatted && !memory.typed && state.indirect_format_function == 0u) {
				DefineIndirectBufferFormats(ctx);
			}
			const auto function = entry->second = state.builder.AllocateId();
			const auto type = TypeU32(state);
			const auto result_type = TypeU32Composite(state, components);
			const auto signature = state.builder.Type(
			    spv::OpTypeFunction, result_type, type, type, type, type, type, type, type, type);
			const auto name = "load_indirect_buffer_" + std::to_string(memory.data_bits) + "x" +
			                  std::to_string(components) + (memory.coherent ? "_coherent" : "") +
			                  (memory.formatted ? "_formatted" : "");
			state.builder.AddName(function, name.c_str());
			state.builder.AddFunction(spv::OpFunction, result_type, function,
			                          spv::FunctionControlMaskNone, signature);
			std::array<uint32_t, 8> args;
			for (auto& arg: args) {
				arg = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpFunctionParameter, type, arg);
			}
			EmitLabel(state, state.builder.AllocateId());
			const auto buffer = PrepareIndirectBuffer(state, args);
			const auto result = memory.typed ? LoadIndirectTyped(ctx, buffer, memory, components)
			    : memory.formatted ? LoadIndirectFormatted(ctx, buffer, components, memory.coherent)
			    : LoadIndirectBuffer(ctx, buffer, memory.data_bits, components, memory.coherent);
			state.builder.AddFunction(spv::OpReturnValue, result);
			state.builder.AddFunction(spv::OpFunctionEnd);
		}
	}
}

void DefineGetBdaPointer(EmitterState& state) {
	if (!state.program.info.uses_dma) {
		return;
	}
	const auto type            = TypeU64(state);
	const auto function_type   = state.builder.Type(spv::OpTypeFunction, type, type);
	state.bda_pointer_function = state.builder.AllocateId();
	const auto address         = state.builder.AllocateId();
	const auto entry_label     = state.builder.AllocateId();
	state.builder.AddName(state.bda_pointer_function, "get_bda_pointer");
	state.builder.AddFunction(spv::OpFunction, type, state.bda_pointer_function,
	                          spv::FunctionControlMaskNone, function_type);
	state.builder.AddFunction(spv::OpFunctionParameter, type, address);
	EmitLabel(state, entry_label);

	const auto page          = BdaPageIndex(state, address);
	const auto entry_pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, TypeStorageBufferElementPointer(state, 64),
	                          entry_pointer, state.bda_pagetable_variable, ConstantU32(state, 0),
	                          page);
	const auto entry = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, type, entry, entry_pointer);
	const auto unbacked =
	    Binary(state, spv::OpIEqual, TypeBool(state), entry, ConstantU64(state, 0));
	const auto fault_label = state.builder.AllocateId();
	const auto merge_label = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpSelectionMerge, merge_label, spv::SelectionControlMaskNone);
	state.builder.AddFunction(spv::OpBranchConditional, unbacked, fault_label, merge_label);

	EmitLabel(state, fault_label);
	RecordBdaFault(state, page);
	state.builder.AddFunction(spv::OpReturnValue, ConstantU64(state, 0));

	EmitLabel(state, merge_label);
	const auto offset = Binary(state, spv::OpBitwiseAnd, type, address,
	                           ConstantU64(state, BufferCache::CACHING_PAGESIZE - 1));
	state.builder.AddFunction(spv::OpReturnValue, Binary(state, spv::OpIAdd, type, entry, offset));
	state.builder.AddFunction(spv::OpFunctionEnd);
}

uint32_t EmitAtomic32(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto& mem = ctx.Memory(inst);
	return EmitAtomicAccess(ctx, inst, mem, [&](uint32_t pointer) {
		const auto scope =
		    mem.kind == IR::ResourceKind::Lds ? spv::ScopeWorkgroup : spv::ScopeDevice;
		const auto old = EmitAtomicOperation(ctx, inst, pointer, scope);
		EmitAtomicMemoryBarrier(ctx.state, mem.kind);
		return old;
	});
}

uint32_t EmitBufferAtomic64(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto& mem   = ctx.Memory(inst);
	auto&       state = ctx.state;
	return EmitValueOrDefaultIfCondition(
	    state, ctx.Arg(inst, inst.NumArgs() - 1), TypeU64(state), ConstantU64(state, 0), [&]() {
		    const auto resource =
		        PrepareStorageBufferResourceAccess(state, mem, state.storage_buffers[3]);
		    const auto byte_address = ByteAddress(ctx, inst, mem);
		    const auto index = Binary(state, spv::OpShiftRightLogical, TypeU32(state), byte_address,
		                              ConstantU32(state, 3u));
		    return EmitValueOrDefaultIfCondition(
		        state, EmitMemoryElementInBounds(state, resource, index), TypeU64(state),
		        ConstantU64(state, 0), [&]() {
			        const auto pointer = EmitStorageBufferElementPointer(
			            state, resource, index, TypeStorageBufferElementPointer(state, 64));
			        const auto old = EmitAtomicOperation(ctx, inst, pointer, spv::ScopeDevice);
			        EmitAtomicMemoryBarrier(state, mem.kind);
			        return old;
		        });
	    });
}

void EmitSharedAtomic64(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	const auto& mem = ctx.Memory(inst);
	EnsureLdsStorage(state);
	const auto address = Binary(state, spv::OpBitwiseAnd, TypeU32(state),
	                            ByteAddress(ctx, inst, mem), ConstantU32(state, 0xfff8u));
	const auto index = Binary(state, spv::OpShiftRightLogical, TypeU32(state), address,
	                          ConstantU32(state, 3u));
	const auto in_bounds = Binary(state, spv::OpULessThan, TypeBool(state), index,
	                              ConstantU32(state, LdsDwordCount(state) / 2u));
	const auto active = EmitLogicalAndBool(state, ctx.Arg(inst, inst.NumArgs() - 1), in_bounds);
	const auto emit = [&]() {
		auto native_index = index;
		auto semantics = spv::MemorySemanticsWorkgroupMemoryMask;
		if (state.lds_storage_class == spv::StorageClassStorageBuffer) {
			native_index = EmitAddU32(state, index, EmitBinaryU32(
			    state, spv::OpShiftRightLogical, state.lds_base_dwords, ConstantU32(state, 1)));
			semantics = spv::MemorySemanticsUniformMemoryMask;
		}
		const auto pointer = state.builder.AllocateId();
		state.builder.AddFunction(
		    spv::OpAccessChain, TypePointer(state, state.lds_storage_class, TypeU64(state)),
		    pointer, state.lds_u64_variable, ConstantU32(state, 0), native_index);
		const auto old = state.builder.AllocateId();
		const auto opcode = SpirvAtomicOpcode(inst.GetOpcode());
		const auto scope = ConstantU32(state, spv::ScopeWorkgroup);
		const auto acquire_release =
		    ConstantU32(state, spv::MemorySemanticsAcquireReleaseMask | semantics);
		if (opcode == spv::OpAtomicCompareExchange) {
			// RDNA2 DS compares DATA and stores DATA2, opposite to BUFFER atomics.
			state.builder.AddFunction(
			    opcode, TypeU64(state), old, pointer, scope, acquire_release,
			    ConstantU32(state, spv::MemorySemanticsAcquireMask | semantics),
			    ctx.Arg(inst, 2), ctx.Arg(inst, 1));
		} else {
			state.builder.AddFunction(opcode, TypeU64(state), old, pointer, scope,
			                          acquire_release, ctx.Arg(inst, 1));
		}
		return old;
	};
	if (inst.HasUses()) {
		ctx.Define(inst, EmitValueOrDefaultIfCondition(
		    state, active, TypeU64(state), ConstantU64(state, 0), emit));
	} else {
		EmitIfCondition(state, active, emit);
	}
}

uint32_t EmitBufferFloatAtomic(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto& mem       = ctx.Memory(inst);
	const bool  max_value = inst.GetOpcode() == IR::ValueOpcode::BufferAtomicFMax32;
	return EmitAtomicUpdate(ctx, inst, mem,
	                        [max_value](EmitterState& state, uint32_t old, uint32_t value) {
		                        return EmitFloatAtomicReplacement(state, old, value, max_value);
	                        });
}

void EmitSharedFloatAtomic(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto& mem       = ctx.Memory(inst);
	const bool  max_value = inst.GetOpcode() == IR::ValueOpcode::SharedAtomicFMax32;
	EmitAtomicUpdate(ctx, inst, mem,
	                 [max_value](EmitterState& state, uint32_t old, uint32_t value) {
		                 return EmitDsFloatAtomicReplacement(state, old, value, max_value);
	                 });
}

uint32_t EmitAppendConsume(ValueEmitContext& ctx, const IR::Inst& inst) {
	const bool append = inst.GetOpcode() == IR::ValueOpcode::DataAppend;
	auto&      state  = ctx.state;
	if (ctx.half == 1) {
		return ctx.other_half->Def(IR::Value(const_cast<IR::Inst*>(&inst)));
	}
	const auto mem           = ctx.Memory(inst);
	const auto offset        = mem.offset & 0xfffcu;
	auto       address       = ConstantU32(state, offset);
	uint32_t   region_bounds = 0;
	if (mem.kind == IR::ResourceKind::Gds) {
		const auto m0 = ctx.Arg(inst, 0);
		const auto base =
		    Binary(state, spv::OpShiftRightLogical, TypeU32(state), m0, ConstantU32(state, 16));
		const auto size =
		    Binary(state, spv::OpBitwiseAnd, TypeU32(state), m0, ConstantU32(state, 0xffffu));
		address = Binary(state, spv::OpIAdd, TypeU32(state), base, address);
		// The entire M0 region must fit the PS5's 48 KiB GDS partition.
		region_bounds = AndCondition(
		    state, Binary(state, spv::OpULessThan, TypeBool(state),
		                  ConstantU32(state, offset + 3u), size),
		    Binary(state, spv::OpULessThanEqual, TypeBool(state),
		           Binary(state, spv::OpIAdd, TypeU32(state), base, size),
		           ConstantU32(state, 0xc000u)));
	}
	const auto index =
	    Binary(state, spv::OpShiftRightLogical, TypeU32(state), address, ConstantU32(state, 2));
	const auto access = PrepareMemoryResourceAccess(state, mem);
	// Elect and count from the guest EXEC words, which V_MBCNT also ranks lanes by.
	const auto low   = ctx.Arg(inst, 1);
	const auto high  = ctx.Arg(inst, 2);
	const auto count = Binary(state, spv::OpIAdd, TypeU32(state),
	                          Unary(state, spv::OpBitCount, TypeU32(state), low),
	                          Unary(state, spv::OpBitCount, TypeU32(state), high));
	const auto mask  = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeConstruct, TypeU32Vector(state, 4), mask, low, high,
	                          ConstantU32(state, 0), ConstantU32(state, 0));
	const auto first = ctx.FirstLane(mask);
	const auto source_lane =
	    state.lane_count == 2
	        ? Binary(state, spv::OpBitwiseAnd, TypeU32(state), first, ConstantU32(state, 31))
	        : first;
	const auto is_first       = Binary(state, spv::OpIEqual, TypeBool(state),
	                                   EmitSubgroupLocalInvocationId(state), source_lane);
	auto bounds = EmitMemoryElementInBounds(state, access, index);
	if (mem.kind == IR::ResourceKind::Gds) {
		bounds = AndCondition(state, bounds, region_bounds);
	}
	const auto condition = AndCondition(
	    state, is_first,
	    AndCondition(state,
	                 Binary(state, spv::OpINotEqual, TypeBool(state), count, ConstantU32(state, 0)),
	                 bounds));
	const auto atomic = EmitValueOrZeroIfCondition(state, condition, [&]() {
		const auto value = state.builder.AllocateId();
		state.builder.AddFunction(append ? spv::OpAtomicIAdd : spv::OpAtomicISub, TypeU32(state),
		                          value, EmitMemoryElementPointer(state, access, index),
		                          ConstantU32(state, mem.kind == IR::ResourceKind::Gds
		                                                 ? spv::ScopeDevice
		                                                 : spv::ScopeWorkgroup),
		                          ConstantU32(state, spv::MemorySemanticsMaskNone), count);
		return value;
	});
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpGroupNonUniformShuffle, TypeU32(state), result,
	                          ConstantU32(state, spv::ScopeSubgroup), atomic, source_lane);
	return result;
}

uint32_t EmitReadConst(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	if (state.flattened_srt_variable == 0) {
		ctx.Fail(inst, "requires the flattened SRT descriptor");
	}
	const auto pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, TypeStorageBufferElementPointer(state), pointer,
	                          state.flattened_srt_variable, ConstantU32(state, 0),
	                          ctx.Arg(inst, 1));
	return EmitNative<spv::OpLoad, IR::Type::U32>(state, pointer);
}

void EmitReadConstBuffer(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto mem = ctx.Memory(inst);
	if (mem.planning_only) return;
	if (mem.kind == IR::ResourceKind::IndirectBuffer) {
		ctx.Define(inst, LoadIndirectScalarBuffer(ctx, inst));
		return;
	}
	auto& state        = ctx.state;
	mem.kind           = IR::ResourceKind::ScalarBuffer;
	const auto offset = inst.Arg(1).Resolve();
	auto       index  = offset.IsImmediate()
	                        ? ConstantU32(state, (offset.U32() >> 2u) + (mem.offset >> 2u))
	                        : Binary(state, spv::OpShiftRightLogical, TypeU32(state),
	                                 ctx.Arg(inst, 1), ConstantU32(state, 2));
	if (!offset.IsImmediate() && mem.offset >= 4u) {
		index = Binary(state, spv::OpIAdd, TypeU32(state), index, ConstantU32(state, mem.offset >> 2u));
	}
	const auto access    = PrepareMemoryResourceAccess(state, mem);
	// Scalar buffer addressing aligns the base and each offset independently.
	auto element =
	    ShaderAlignedBufferOffsets()
	        ? index
	        : Binary(state, spv::OpIAdd, TypeU32(state), index,
	                 Binary(state, spv::OpShiftRightLogical, TypeU32(state), access.byte_offset,
	                        ConstantU32(state, 2)));
	const bool robust_const =
	    (RobustSpillEligible(state, mem.kind) && ShaderRobustConstReads()) || ShaderSkipBoundsChecks();
	// The device computes byte offsets in 32 bits, so elements from 2^30 on would wrap back into
	// the range; the host prefix adds at most 63.
	constexpr uint32_t last_element = UINT32_MAX >> 2u;
	if ((state.profile.robust_buffer_access || robust_const) &&
	    (!offset.IsImmediate() || (offset.U32() >> 2u) + (mem.offset >> 2u) > last_element - 63u)) {
		element = EmitGlsl<GLSLstd450UMin, IR::Type::U32>(state, element,
		                                                  ConstantU32(state, last_element));
	}
	const auto condition =
	    robust_const ? ConstantBool(state, true) : EmitStorageElementInBounds(state, access, element);
	ctx.Define(inst, EmitValueOrZeroIfCondition(state, condition, [&]() {
		           return EmitNative<spv::OpLoad, IR::Type::U32>(
		               state, EmitMemoryElementPointer(state, access, element));
	           }));
}

uint32_t EmitLoadDeviceAddressU32(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	return EmitValueOrZeroIfCondition(state, ctx.Arg(inst, 3), [&]() {
		const auto address = Binary(
		    state, spv::OpIAdd, TypeU64(state), PackU64(state, ctx.Arg(inst, 0), ctx.Arg(inst, 1)),
		    Unary(state, spv::OpUConvert, TypeU64(state), ctx.Arg(inst, 2)));
		const auto value = state.builder.AllocateId();
		state.builder.AddFunction(
		    spv::OpLoad, TypeU32(state), value,
		    Unary(state, spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), address),
		    spv::MemoryAccessAlignedMask, 4u);
		return value;
	});
}

uint32_t EmitGetBufferResourceIndex(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto& buffer = ctx.state.program.info.buffers.at(inst.Flags<uint32_t>());
	if (buffer.indirect_resources.empty()) return ConstantU32(ctx.state, 0u);
	return EmitIndirectResourceIndex(ctx.state, ctx.Arg(inst, 0), buffer.indirect_mapping_offset,
	                                 buffer.indirect_search_iterations, UINT32_MAX);
}

void EmitLoadMemory(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto  op  = inst.GetOpcode();
	const auto& mem = ctx.Memory(inst);
	if (op == IR::ValueOpcode::LoadAddressU32 && mem.planning_only) return;
	const auto buffer_components = IR::BufferComponentCount(op);
	const auto shared_components = IR::SharedComponentCount(op);
	const auto address_info      = IR::AddressOpcodeInfoOf(op);
	uint32_t   value;
	if (mem.kind == IR::ResourceKind::FlatLocal)
		value = LoadLocalFlat(ctx, inst);
	else if (buffer_components > 1u ||
	         (buffer_components == 1u && mem.kind == IR::ResourceKind::IndirectBuffer) ||
	         (op == IR::ValueOpcode::LoadBufferU32 && mem.formatted))
		value = LoadBuffer(ctx, inst, buffer_components);
	else if (shared_components > 1u)
		value = LoadWideShared(ctx, inst, shared_components);
	else if (const auto grouped = BdaGroupable(ctx, inst) ? LoadGroupedBda(ctx, inst) : 0u;
	         grouped != 0u)
		value = grouped;
	else if (mem.kind == IR::ResourceKind::ScalarAddress)
		value = LoadBdaDword(ctx, GuestAddress(ctx, inst, mem));
	else if (address_info.access == IR::AddressAccess::Read &&
	         mem.kind != IR::ResourceKind::Scratch)
		value = LoadBda(ctx, GuestAddress(ctx, inst, mem), ctx.Arg(inst, inst.NumArgs() - 1),
		                address_info.data_bits, mem.coherent);
	else if (inst.GetType() == IR::Type::U8)
		value = LoadSubword(ctx, inst, mem, 8);
	else if (inst.GetType() == IR::Type::U16)
		value = LoadSubword(ctx, inst, mem, 16);
	else
		value = LoadWord(ctx, inst, mem);
	ctx.Define(inst, value);
}

void EmitStoreMemory(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto  op                = inst.GetOpcode();
	const auto& mem               = ctx.Memory(inst);
	const auto  buffer_components = IR::BufferComponentCount(op);
	const auto  shared_components = IR::SharedComponentCount(op);
	const auto  type              = inst.Arg(inst.NumArgs() - 2).GetType();
	if (mem.kind == IR::ResourceKind::FlatLocal)
		StoreLocalFlat(ctx, inst);
	else if (mem.kind == IR::ResourceKind::IndirectBuffer)
		StoreIndirectBuffer(ctx, inst, std::max(buffer_components, 1u));
	else if (buffer_components > 1u)
		StoreBuffer(ctx, inst, buffer_components);
	else if (shared_components > 1u)
		StoreWideShared(ctx, inst, shared_components);
	else if (op == IR::ValueOpcode::StoreBufferU32 && mem.formatted)
		StoreBuffer(ctx, inst, 1u);
	else if (type == IR::Type::U8)
		StoreSubword(ctx, inst, mem, 8);
	else if (type == IR::Type::U16)
		StoreSubword(ctx, inst, mem, 16);
	else
		StoreWord(ctx, inst, mem);
}

uint32_t EmitSharedIncDec(ValueEmitContext& ctx, const IR::Inst& inst) {
	const bool increment = inst.GetOpcode() == IR::ValueOpcode::SharedAtomicInc32;
	if (UniformAtomicLoops()) {
		// KYTY_UNIFORM_ATOMIC_LOOPS (shader.h): with the limit 0xffffffff the wrap is the plain u32 one.
		const auto limit = IR::ResolveActiveU32(inst.Arg(inst.NumArgs() - 2).Resolve(),
		                                        inst.Arg(inst.NumArgs() - 1).Resolve());
		if (limit.IsImmediate() && limit.U32() == 0xffffffffu) {
			const auto& mem = ctx.Memory(inst);
			return EmitAtomicAccess(ctx, inst, mem, [&](uint32_t pointer) {
				const auto old = ctx.state.builder.AllocateId();
				ctx.state.builder.AddFunction(
				    increment ? spv::OpAtomicIIncrement : spv::OpAtomicIDecrement, TypeU32(ctx.state), old, pointer,
				    ConstantU32(ctx.state, mem.kind == IR::ResourceKind::Lds ? spv::ScopeWorkgroup : spv::ScopeDevice),
				    ConstantU32(ctx.state, spv::MemorySemanticsMaskNone));
				EmitAtomicMemoryBarrier(ctx.state, mem.kind);
				return old;
			});
		}
	}
	const auto replacement = increment ? AtomicIncrement : AtomicDecrement;
	return EmitAtomicUpdate(ctx, inst, ctx.Memory(inst), replacement);
}

void EmitSharedAtomicMaskedOr32(ValueEmitContext& ctx, const IR::Inst& inst) {
	const auto keep = Unary(ctx.state, spv::OpNot, TypeU32(ctx.state), ctx.Arg(inst, 1));
	EmitAtomicUpdate(ctx, inst, ctx.Memory(inst),
	                 [keep](EmitterState& state, uint32_t old, uint32_t value) {
		                 return Binary(state, spv::OpBitwiseOr, TypeU32(state),
		                               Binary(state, spv::OpBitwiseAnd, TypeU32(state), old, keep), value);
	                 });
}

uint32_t EmitSwizzleU32(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	state.builder.AddFunction(spv::OpStore, ctx.scratch_u32_variable, ctx.Arg(inst, 0));
	const auto source = EmitNative<spv::OpLoad, IR::Type::U32>(state, ctx.scratch_u32_variable);
	const auto target = EmitDsSwizzleTargetLane(state, EmitSubgroupLocalInvocationId(state),
	                                            inst.Arg(1).IsImmediate() ? inst.Arg(1).U32() : 0);
	return EmitDsMaskedLaneRead(state, source, target, ctx.Arg(inst, 2));
}

uint32_t EmitPermuteU32(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state   = ctx.state;
	auto       lane    = EmitSubgroupLocalInvocationId(state);
	if (state.lane_count == 2) {
		lane = Binary(state, spv::OpBitwiseAnd, TypeU32(state), lane, ConstantU32(state, 31));
	}
	const auto address = ctx.Arg(inst, 1);
	const auto word    = Binary(state, spv::OpShiftRightLogical, TypeU32(state), lane,
	                            ConstantU32(state, 5));
	const auto ballot_word = [&](uint32_t predicate) {
		const auto ballot = state.builder.AllocateId();
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpGroupNonUniformBallot, TypeU32Vector(state, 4), ballot,
		                          ConstantU32(state, spv::ScopeSubgroup), predicate);
		state.builder.AddFunction(spv::OpVectorExtractDynamic, TypeU32(state), result, ballot, word);
		return result;
	};
	// RDNA2 permutes independently within each 32-lane half. Intersect the source
	// address bit ballots to find this destination's enabled writers without LDS.
	auto writers = ballot_word(ctx.Arg(inst, 2));
	for (uint32_t bit = 0; bit < 5; ++bit) {
		const auto address_bit = Binary(state, spv::OpBitwiseAnd, TypeU32(state), address,
		                                ConstantU32(state, 1u << (bit + 2)));
		const auto mask = ballot_word(Binary(state, spv::OpINotEqual, TypeBool(state),
		                                      address_bit, ConstantU32(state, 0)));
		const auto lane_bit = Binary(state, spv::OpBitwiseAnd, TypeU32(state), lane,
		                             ConstantU32(state, 1u << bit));
		const auto selected = Select(
		    state, TypeU32(state),
		    Binary(state, spv::OpINotEqual, TypeBool(state), lane_bit, ConstantU32(state, 0)),
		    mask, Unary(state, spv::OpNot, TypeU32(state), mask));
		writers = Binary(state, spv::OpBitwiseAnd, TypeU32(state), writers, selected);
	}
	const auto active = Binary(state, spv::OpINotEqual, TypeBool(state), writers,
	                           ConstantU32(state, 0));
	const auto base = Binary(state, spv::OpBitwiseAnd, TypeU32(state), lane,
	                         ConstantU32(state, ~31u));
	const auto source = Select(state, TypeU32(state), active,
	                           Binary(state, spv::OpBitwiseOr, TypeU32(state), base,
	                                  EmitFindUMsb32(state, writers)), lane);
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpGroupNonUniformShuffle, TypeU32(state), result,
	                          ConstantU32(state, spv::ScopeSubgroup), ctx.Arg(inst, 0), source);
	return Select(state, TypeU32(state), active, result, ConstantU32(state, 0));
}

uint32_t EmitBpermuteU32(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state  = ctx.state;
	const auto source = ctx.Arg(inst, 0);
	const auto index  = Binary(state, spv::OpBitwiseAnd, TypeU32(state),
	                           Binary(state, spv::OpShiftRightLogical, TypeU32(state),
	                                  ctx.Arg(inst, 1), ConstantU32(state, 2)),
	                           ConstantU32(state, 31));
	const auto base   = Binary(state, spv::OpBitwiseAnd, TypeU32(state),
	                           EmitSubgroupLocalInvocationId(state), ConstantU32(state, ~31u));
	const auto target = Binary(state, spv::OpBitwiseOr, TypeU32(state), base, index);
	return EmitDsMaskedLaneRead(state, source, target, ctx.Arg(inst, 2));
}

uint32_t EmitRegArrayLoad(ValueEmitContext& ctx, const IR::Inst& inst) {
	return EmitNative<spv::OpLoad, IR::Type::U32>(ctx.state, RegArrayElement(ctx, inst));
}

void EmitRegArrayStore(ValueEmitContext& ctx, const IR::Inst& inst) {
	ctx.state.builder.AddFunction(spv::OpStore, RegArrayElement(ctx, inst), ctx.Def(inst.Arg(2)));
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter

#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"

#include "common/assert.h"
#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInternal.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <queue>
#include <unordered_map>
#include <unordered_set>

namespace Libs::Graphics::ShaderRecompiler::Spirv {

namespace {

[[noreturn]] void Fail(const IR::Program& program, const char* reason) {
	EXIT("SPIR-V validation failed: hash=0x%016" PRIx64 " stage=%u reason=%s\n",
	     program.shader_hash, static_cast<unsigned>(program.stage), reason);
	std::abort();
}

uint32_t ImmediateU32OrMax(const IR::Value& value) {
	return value.IsImmediate() && value.GetType() == IR::Type::U32 ? value.U32() : UINT32_MAX;
}

// Bytes a shared operation touches from its address (whole dwords: subword accesses read and
// write the containing dword).
uint32_t SharedAccessBytes(IR::ValueOpcode opcode) {
	switch (opcode) {
		case IR::ValueOpcode::LoadSharedU32x2:
		case IR::ValueOpcode::WriteSharedU32x2: return 8u;
		case IR::ValueOpcode::LoadSharedU32x3:
		case IR::ValueOpcode::WriteSharedU32x3: return 12u;
		case IR::ValueOpcode::LoadSharedU32x4:
		case IR::ValueOpcode::WriteSharedU32x4: return 16u;
		default: return 4u;
	}
}

} // namespace

bool Emitter::MatchLaneSlotLdsAddress(IR::Value address, uint32_t& constant) {
	constant = 0;
	for (int depth = 0; depth < 8; depth++) {
		const auto* inst = address.Resolve().TryInstruction();
		if (inst == nullptr) {
			return false;
		}
		switch (inst->GetOpcode()) {
			case IR::ValueOpcode::IAdd32: {
				const auto lhs = inst->Arg(0).Resolve();
				const auto rhs = inst->Arg(1).Resolve();
				if (const auto value = ImmediateU32OrMax(rhs); value != UINT32_MAX) {
					constant += value;
					address = lhs;
				} else if (const auto value2 = ImmediateU32OrMax(lhs); value2 != UINT32_MAX) {
					constant += value2;
					address = rhs;
				} else {
					return false;
				}
				break;
			}
			case IR::ValueOpcode::ShiftLeftLogical32: {
				const auto* lane = inst->Arg(0).Resolve().TryInstruction();
				return ImmediateU32OrMax(inst->Arg(1).Resolve()) == 2u && lane != nullptr &&
				       lane->GetOpcode() == IR::ValueOpcode::LaneId;
			}
			default: return false;
		}
	}
	return false;
}

namespace {

// Decides ShaderInfo::function_lds_lane_slots once every instruction is known.
void AnalyzeLaneSlotLds(IR::Program& program) {
	auto& info                   = program.info;
	info.function_lds_lane_slots = false;
	info.function_lds_dwords     = 0;
	if (!info.function_lds || info.shared_int64_atomics || !ShaderLdsLaneSlots()) {
		return;
	}
	uint32_t end = 0;
	for (const auto* block: program.blocks) {
		for (const auto& inst: *block) {
			const auto address_access = IR::AddressOpcodeInfoOf(inst.GetOpcode()).access;
			if (address_access != IR::AddressAccess::None &&
			    program.memory_info[inst.Flags<IR::MemoryFlags>().index].kind ==
			        IR::ResourceKind::FlatLocal) {
				return; // FLAT addresses reach LDS through the shared aperture
			}
			const auto shared_access = IR::SharedAccessOf(inst.GetOpcode());
			if (shared_access == IR::SharedAccess::None) {
				continue;
			}
			const auto& memory = program.memory_info[inst.Flags<IR::MemoryFlags>().index];
			if (memory.kind != IR::ResourceKind::Lds) {
				continue;
			}
			uint32_t constant = 0;
			if (shared_access == IR::SharedAccess::Append || shared_access == IR::SharedAccess::Consume ||
			    !Emitter::MatchLaneSlotLdsAddress(inst.Arg(0), constant)) {
				return;
			}
			end = std::max(end, ((constant + memory.offset) & 0xffffu) + SharedAccessBytes(inst.GetOpcode()));
		}
	}
	// The slots must fit the array the general path uses (8192 dwords).
	if (end == 0 || end > 0x8000u) {
		return;
	}
	info.function_lds_lane_slots = true;
	info.function_lds_dwords     = (end + 3u) / 4u;
}

bool IsBallotBranchCondition(CFG::BranchCondition kind) {
	return kind == CFG::BranchCondition::ExecZero || kind == CFG::BranchCondition::ExecNonZero ||
	       kind == CFG::BranchCondition::VccZero || kind == CFG::BranchCondition::VccNonZero;
}

bool IsZeroBranchCondition(CFG::BranchCondition kind) {
	return kind == CFG::BranchCondition::ExecZero || kind == CFG::BranchCondition::VccZero ||
	       kind == CFG::BranchCondition::SccZero;
}

// Classifies LDS operations for multi-wave64 lockstep hazard checks (bit 0: Read, 1: Write, 2: Atomic).
uint8_t ClassifyLdsHazardOp(const IR::Program& program, const IR::Inst& inst) {
	const auto op = inst.GetOpcode();
	if (const auto shared = IR::SharedAccessOf(op); shared != IR::SharedAccess::None) {
		if (program.memory_info[inst.Flags<IR::MemoryFlags>().index].kind != IR::ResourceKind::Lds) {
			return 0u;
		}
		if (shared == IR::SharedAccess::Read) return 1u;
		if (shared == IR::SharedAccess::Write) return 2u;
		return 4u;
	}
	if (const auto addr = IR::AddressOpcodeInfoOf(op).access; addr != IR::AddressAccess::None) {
		if (program.memory_info[inst.Flags<IR::MemoryFlags>().index].kind !=
		    IR::ResourceKind::FlatLocal) {
			return 0u;
		}
		return addr == IR::AddressAccess::Read ? 1u : 2u;
	}
	return 0u;
}

// Monotone fixed-point memo with provisional cycle tracking (never caches a provisional `true`
// if an enclosing Phi cycle later evaluates to `false`).
struct AnalysisMemo {
	std::unordered_map<uint64_t, bool> final;
	std::unordered_map<uint64_t, bool> provisional;
	std::vector<uint64_t>              trail;

	void Begin() {
		provisional.clear();
		trail.clear();
	}
	void Commit() {
		for (const auto key: trail) final[key] = true;
		Begin();
	}
	int Find(uint64_t key) const {
		if (const auto it = final.find(key); it != final.end()) return it->second ? 1 : 0;
		return provisional.contains(key) ? 1 : -1;
	}
	void Yes(uint64_t key) {
		provisional[key] = true;
		trail.push_back(key);
	}
	void No(uint64_t key, size_t mark) {
		for (size_t i = mark; i < trail.size(); ++i) provisional.erase(trail[i]);
		trail.resize(mark);
		provisional.erase(key);
		final[key] = false;
	}
};

bool IsWorkgroupUniformRec(const IR::Program& program, IR::Value value, bool allow_phi_and_condref,
                           AnalysisMemo& memo) {
	value = value.Resolve();
	if (value.IsImmediate()) return true;
	const auto* inst = value.TryInstruction();
	if (inst == nullptr) return true;
	const uint64_t key = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(inst));
	if (const int known = memo.Find(key); known >= 0) return known != 0;
	const size_t mark = memo.trail.size();
	memo.provisional[key] = false;
	auto finish = [&](bool ok) {
		if (ok) {
			memo.Yes(key);
		} else {
			memo.No(key, mark);
		}
		return ok;
	};
	using Op = IR::ValueOpcode;
	const auto op = inst->GetOpcode();
	switch (op) {
		case Op::GetBuiltin: {
			const auto kind = static_cast<IR::StageInputKind>(inst->Arg(0).U32());
			return finish(kind == IR::StageInputKind::WorkgroupId ||
			              kind == IR::StageInputKind::NumWorkgroups);
		}
		case Op::GetUserData:
		case Op::GetDispatchThreadExtent:
		case Op::GetShaderBase:
		case Op::GetSrtResource:
		case Op::GetBufferResource:
		case Op::GetAddressResource:
		case Op::GetImageResource:
		case Op::GetSamplerResource: return finish(true);
		case Op::ReadConst:
		case Op::ReadConstBuffer:
			if (program.info.coherent_buffers) return finish(false);
			break;
		case Op::LoadAddressU32:
			if (program.info.coherent_buffers ||
			    program.memory_info[inst->Flags<IR::MemoryFlags>().index].kind !=
			        IR::ResourceKind::ScalarAddress) {
				return finish(false);
			}
			break;
		case Op::ConditionRef: {
			const auto kind = inst->Flags<CFG::BranchCondition>();
			if (kind == CFG::BranchCondition::ScalarInstruction) {
				return finish(
				    IsWorkgroupUniformRec(program, inst->Arg(0), allow_phi_and_condref, memo));
			}
			if (allow_phi_and_condref) {
				return finish(true);
			}
			return finish(IsWorkgroupUniformRec(program, inst->Arg(0), false, memo));
		}
		case Op::Phi:
			if (!allow_phi_and_condref) return finish(false);
			break;
		case Op::LaneId:
		case Op::GetAttribute:
		case Op::GetAttributeF16:
		case Op::GetInterpolationParameter:
		case Op::GetVectorRegister:
		case Op::GetTessellationAttribute:
		case Op::GetThreadBitScalarRegister:
		case Op::GetScalarMaskTag:
		case Op::RegArrayLoad:
		case Op::ReadRealtimeClock: return finish(false);
		default:
			if (inst->MayHaveSideEffects() || IR::BufferAccessOf(op) != IR::BufferAccess::None ||
			    IR::SharedAccessOf(op) != IR::SharedAccess::None ||
			    IR::AddressOpcodeInfoOf(op).access != IR::AddressAccess::None ||
			    IR::ImageOpcodeInfoOf(op).access != IR::ImageAccess::None) {
				return finish(false);
			}
			break;
	}
	for (size_t i = 0; i < inst->NumArgs(); ++i) {
		if (!IsWorkgroupUniformRec(program, inst->Arg(i), allow_phi_and_condref, memo)) {
			return finish(false);
		}
	}
	return finish(true);
}

bool IsWorkgroupUniformValue(const IR::Program& program, IR::Value value, bool allow_phi_and_condref,
                             AnalysisMemo& memo) {
	memo.Begin();
	const bool ok = IsWorkgroupUniformRec(program, value, allow_phi_and_condref, memo);
	memo.Commit();
	return ok;
}

// Conservative monotone check: `value` (or its negation when `!positive`) is false wherever
// `lane_cond` (negated when `lane_negate`) is false.
bool ImpliesLaneConditionRec(IR::Value value, bool positive, IR::Value lane_cond, bool lane_negate,
                             AnalysisMemo& memo) {
	value = value.Resolve();
	if (value.IsImmediate()) {
		return value.GetType() == IR::Type::U1 && value.U1() != positive;
	}
	if (value == lane_cond) return positive != lane_negate;
	const auto* inst = value.TryInstruction();
	if (inst == nullptr) return false;
	const uint64_t key =
	    (static_cast<uint64_t>(reinterpret_cast<uintptr_t>(inst)) << 1u) | (positive ? 1u : 0u);
	if (const int known = memo.Find(key); known >= 0) return known != 0;
	const size_t mark = memo.trail.size();
	bool ok = false;
	switch (inst->GetOpcode()) {
		case IR::ValueOpcode::LogicalNot:
			ok = ImpliesLaneConditionRec(inst->Arg(0), !positive, lane_cond, lane_negate, memo);
			break;
		case IR::ValueOpcode::LogicalAnd:
		case IR::ValueOpcode::LogicalOr: {
			const bool any = (inst->GetOpcode() == IR::ValueOpcode::LogicalAnd) == positive;
			ok = ImpliesLaneConditionRec(inst->Arg(0), positive, lane_cond, lane_negate, memo);
			if (ok != any) {
				ok = ImpliesLaneConditionRec(inst->Arg(1), positive, lane_cond, lane_negate, memo);
			}
			break;
		}
		case IR::ValueOpcode::SelectU1:
			ok = ImpliesLaneConditionRec(inst->Arg(1), positive, lane_cond, lane_negate, memo) &&
			     ImpliesLaneConditionRec(inst->Arg(2), positive, lane_cond, lane_negate, memo);
			break;
		case IR::ValueOpcode::Phi:
			memo.provisional[key] = false;
			ok = true;
			for (size_t i = 0; i < inst->NumArgs() && ok; ++i) {
				ok = ImpliesLaneConditionRec(inst->Arg(i), positive, lane_cond, lane_negate, memo);
			}
			break;
		default: ok = false; break;
	}
	if (ok) {
		memo.Yes(key);
	} else {
		memo.No(key, mark);
	}
	return ok;
}

bool ImpliesLaneCondition(IR::Value value, bool positive, IR::Value lane_cond, bool lane_negate,
                          AnalysisMemo& memo) {
	memo.Begin();
	const bool ok = ImpliesLaneConditionRec(value, positive, lane_cond, lane_negate, memo);
	memo.Commit();
	return ok;
}

// Conservative check: `value` equals `old` whenever `lane_cond` (negated when `lane_negate`) is false.
bool MaskedByLaneConditionRec(IR::Value value, IR::Value old, IR::Value lane_cond, bool lane_negate,
                              AnalysisMemo& implies_memo, AnalysisMemo& masked_memo) {
	value = value.Resolve();
	if (value == old) return true;
	if (value.GetType() == IR::Type::U1 &&
	    ImpliesLaneCondition(value, true, lane_cond, lane_negate, implies_memo) &&
	    ImpliesLaneCondition(old, true, lane_cond, lane_negate, implies_memo)) {
		return true;
	}
	const auto* inst = value.IsImmediate() ? nullptr : value.TryInstruction();
	if (inst == nullptr) return false;
	const uint64_t key = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(inst));
	if (const int known = masked_memo.Find(key); known >= 0) return known != 0;
	const size_t mark = masked_memo.trail.size();
	bool ok = false;
	switch (inst->GetOpcode()) {
		case IR::ValueOpcode::SelectU1:
		case IR::ValueOpcode::SelectU32:
		case IR::ValueOpcode::SelectF32:
			ok = ImpliesLaneCondition(inst->Arg(0), true, lane_cond, lane_negate, implies_memo)
			         ? MaskedByLaneConditionRec(inst->Arg(2), old, lane_cond, lane_negate,
			                                    implies_memo, masked_memo)
			         : (MaskedByLaneConditionRec(inst->Arg(1), old, lane_cond, lane_negate,
			                                     implies_memo, masked_memo) &&
			            MaskedByLaneConditionRec(inst->Arg(2), old, lane_cond, lane_negate,
			                                     implies_memo, masked_memo));
			break;
		case IR::ValueOpcode::Phi:
			masked_memo.provisional[key] = false;
			ok = true;
			for (size_t i = 0; i < inst->NumArgs() && ok; ++i) {
				ok = MaskedByLaneConditionRec(inst->Arg(i), old, lane_cond, lane_negate,
				                              implies_memo, masked_memo);
			}
			break;
		default: ok = false; break;
	}
	if (ok) {
		masked_memo.Yes(key);
	} else {
		masked_memo.No(key, mark);
	}
	return ok;
}

bool MaskedByLaneCondition(IR::Value value, IR::Value old, IR::Value lane_cond, bool lane_negate,
                           AnalysisMemo& implies_memo) {
	AnalysisMemo masked_memo;
	masked_memo.Begin();
	return MaskedByLaneConditionRec(value, old, lane_cond, lane_negate, implies_memo, masked_memo);
}

bool VerifyIndependentWarpsSafe(const IR::Program& program, std::string_view& reject_reason) {
	// Map ConditionRef uses: non-uniform ConditionRefs may only feed a block terminator
	// (directly or via a single LogicalNot).
	std::unordered_map<const IR::Inst*, uint32_t> cond_ref_uses;
	std::unordered_map<const IR::Inst*, const IR::Inst*> not_of_cond_ref;
	std::unordered_set<const IR::Block*> has_barrier;
	for (const auto* block: program.blocks) {
		for (const auto& inst: *block) {
			if (inst.GetOpcode() == IR::ValueOpcode::Barrier) {
				has_barrier.insert(block);
			}
			if (inst.GetOpcode() == IR::ValueOpcode::Reference ||
			    inst.GetOpcode() == IR::ValueOpcode::ReferenceU32) {
				continue;
			}
			for (size_t i = 0; i < inst.NumArgs(); ++i) {
				const auto arg = inst.Arg(i).Resolve();
				const auto* def = arg.IsImmediate() ? nullptr : arg.TryInstruction();
				if (def == nullptr) continue;
				if (def->GetOpcode() == IR::ValueOpcode::ConditionRef &&
				    def->Flags<CFG::BranchCondition>() != CFG::BranchCondition::ScalarInstruction) {
					if (inst.GetOpcode() == IR::ValueOpcode::LogicalNot &&
					    not_of_cond_ref.emplace(&inst, def).second) {
						cond_ref_uses[def]++;
					} else {
						reject_reason = IR::ValueOpcodeName(inst.GetOpcode());
						return false;
					}
				} else if (not_of_cond_ref.contains(def)) {
					reject_reason = "condref_not_value_use";
					return false;
				}
			}
		}
	}
	AnalysisMemo uniform_memo;
	for (const auto* header: program.blocks) {
		const auto& term = header->terminator;
		if (term.kind != CFG::TerminatorKind::ConditionalBranch) continue;
		if (header->Condition().IsEmpty()) {
			reject_reason = "empty_cond";
			return false;
		}
		if (IsWorkgroupUniformValue(program, header->Condition(), false, uniform_memo)) {
			continue;
		}
		auto cond = header->Condition().Resolve();
		bool negated = false;
		const auto* ref = cond.IsImmediate() ? nullptr : cond.TryInstruction();
		if (ref != nullptr && ref->GetOpcode() == IR::ValueOpcode::LogicalNot) {
			negated = true;
			cond    = ref->Arg(0).Resolve();
			ref     = cond.IsImmediate() ? nullptr : cond.TryInstruction();
		}
		if (ref == nullptr || ref->GetOpcode() != IR::ValueOpcode::ConditionRef) {
			reject_reason = "non_condref_nonuniform_branch";
			return false;
		}
		const auto kind = ref->Flags<CFG::BranchCondition>();
		if (!IsBallotBranchCondition(kind)) {
			reject_reason = "non_ballot_nonuniform_branch";
			return false;
		}
		if (term.loop_header || term.merge_block == nullptr) {
			reject_reason = "nonuniform_loop_or_nomerge";
			return false;
		}
		const auto* merge     = term.merge_block;
		const bool  body_true = term.false_block == merge;
		if (!body_true && term.true_block != merge) {
			reject_reason = "nonuniform_two_sided_if";
			return false;
		}
		const auto* body = body_true ? term.true_block : term.false_block;
		if (body == nullptr || body == merge) {
			reject_reason = "empty_skip_body";
			return false;
		}
		const bool flip = negated != !body_true;
		if (IsZeroBranchCondition(kind) != flip) {
			reject_reason = "nonuniform_all_branch";
			return false;
		}
		IR::Value lane_cond   = ref->Arg(0).Resolve();
		bool      lane_negate = flip;
		while (const auto* li = lane_cond.IsImmediate() ? nullptr : lane_cond.TryInstruction()) {
			if (li->GetOpcode() != IR::ValueOpcode::LogicalNot) break;
			lane_cond   = li->Arg(0).Resolve();
			lane_negate = !lane_negate;
		}
		if (lane_cond.IsImmediate()) {
			reject_reason = "const_lane_cond";
			return false;
		}
		if (body->ImmPredecessors().size() != 1u) {
			reject_reason = "body_multi_entry";
			return false;
		}
		std::unordered_set<const IR::Block*> region;
		std::vector<const IR::Block*>        work {body};
		while (!work.empty()) {
			const auto* b = work.back();
			work.pop_back();
			if (b == merge || !region.insert(b).second) continue;
			if (b == header) {
				reject_reason = "body_loops_to_header";
				return false;
			}
			if (has_barrier.contains(b)) {
				reject_reason = "barrier_in_nonuniform_region";
				return false;
			}
			const auto& bt = b->terminator;
			if (bt.kind == CFG::TerminatorKind::Branch && bt.true_block != nullptr) {
				work.push_back(bt.true_block);
			} else if (bt.kind == CFG::TerminatorKind::ConditionalBranch &&
			           bt.true_block != nullptr && bt.false_block != nullptr) {
				work.push_back(bt.true_block);
				work.push_back(bt.false_block);
			} else {
				reject_reason = "return_in_nonuniform_region";
				return false;
			}
		}
		for (const auto* pred: merge->ImmPredecessors()) {
			if (pred != header && !region.contains(pred)) {
				reject_reason = "merge_external_pred";
				return false;
			}
		}
		AnalysisMemo implies_memo;
		for (const auto* b: region) {
			for (const auto& inst: *b) {
				using Op = IR::ValueOpcode;
				switch (inst.GetOpcode()) {
					case Op::ConditionRef: {
						const auto inner = inst.Flags<CFG::BranchCondition>();
						if (IsBallotBranchCondition(inner) &&
						    !ImpliesLaneCondition(inst.Arg(0), !IsZeroBranchCondition(inner),
						                          lane_cond, lane_negate, implies_memo)) {
							reject_reason = "inner_branch_unimplied";
							return false;
						}
						continue;
					}
					case Op::Reference:
					case Op::ReferenceU32: continue;
					case Op::SetAttribute:
					case Op::SetTessellationAttribute:
					case Op::MeshAllocate:
					case Op::StoreCompletion:
					case Op::RegArrayStore:
					case Op::Barrier:
					case Op::Sendmsg:
						reject_reason = "unmasked_region_op";
						return false;
					default: break;
				}
				if (inst.MayHaveSideEffects()) {
					const auto n = inst.NumArgs();
					if (n == 0 || inst.Arg(n - 1).GetType() != IR::Type::U1 ||
					    !ImpliesLaneCondition(inst.Arg(n - 1), true, lane_cond, lane_negate,
					                          implies_memo)) {
						reject_reason = "unmasked_side_effect";
						return false;
					}
				}
			}
		}
		for (const auto& phi: *merge) {
			if (phi.GetOpcode() != IR::ValueOpcode::Phi) break;
			IR::Value old;
			bool      found = false;
			for (size_t i = 0; i < phi.NumArgs(); ++i) {
				if (phi.PhiBlock(i) == header) {
					old   = phi.Arg(i).Resolve();
					found = true;
				}
			}
			if (!found) {
				reject_reason = "merge_phi_missing_header";
				return false;
			}
			for (size_t i = 0; i < phi.NumArgs(); ++i) {
				if (phi.PhiBlock(i) == header) continue;
				if (!MaskedByLaneCondition(phi.Arg(i), old, lane_cond, lane_negate, implies_memo)) {
					reject_reason = "unmasked_merge_phi";
					return false;
				}
			}
		}
	}
	return true;
}

bool VerifyMultiWaveLdsPhases(const IR::Program& program) {
	std::unordered_map<const IR::Block*, uint8_t> in_mask;
	in_mask.reserve(program.blocks.size());
	std::queue<const IR::Block*> work;
	in_mask[program.blocks.front()] = 0u;
	work.push(program.blocks.front());
	while (!work.empty()) {
		const auto* block = work.front();
		work.pop();
		uint8_t mask = in_mask[block];
		for (const auto& inst: *block) {
			if (inst.GetOpcode() == IR::ValueOpcode::Barrier) {
				mask = 0u;
				continue;
			}
			const uint8_t op_bit = ClassifyLdsHazardOp(program, inst);
			if (op_bit == 0u) continue;
			if (op_bit == 1u && (mask & (2u | 4u)) != 0u) return false;
			if (op_bit == 2u && (mask & (1u | 4u)) != 0u) return false;
			if (op_bit == 4u && (mask & (1u | 2u | 4u)) != 0u) return false;
			mask |= op_bit;
		}
		const auto push_succ = [&](const IR::Block* succ) {
			if (succ == nullptr) return;
			auto [it, inserted] = in_mask.emplace(succ, mask);
			if (inserted) {
				work.push(succ);
			} else if ((it->second | mask) != it->second) {
				it->second |= mask;
				work.push(succ);
			}
		};
		const auto& term = block->terminator;
		if (term.kind == CFG::TerminatorKind::Branch) {
			push_succ(term.true_block);
		} else if (term.kind == CFG::TerminatorKind::ConditionalBranch) {
			push_succ(term.true_block);
			push_succ(term.false_block);
		}
	}
	return true;
}

// Decides whether a Wave64 compute shader on a Wave32 host can run natively at lane_count = 1
// without dual-half emulation. Populates `workgroup_vote_conditions` for 33..64-thread workgroups
// that require workgroup-uniform 2-warp voting around barriers / LDS / control flow.
bool AnalyzeWave64SingleLane(const IR::Program& program, const ShaderComputeInputInfo& compute,
                             std::unordered_set<const IR::Inst*>& workgroup_vote_conditions) {
	workgroup_vote_conditions.clear();
	if (!ShaderWave64CsNative() || program.stage != ShaderType::Compute ||
	    program.wave_size != 64u || compute.host_subgroup_size != 32u) {
		return false;
	}
	static const bool dbg = [] {
		const char* v = std::getenv("KYTY_DBG_WAVE64_NATIVE");
		return v != nullptr && v[0] != '0';
	}();
	const uint32_t lx            = compute.threads_num[0] != 0u ? compute.threads_num[0] : 1u;
	const uint32_t ly            = compute.threads_num[1] != 0u ? compute.threads_num[1] : 1u;
	const uint32_t lz            = compute.threads_num[2] != 0u ? compute.threads_num[2] : 1u;
	const uint64_t total_threads = static_cast<uint64_t>(lx) * ly * lz;
	const bool     has_shared_lds = program.info.uses_lds && !program.info.function_lds;
	const auto     report = [&](bool ok, const char* mode, std::string_view reason) {
		if (dbg) {
			std::printf("NHL27W64NATIVE hash=%016" PRIx64 " wg=%ux%ux%u threads=%llu lds=%u "
			            "wgvotes=%zu mode=%s reason=%.*s\n",
			            program.shader_hash, lx, ly, lz,
			            static_cast<unsigned long long>(total_threads),
			            static_cast<unsigned>(has_shared_lds), workgroup_vote_conditions.size(),
			            mode, static_cast<int>(reason.size()), reason.data());
			std::fflush(stdout);
		}
		if (!ok) workgroup_vote_conditions.clear();
		return ok;
	};
	if (program.dispatcher_fallback) return report(false, "dual_half", "dispatcher_fallback");
	if (program.blocks.empty()) return report(false, "dual_half", "empty_blocks");
	if (program.info.compute_derivatives) return report(false, "dual_half", "compute_derivatives");
	if (program.info.shared_int64_atomics) return report(false, "dual_half", "shared_int64_atomics");
	if (program.info.coherent_buffers) return report(false, "dual_half", "coherent_buffers");
	if (program.info.ray_query) return report(false, "dual_half", "ray_query");
	if (program.info.subgroup_ballot || program.info.subgroup_shuffle ||
	    program.info.subgroup_arithmetic || program.info.subgroup_local_invocation_id) {
		return report(false, "dual_half", "subgroup_or_lane_info");
	}
	if (total_threads == 0u || total_threads > 1024u || lx > 1024u || ly > 1024u || lz > 64u) {
		return report(false, "dual_half", "workgroup_limits");
	}
	bool has_barrier = false;
	for (const auto* block: program.blocks) {
		const auto kind = block->terminator.kind;
		if (kind != CFG::TerminatorKind::Branch && kind != CFG::TerminatorKind::ConditionalBranch &&
		    kind != CFG::TerminatorKind::Return) {
			return report(false, "dual_half", "unsupported_terminator");
		}
		for (const auto& inst: *block) {
			using Op = IR::ValueOpcode;
			switch (inst.GetOpcode()) {
				case Op::Barrier: has_barrier = true; break;
				case Op::LaneId:
				case Op::Ballot:
				case Op::LiveMask:
				case Op::ReadFirstLane:
				case Op::ReadLane:
				case Op::WriteLane:
				case Op::SubgroupReduceU32:
				case Op::WaveReduceU32:
				case Op::Permlane16U32:
				case Op::PermuteU32:
				case Op::BpermuteU32:
				case Op::DppMoveU32:
				case Op::DppUpdateU32:
				case Op::WqmU64:
				case Op::SwizzleU32:
				case Op::DataAppend:
				case Op::DataConsume:
				case Op::Sendmsg:
				case Op::ReadRealtimeClock:
				case Op::MeshAllocate:
				case Op::SetTessellationAttribute:
				case Op::GetTessellationAttribute:
					return report(false, "dual_half", IR::ValueOpcodeName(inst.GetOpcode()));
				default: break;
			}
		}
	}
	if (total_threads <= 32u) {
		return report(true, "native_1w", "ok");
	}
	if (total_threads <= 64u) {
		// If there is no shared LDS and no barrier, try zero-overhead independent warps first.
		std::string_view indep_reject;
		if (!has_shared_lds && !has_barrier && VerifyIndependentWarpsSafe(program, indep_reject)) {
			return report(true, "native_indep_64", "ok");
		}
		// Otherwise preserve exact 64-lane control-flow uniformity across the 2 Wave32 warps via
		// double-buffered 1-barrier workgroup votes.
		if (has_shared_lds && !compute.lds_storage &&
		    static_cast<uint64_t>(compute.lds_size_dwords) * 4u + 16u > 49152u) {
			return report(false, "dual_half", "lds_budget");
		}
		AnalysisMemo uniform_memo;
		for (const auto* block: program.blocks) {
			for (const auto& inst: *block) {
				if (inst.GetOpcode() != IR::ValueOpcode::ConditionRef) continue;
				const auto kind = inst.Flags<CFG::BranchCondition>();
				if (kind == CFG::BranchCondition::ScalarInstruction) {
					if (!IsWorkgroupUniformValue(program, inst.Arg(0), true, uniform_memo)) {
						return report(false, "dual_half", "nonuniform_scalar_condref");
					}
					continue;
				}
				if (!IsWorkgroupUniformValue(program, inst.Arg(0), true, uniform_memo)) {
					workgroup_vote_conditions.insert(&inst);
				}
			}
			if (block->terminator.kind == CFG::TerminatorKind::ConditionalBranch) {
				if (block->Condition().IsEmpty() ||
				    !IsWorkgroupUniformValue(program, block->Condition(), true, uniform_memo)) {
					return report(false, "dual_half", "nonuniform_branch_64");
				}
			}
		}
		if (!workgroup_vote_conditions.empty() && !ShaderWave64CsWgVote()) {
			return report(false, "dual_half", "wgvote_disabled");
		}
		return report(true, workgroup_vote_conditions.empty() ? "native_64_uniform" : "native_wgvote",
		              "ok");
	}
	// Multi-Wave64 workgroup (> 64 threads): require explicit barriers between LDS phases and
	// prove that independent 32-lane warps preserve barriers, side effects, and merge values.
	if (has_shared_lds && !VerifyMultiWaveLdsPhases(program)) {
		return report(false, "dual_half", "unbarriered_lds_phase");
	}
	std::string_view indep_reject = "unknown";
	if (!VerifyIndependentWarpsSafe(program, indep_reject)) {
		return report(false, "dual_half", indep_reject);
	}
	return report(true, "native_indep", "ok");
}

} // namespace

std::vector<uint32_t> EmitProgram(IR::Program& program, ShaderStageInputInfo input_info,
                                  IR::PushData::Window push_data, const Profile& profile,
                                  bool emit_debug_info) {
	using namespace Emitter;

	if (!program.srt_plan_complete || !program.resource_tracking_complete ||
	    !program.shader_info_complete) {
		Fail(program, "SPIR-V emitter requires a fully planned native shader program");
	}
	IR::ValidateProgram(program);
	program.bindings = {};
	AnalyzeLaneSlotLds(program);
	EmitterState state(program, input_info, profile);
	state.push_data = push_data;
	if (emit_debug_info) {
		char name[64];
		std::snprintf(name, sizeof(name), "rdna2-%016" PRIx64 "-block-byte-pc-plus-one",
		              program.shader_hash);
		state.debug_source = state.builder.AddString(name);
		state.builder.EnableNames();
	}
	const auto* workgroup = ShaderWorkgroupInput(program.stage, input_info);
	const bool  needs_dual_half =
	    workgroup != nullptr && program.wave_size == 64u && workgroup->host_subgroup_size == 32u &&
	    !(program.stage == ShaderType::Compute && input_info.compute != nullptr &&
	      AnalyzeWave64SingleLane(program, *input_info.compute, state.workgroup_vote_conditions));
	state.lane_count = needs_dual_half ? 2u : 1u;
	DefineModule(state);
	EmitProgram(state);
	state.builder.AddEntryPoint(ExecutionModelForStage(state.program.stage), state.main_func,
	                            "main", state.interface_variables);

	return state.builder.Build();
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv

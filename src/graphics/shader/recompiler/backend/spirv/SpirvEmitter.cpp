#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"

#include "common/assert.h"
#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInternal.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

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
	state.lane_count =
	    workgroup != nullptr && program.wave_size == 64u && workgroup->host_subgroup_size == 32u
	        ? 2u
	        : 1u;
	DefineModule(state);
	EmitProgram(state);
	state.builder.AddEntryPoint(ExecutionModelForStage(state.program.stage), state.main_func,
	                            "main", state.interface_variables);

	return state.builder.Build();
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv

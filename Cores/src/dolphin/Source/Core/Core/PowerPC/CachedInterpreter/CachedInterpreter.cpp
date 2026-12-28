// Copyright 2014 Dolphin Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "Core/PowerPC/CachedInterpreter/CachedInterpreter.h"

#include <algorithm>
#include <span>
#include <sstream>
#include <utility>

#include <fmt/ostream.h>

#include "Common/CommonTypes.h"
#include "Common/GekkoDisassembler.h"
#include "Common/Logging/Log.h"
#include "Core/ConfigManager.h"
#include "Core/Core.h"
#include "Core/CoreTiming.h"
#include "Core/HLE/HLE.h"
#include "Core/HW/CPU.h"
#include "Core/Host.h"
#include "Core/PowerPC/CachedInterpreter/CachedInterpreterFastOps.h"
#include "Core/PowerPC/Gekko.h"
#include "Core/PowerPC/Interpreter/Interpreter.h"
#include "Core/PowerPC/Jit64Common/Jit64Constants.h"
#include "Core/PowerPC/JitInterface.h"
#include "Core/PowerPC/PPCAnalyst.h"
#include "Core/PowerPC/PowerPC.h"
#include "Core/System.h"

CachedInterpreter::CachedInterpreter(Core::System& system) : JitBase(system), m_block_cache(*this)
{
}

CachedInterpreter::~CachedInterpreter() = default;

void CachedInterpreter::Init()
{
  RefreshConfig();
  UpdateAnalyzerOptions();

  FastOps::g.interpreter = &m_system.GetInterpreter();
  FastOps::g.mmu = &m_system.GetMMU();
  FastOps::g.gpfifo = &m_system.GetGPFifo();
  // The game before this one left its blocks here, and their memory is gone.
  std::fill_n(FastOps::g.entries.get(), FastOps::Context::ENTRIES, FastOps::Context::Entry{});

  AllocCodeSpace(CODE_SIZE);
  ResetFreeMemoryRanges();

  jo.enableBlocklink = false;

  m_block_cache.Init();

  code_block.m_stats = &js.st;
  code_block.m_gpa = &js.gpa;
  code_block.m_fpa = &js.fpa;
}

void CachedInterpreter::Shutdown()
{
  m_block_cache.Shutdown();
}

void CachedInterpreter::ExecuteOneBlock()
{
  const u8* normal_entry = m_block_cache.Dispatch();
  if (!normal_entry)
  {
    Jit(m_ppc_state.pc);
    return;
  }
  if (UseFastOps())
  {
    // From now on, other blocks find this one by themselves.
    const u32 pc = m_ppc_state.pc;
    FastOps::g.Find(pc) = {FastOps::Context::Key(pc, m_ppc_state.feature_flags), normal_entry};
  }

  auto& ppc_state = m_ppc_state;
  while (true)
  {
    const auto callback = *reinterpret_cast<const AnyCallback*>(normal_entry);
    const u8* payload = normal_entry + sizeof(callback);
    // Direct dispatch to the most commonly used callbacks for better performance
    if (callback == AnyCallbackCast(Interpret<false>)) [[likely]]
    {
      Interpret<false>(ppc_state, *reinterpret_cast<const InterpretOperands*>(payload));
      normal_entry = payload + sizeof(InterpretOperands);
    }
    else if (callback == AnyCallbackCast(Interpret<true>))
    {
      Interpret<true>(ppc_state, *reinterpret_cast<const InterpretOperands*>(payload));
      normal_entry = payload + sizeof(InterpretOperands);
    }
    else
    {
      if (const auto distance = callback(ppc_state, payload))
        normal_entry += distance;
      else
        break;
    }
  }
}

void CachedInterpreter::Run()
{
  auto& core_timing = m_system.GetCoreTiming();

  const CPU::State* state_ptr = m_system.GetCPU().GetStatePtr();
  while (*state_ptr == CPU::State::Running)
  {
    // Start new timing slice
    // NOTE: Exceptions may change PC
    core_timing.Advance();
    m_system.GetJitInterface().UpdateMembase();

    do
    {
      ExecuteOneBlock();
    } while (m_ppc_state.downcount > 0 && *state_ptr == CPU::State::Running);
  }
}

void CachedInterpreter::SingleStep()
{
  // Enter new timing slice
  m_system.GetCoreTiming().Advance();
  m_system.GetJitInterface().UpdateMembase();
  ExecuteOneBlock();
}

s32 CachedInterpreter::StartProfiledBlock(PowerPC::PowerPCState& ppc_state,
                                          const StartProfiledBlockOperands& operands)
{
  JitBlock::ProfileData::BeginProfiling(operands.profile_data);
  return sizeof(AnyCallback) + sizeof(operands);
}

template <bool profiled>
s32 CachedInterpreter::EndBlock(PowerPC::PowerPCState& ppc_state,
                                const EndBlockOperands<profiled>& operands)
{
  ppc_state.pc = ppc_state.npc;
  ppc_state.downcount -= operands.downcount;
  PowerPC::UpdatePerformanceMonitor(operands.downcount, operands.num_load_stores,
                                    operands.num_fp_inst, ppc_state);
  if constexpr (profiled)
    JitBlock::ProfileData::EndProfiling(operands.profile_data, operands.downcount);
  return 0;
}

template <bool write_pc>
s32 CachedInterpreter::Interpret(PowerPC::PowerPCState& ppc_state,
                                 const InterpretOperands& operands)
{
  if constexpr (write_pc)
  {
    ppc_state.pc = operands.current_pc;
    ppc_state.npc = operands.current_pc + 4;
  }
  operands.func(operands.interpreter, operands.inst);
  return sizeof(AnyCallback) + sizeof(operands);
}

template <bool write_pc>
s32 CachedInterpreter::InterpretAndCheckExceptions(
    PowerPC::PowerPCState& ppc_state, const InterpretAndCheckExceptionsOperands& operands)
{
  if constexpr (write_pc)
  {
    ppc_state.pc = operands.current_pc;
    ppc_state.npc = operands.current_pc + 4;
  }
  operands.func(operands.interpreter, operands.inst);

  if ((ppc_state.Exceptions & (EXCEPTION_DSI | EXCEPTION_PROGRAM)) != 0)
  {
    ppc_state.pc = operands.current_pc;
    ppc_state.downcount -= operands.downcount;
    operands.power_pc.CheckExceptions();
    return 0;
  }
  return sizeof(AnyCallback) + sizeof(operands);
}

s32 CachedInterpreter::HLEFunction(PowerPC::PowerPCState& ppc_state,
                                   const HLEFunctionOperands& operands)
{
  const auto& [system, current_pc, hook_index] = operands;
  ppc_state.pc = current_pc;
  HLE::Execute(Core::CPUThreadGuard{system}, current_pc, hook_index);
  return sizeof(AnyCallback) + sizeof(operands);
}

s32 CachedInterpreter::WriteBrokenBlockNPC(PowerPC::PowerPCState& ppc_state,
                                           const WriteBrokenBlockNPCOperands& operands)
{
  const auto& [current_pc] = operands;
  ppc_state.npc = current_pc;
  return sizeof(AnyCallback) + sizeof(operands);
}

s32 CachedInterpreter::CheckFPU(PowerPC::PowerPCState& ppc_state, const CheckHaltOperands& operands)
{
  const auto& [power_pc, current_pc, downcount] = operands;
  if (!ppc_state.msr.FP)
  {
    ppc_state.pc = current_pc;
    ppc_state.downcount -= downcount;
    ppc_state.Exceptions |= EXCEPTION_FPU_UNAVAILABLE;
    power_pc.CheckExceptions();
    return 0;
  }
  return sizeof(AnyCallback) + sizeof(operands);
}

s32 CachedInterpreter::CheckBreakpoint(PowerPC::PowerPCState& ppc_state,
                                       const CheckHaltOperands& operands)
{
  const auto& [power_pc, current_pc, downcount] = operands;
  ppc_state.pc = current_pc;
  if (power_pc.CheckAndHandleBreakPoints())
  {
    // Accessing PowerPCState through power_pc instead of ppc_state produces better assembly.
    power_pc.GetPPCState().downcount -= downcount;
    return 0;
  }
  return sizeof(AnyCallback) + sizeof(operands);
}

s32 CachedInterpreter::CheckIdle(PowerPC::PowerPCState& ppc_state,
                                 const CheckIdleOperands& operands)
{
  const auto& [core_timing, idle_pc] = operands;
  if (ppc_state.npc == idle_pc)
    core_timing.Idle();
  return sizeof(AnyCallback) + sizeof(operands);
}

bool CachedInterpreter::HandleFunctionHooking(u32 address)
{
  // CachedInterpreter inherits from JitBase and is considered a JIT by relevant code.
  // (see JitInterface and how m_mode is set within PowerPC.cpp)
  const auto result = HLE::TryReplaceFunction(m_ppc_symbol_db, address, PowerPC::CoreMode::JIT);
  if (!result)
    return false;

  Write(HLEFunction, {m_system, address, result.hook_index});

  if (result.type != HLE::HookType::Replace)
    return false;

  js.downcountAmount += js.st.numCycles;
  WriteEndBlock();
  return true;
}

void CachedInterpreter::WriteEndBlock()
{
  if (IsProfilingEnabled())
  {
    Write(EndBlock<true>, {{js.downcountAmount, js.numLoadStoreInst, js.numFloatingPointInst},
                           js.curBlock->profile_data.get()});
  }
  else
  {
    Write(EndBlock<false>, {js.downcountAmount, js.numLoadStoreInst, js.numFloatingPointInst});
  }
}

void CachedInterpreter::ForgetFastBlock(const JitBlock& block)
{
  auto& entry = FastOps::g.Find(block.effectiveAddress);
  if (entry.code == block.normalEntry)
    entry = {};
}

bool CachedInterpreter::UseFastOps() const
{
  return !IsDebuggingEnabled() && !IsProfilingEnabled();
}

void CachedInterpreter::UpdateAnalyzerOptions()
{
  // Go on past a conditional branch instead of starting a new block.
  if (IsDebuggingEnabled() || IsProfilingEnabled())
    analyzer.ClearOption(PPCAnalyst::PPCAnalyzer::OPTION_CONDITIONAL_CONTINUE);
  else
    analyzer.SetOption(PPCAnalyst::PPCAnalyzer::OPTION_CONDITIONAL_CONTINUE);
}

void CachedInterpreter::WriteFastExit(u32 downcount)
{
  const FastOps::BranchOperands operands = {0, downcount, 0, 0};
  Write(FastOps::Exit, &operands, sizeof(operands));
}

void CachedInterpreter::WriteMonitor(u32 end)
{
  if ((m_ppc_state.feature_flags & FEATURE_FLAG_PERFMON) == 0 || end <= m_monitored)
    return;
  FastOps::MonitorOperands operands = {js.downcountAmount - m_monitored_cycles, 0, 0};
  for (; m_monitored < end; ++m_monitored)
  {
    const auto flags = m_code_buffer[m_monitored].opinfo->flags;
    operands.load_stores += (flags & FL_LOADSTORE) != 0;
    operands.floats += (flags & FL_USE_FPU) != 0;
  }
  m_monitored_cycles = js.downcountAmount;
  Write(FastOps::Monitor, &operands, sizeof(operands));
}

u32 CachedInterpreter::WriteFast(u32 index)
{
  using namespace FastOps;
  const PPCAnalyst::CodeOp& op = m_code_buffer[index];
  const bool load_store = (op.opinfo->flags & FL_LOADSTORE) != 0;
  const bool check_exceptions = (jo.memcheck && load_store) ||
                                (!op.canEndBlock && ShouldHandleFPExceptionForInstruction(&op));

  if (!js.firstFPInstructionFound && (op.opinfo->flags & FL_USE_FPU) != 0)
  {
    const CheckHaltOperands operands = {m_system.GetPowerPC(), op.address, js.downcountAmount};
    Write(NeedFPU<CheckHaltOperands, CheckFPU>, &operands, sizeof(operands));
    js.firstFPInstructionFound = true;
  }
  if (op.canEndBlock)
    WriteMonitor(index + 1);

  if (!check_exceptions && !op.branchIsIdleLoop)
  {
    if (op.canEndBlock)
    {
      BranchOperands operands;
      bool may_continue;
      if (op.inst.OPCD == 31 && op.inst.SUBOP10 == 146)  // mtmsr; the interpreter's own follows
      {
        operands = {op.address + 4, js.downcountAmount, 0, GprOffset(op.inst.RS)};
        Write(MoveToMSR, &operands, sizeof(operands));
      }
      if (const Op branch =
              PickBranch(op.inst, op.address, js.downcountAmount, &operands, &may_continue))
      {
        Write(branch, &operands, sizeof(operands));
        return may_continue ? 1 : 0;
      }
    }
    else
    {
      if (IsNop(op.inst))
        return 1;
      if (index + 1 < code_block.m_num_instructions)
      {
        const PPCAnalyst::CodeOp& next = m_code_buffer[index + 1];
        CompareBranchOperands operands;
        const u32 downcount = js.downcountAmount + next.opinfo->num_cycles;
        const Op both = next.branchIsIdleLoop || next.skip ||
                                HLE::TryReplaceFunction(m_ppc_symbol_db, next.address,
                                                        PowerPC::CoreMode::JIT) ?
                            nullptr :
                            PickCompareBranch(op.inst, next.inst, next.address, downcount,
                                              &operands);
        if (both)
        {
          js.downcountAmount = downcount;
          WriteMonitor(index + 2);
          Write(both, &operands, sizeof(operands));
          return 2;
        }
      }
      const bool memory = !jo.memcheck && !m_accurate_cpu_cache_enabled;
      if (memory && MayStartRun(op.inst))
      {
        UGeckoInstruction run[MAX_WORDS] = {op.inst};
        u32 count = 1;
        for (; count < MAX_WORDS && index + count < code_block.m_num_instructions; ++count)
        {
          const PPCAnalyst::CodeOp& next = m_code_buffer[index + count];
          if (next.skip || HLE::TryReplaceFunction(m_ppc_symbol_db, next.address,
                                                   PowerPC::CoreMode::JIT))
          {
            break;
          }
          run[count] = next.inst;
        }
        const auto add_cycles = [&](u32 instructions) {
          for (u32 i = 1; i < instructions; ++i)
            js.downcountAmount += m_code_buffer[index + i].opinfo->num_cycles;
        };
        Operands enter;
        if (count >= 2 && PickEnter(run[0], run[1], &enter))
        {
          add_cycles(2);
          Write(Enter, &enter, sizeof(enter));
          return 2;
        }
        ReturnOperands leave = {};
        if (count >= 3 && !m_code_buffer[index + 2].branchIsIdleLoop &&
            PickReturn(run[0], run[1], run[2], &leave))
        {
          add_cycles(3);
          leave.downcount = js.downcountAmount;
          WriteMonitor(index + 3);
          Write(Return, &leave, sizeof(leave));
          return 0;
        }
        count = CountWords(run, count);
        add_cycles(count);
        const auto write = [&]<u32 n>() {
          WordsOperands<n> operands;
          const Op handler = PickWords<n>(run, &operands);
          Write(handler, &operands, sizeof(operands));
          return n;
        };
        if (count == 2)
          return write.template operator()<2>();
        if (count == 3)
          return write.template operator()<3>();
        if (count == 4)
          return write.template operator()<4>();
      }
      const Choice choice = Pick(op.inst, memory, m_fprf && op.wantsFPRF);
      if (choice.op)
      {
        Write(choice.op, &choice.operands, sizeof(choice.operands));
        return 1;
      }
    }
  }

  const InterpretOperands plain = {m_system.GetInterpreter(),
                                   Interpreter::GetInterpreterOp(op.inst), op.address, op.inst};
  if (check_exceptions)
  {
    using Checked = InterpretAndCheckExceptionsOperands;
    const Checked operands = {plain, m_system.GetPowerPC(), js.downcountAmount};
    Write(op.canEndBlock ? Chain<Checked, InterpretAndCheckExceptions<true>> :
                           Chain<Checked, InterpretAndCheckExceptions<false>>,
          &operands, sizeof(operands));
  }
  else
  {
    Write(op.canEndBlock ? Chain<InterpretOperands, Interpret<true>> :
                           Chain<InterpretOperands, Interpret<false>>,
          &plain, sizeof(plain));
  }
  if (!op.canEndBlock)
    return 1;
  if (op.branchIsIdleLoop)
  {
    const CheckIdleOperands operands = {m_system.GetCoreTiming(), js.blockStart};
    Write(Chain<CheckIdleOperands, CheckIdle>, &operands, sizeof(operands));
  }
  WriteFastExit(js.downcountAmount);
  return 0;
}

bool CachedInterpreter::SetEmitterStateToFreeCodeRegion()
{
  const auto free = m_free_ranges.by_size_begin();
  if (free == m_free_ranges.by_size_end())
  {
    WARN_LOG_FMT(DYNA_REC, "Failed to find free memory region in code region.");
    return false;
  }
  SetCodePtr(free.from(), free.to());
  return true;
}

void CachedInterpreter::FreeRanges()
{
  for (const auto& [from, to] : m_block_cache.GetRangesToFree())
    m_free_ranges.insert(from, to);
  m_block_cache.ClearRangesToFree();
}

void CachedInterpreter::ResetFreeMemoryRanges()
{
  m_free_ranges.clear();
  m_free_ranges.insert(region, region + region_size);
}

void CachedInterpreter::Jit(u32 em_address)
{
  Jit(em_address, true);
}

void CachedInterpreter::Jit(u32 em_address, bool clear_cache_and_retry_on_failure)
{
  if (IsAlmostFull() || SConfig::GetInstance().bJITNoBlockCache)
  {
    ClearCache();
  }
  FreeRanges();

  const u32 nextPC =
      analyzer.Analyze(em_address, &code_block, &m_code_buffer, m_code_buffer.size());
  if (code_block.m_memory_exception)
  {
    // Address of instruction could not be translated
    m_ppc_state.npc = nextPC;
    m_ppc_state.Exceptions |= EXCEPTION_ISI;
    m_system.GetPowerPC().CheckExceptions();
    WARN_LOG_FMT(POWERPC, "ISI exception at {:#010x}", nextPC);
    return;
  }

  if (SetEmitterStateToFreeCodeRegion())
  {
    JitBlock* b = m_block_cache.AllocateBlock(em_address);
    b->normalEntry = b->near_begin = GetWritableCodePtr();

    if (DoJit(em_address, b, nextPC))
    {
      // Record what memory region was used so we know what to free if this block gets invalidated.
      b->near_end = GetWritableCodePtr();
      b->far_begin = b->far_end = nullptr;

      // Mark the memory region that this code block uses in the RangeSizeSet.
      if (b->near_begin != b->near_end)
        m_free_ranges.erase(b->near_begin, b->near_end);

      m_block_cache.FinalizeBlock(*b, jo.enableBlocklink, code_block, m_code_buffer);

#ifdef JIT_LOG_GENERATED_CODE
      LogGeneratedCode();
#endif

      return;
    }
  }

  if (clear_cache_and_retry_on_failure)
  {
    WARN_LOG_FMT(DYNA_REC, "flushing code caches, please report if this happens a lot");
    ClearCache();
    Jit(em_address, false);
    return;
  }

  PanicAlertFmtT("JIT failed to find code space after a cache clear. This should never happen. "
                 "Please report this incident on the bug tracker. Dolphin will now exit.");
  std::exit(-1);
}

bool CachedInterpreter::DoJit(u32 em_address, JitBlock* b, u32 nextPC)
{
  js.blockStart = em_address;
  js.firstFPInstructionFound = false;
  js.fifoBytesSinceCheck = 0;
  js.downcountAmount = 0;
  js.numLoadStoreInst = 0;
  js.numFloatingPointInst = 0;
  js.curBlock = b;

  auto& interpreter = m_system.GetInterpreter();
  auto& power_pc = m_system.GetPowerPC();
  auto& cpu = m_system.GetCPU();
  auto& breakpoints = power_pc.GetBreakPoints();

  if (UseFastOps())
  {
    m_monitored = m_monitored_cycles = 0;
    for (u32 i = 0; i < code_block.m_num_instructions;)
    {
      js.op = &m_code_buffer[i];
      js.compilerPC = js.op->address;
      js.downcountAmount += js.op->opinfo->num_cycles;

      const auto hook =
          HLE::TryReplaceFunction(m_ppc_symbol_db, js.compilerPC, PowerPC::CoreMode::JIT);
      if (hook)
      {
        const HLEFunctionOperands operands = {m_system, js.compilerPC, hook.hook_index};
        Write(FastOps::Chain<HLEFunctionOperands, HLEFunction>, &operands, sizeof(operands));
        if (hook.type == HLE::HookType::Replace)
        {
          js.downcountAmount += js.st.numCycles;
          WriteMonitor(i + 1);
          WriteFastExit(js.downcountAmount);
          return !HasWriteFailed();
        }
      }

      const u32 written = js.op->skip ? 1 : WriteFast(i);
      if (written == 0)
        return !HasWriteFailed();
      i += written;
    }

    // The last instruction can go on to the next one.
    WriteMonitor(code_block.m_num_instructions);
    const FastOps::BranchOperands operands = {nextPC, js.downcountAmount, 0, 0};
    Write(FastOps::Branch<false>, &operands, sizeof(operands));
    return !HasWriteFailed();
  }

  if (IsProfilingEnabled())
    Write(StartProfiledBlock, {js.curBlock->profile_data.get()});

  for (u32 i = 0; i < code_block.m_num_instructions; i++)
  {
    PPCAnalyst::CodeOp& op = m_code_buffer[i];
    js.op = &op;

    js.compilerPC = op.address;
    js.instructionsLeft = (code_block.m_num_instructions - 1) - i;
    js.downcountAmount += op.opinfo->num_cycles;
    if (op.opinfo->flags & FL_LOADSTORE)
      ++js.numLoadStoreInst;
    if (op.opinfo->flags & FL_USE_FPU)
      ++js.numFloatingPointInst;

    if (HandleFunctionHooking(js.compilerPC))
      break;

    if (!op.skip)
    {
      if (IsDebuggingEnabled() && !cpu.IsStepping() &&
          breakpoints.IsAddressBreakPoint(js.compilerPC))
      {
        Write(CheckBreakpoint, {power_pc, js.compilerPC, js.downcountAmount});
      }
      if (!js.firstFPInstructionFound && (op.opinfo->flags & FL_USE_FPU) != 0)
      {
        Write(CheckFPU, {power_pc, js.compilerPC, js.downcountAmount});
        js.firstFPInstructionFound = true;
      }

      // Instruction may cause a DSI Exception or Program Exception.
      if ((jo.memcheck && (op.opinfo->flags & FL_LOADSTORE) != 0) ||
          (!op.canEndBlock && ShouldHandleFPExceptionForInstruction(&op)))
      {
        const InterpretAndCheckExceptionsOperands operands = {
            {interpreter, Interpreter::GetInterpreterOp(op.inst), js.compilerPC, op.inst},
            power_pc,
            js.downcountAmount};
        Write(op.canEndBlock ? CallbackCast(InterpretAndCheckExceptions<true>) :
                               CallbackCast(InterpretAndCheckExceptions<false>),
              operands);
      }
      else
      {
        const InterpretOperands operands = {interpreter, Interpreter::GetInterpreterOp(op.inst),
                                            js.compilerPC, op.inst};
        Write(op.canEndBlock ? CallbackCast(Interpret<true>) : CallbackCast(Interpret<false>),
              operands);
      }

      if (op.branchIsIdleLoop)
        Write(CheckIdle, {m_system.GetCoreTiming(), js.blockStart});
      if (op.canEndBlock)
        WriteEndBlock();
    }
  }
  if (code_block.m_broken)
  {
    Write(WriteBrokenBlockNPC, {nextPC});
    WriteEndBlock();
  }

  if (HasWriteFailed())
  {
    WARN_LOG_FMT(DYNA_REC, "JIT ran out of space in code region during code generation.");
    return false;
  }
  return true;
}

void CachedInterpreter::EraseSingleBlock(const JitBlock& block)
{
  m_block_cache.EraseSingleBlock(block);
  FreeRanges();
}

std::vector<JitBase::MemoryStats> CachedInterpreter::GetMemoryStats() const
{
  return {{"free", m_free_ranges.get_stats()}};
}

std::size_t CachedInterpreter::DisassembleNearCode(const JitBlock& block,
                                                   std::ostream& stream) const
{
  return Disassemble(block, stream);
}

std::size_t CachedInterpreter::DisassembleFarCode(const JitBlock& block, std::ostream& stream) const
{
  stream << "N/A\n";
  return 0;
}

void CachedInterpreter::ClearCache()
{
  m_block_cache.Clear();
  m_block_cache.ClearRangesToFree();
  ClearCodeSpace();
  ResetFreeMemoryRanges();
  RefreshConfig();
  UpdateAnalyzerOptions();
  Host_JitCacheInvalidation();
}

void CachedInterpreter::LogGeneratedCode() const
{
  std::ostringstream stream;

  stream << "\nPPC Code Buffer:\n";
  for (const PPCAnalyst::CodeOp& op :
       std::span{m_code_buffer.data(), code_block.m_num_instructions})
  {
    fmt::print(stream, "0x{:08x}\t\t{}\n", op.address,
               Common::GekkoDisassembler::Disassemble(op.inst.hex, op.address));
  }

  stream << "\nHost Code:\n";
  Disassemble(*js.curBlock, stream);

  // TODO C++20: std::ostringstream::view()
  DEBUG_LOG_FMT(DYNA_REC, "{}", std::move(stream).str());
}

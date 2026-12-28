// Starkade: fast paths for the cached interpreter, for devices where a JIT isn't allowed.
// SPDX-License-Identifier: GPL-2.0-or-later
//
// Each hot instruction gets its own small handler with its operands decoded once, when the block is
// built. A handler jumps straight to the next one (a guaranteed tail call) and a block's end jumps
// straight into the next block. Anything unusual (hardware registers, exceptions, NaNs, denormals)
// goes to the normal Interpreter function, before any state has changed.
//
// Like the JITs, and unlike the interpreter, arithmetic doesn't keep FPSCR's result, inexact and
// rounded bits unless the FPRF setting asks for them.
//
// Only CachedInterpreter.cpp includes this.

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <memory>
#include <type_traits>

#include "Common/CommonTypes.h"
#include "Common/FloatUtils.h"
#include "Common/Swap.h"
#include "Core/HW/GPFifo.h"
#include "Core/PowerPC/Gekko.h"
#include "Core/PowerPC/Interpreter/Interpreter.h"
#include "Core/PowerPC/Interpreter/Interpreter_FPUtils.h"
#include "Core/PowerPC/MMU.h"
#include "Core/PowerPC/PowerPC.h"

#define FAST_TAIL [[clang::musttail]] return

namespace FastOps
{
using State = PowerPC::PowerPCState;
using Op = s32 (*)(State&, const void*);

// The payload of most handlers. d, a, b and c are byte offsets into PowerPCState.
struct Operands
{
  u16 d, a, b, c;
  u32 imm;
  UGeckoInstruction inst;
};
static_assert(sizeof(Operands) == 16);

struct BranchOperands
{
  u32 target;
  u32 downcount;
  u32 return_address;
  u32 cr;  // byte offset of the CR field
};

struct CompareBranchOperands
{
  u16 a, b;
  u32 imm;
  BranchOperands branch;
  u32 : 32;
  u32 : 32;
};
static_assert(sizeof(CompareBranchOperands) == 32);

// Neighboring lwz or stw on one base register, as functions save and restore registers.
constexpr u32 MAX_WORDS = 4;
template <u32 count>
struct WordsOperands
{
  u32 imm;  // the lowest displacement
  u16 a;
  u16 size;  // bytes from the lowest word to the end of the highest
  u16 d[count];
  u16 offset[count];
  UGeckoInstruction inst[count];
};
static_assert(sizeof(WordsOperands<2>) == 24 && sizeof(WordsOperands<3>) == 32 &&
              sizeof(WordsOperands<4>) == 40);

// What the handlers need besides PowerPCState. There's one emulated CPU.
struct Context
{
  // Block starts by address, so that a block's end finds the next block itself.
  struct Entry
  {
    u64 key;
    const u8* code;
  };
  static constexpr u32 ENTRIES = 1 << 16;

  Interpreter* interpreter;
  PowerPC::MMU* mmu;
  GPFifo::GPFifoManager* gpfifo;
  std::unique_ptr<Entry[]> entries = std::make_unique<Entry[]>(ENTRIES);

  static u64 Key(u32 pc, u32 flags) { return (u64{flags} + 1) << 32 | pc; }
  Entry& Find(u32 pc) { return entries[(pc >> 2) % ENTRIES]; }
};
inline Context g;

template <class T>
[[gnu::always_inline]] inline T& At(State& s, u32 offset)
{
  return *reinterpret_cast<T*>(reinterpret_cast<u8*>(&s) + offset);
}
[[gnu::always_inline]] inline const Operands& Get(const void* p)
{
  return *static_cast<const Operands*>(p);
}
[[gnu::always_inline]] inline u32& Gpr(State& s, u32 offset)
{
  return At<u32>(s, offset);
}

// A handler's address sits right before its operands.
#define FAST_CALL(code)                                                                            \
  FAST_TAIL (*reinterpret_cast<const Op*>(code))(s, static_cast<const u8*>(code) + sizeof(Op))
#define FAST_NEXT(OperandsType)                                                                    \
  FAST_CALL(static_cast<const u8*>(p) + sizeof(OperandsType))
#define NEXT FAST_NEXT(Operands)
#define SLOW FAST_TAIL Slow(s, p)

inline s32 Slow(State& s, const void* p)
{
  const UGeckoInstruction inst = Get(p).inst;
  Interpreter::GetInterpreterOp(inst)(*g.interpreter, inst);
  NEXT;
}

// Runs one of the cached interpreter's own callbacks, then goes on to the next handler.
template <class CallbackOperands, s32 (*callback)(State&, const CallbackOperands&)>
s32 Chain(State& s, const void* p)
{
  const s32 distance = callback(s, *static_cast<const CallbackOperands*>(p));
  if (distance == 0)
    return 0;
  FAST_CALL(static_cast<const u8*>(p) - sizeof(Op) + distance);
}

// Before a block's first floating point instruction. The callback raises the exception.
template <class CallbackOperands, s32 (*callback)(State&, const CallbackOperands&)>
s32 NeedFPU(State& s, const void* p)
{
  if (s.msr.FP) [[likely]]
    FAST_NEXT(CallbackOperands);
  FAST_TAIL Chain<CallbackOperands, callback>(s, p);
}

// ---- Leaving a block

inline s32 Stop(State&, const void*)
{
  return 0;
}
inline constexpr Op STOP = Stop;

// Counts for the performance monitor, just before the block can end. Some games leave it running
// (F-Zero GX). The same sums as PowerPC::UpdatePerformanceMonitor.
struct MonitorOperands
{
  u32 cycles, load_stores, floats;
  u32 : 32;
};
inline s32 Monitor(State& s, const void* p)
{
  const auto& o = *static_cast<const MonitorOperands*>(p);
  const UReg_MMCR0 control0 = MMCR0(s);
  const UReg_MMCR1 control1 = MMCR1(s);
  const u32 select2 = control0.PMC2SELECT, select3 = control1.PMC3SELECT;
  s.spr[SPR_PMC1] += control0.PMC1SELECT == 1 ? o.cycles : 0;
  s.spr[SPR_PMC2] += select2 == 1 ? o.cycles : select2 == 11 ? o.load_stores : 0;
  s.spr[SPR_PMC3] += select3 == 1 ? o.cycles : select3 == 11 ? o.floats : 0;
  s.spr[SPR_PMC4] += control1.PMC4SELECT == 1 ? o.cycles : 0;
  if ((control0.PMC1INTCONTROL && s32(s.spr[SPR_PMC1]) < 0) ||
      (control0.PMCINTCONTROL &&
       s32(s.spr[SPR_PMC2] | s.spr[SPR_PMC3] | s.spr[SPR_PMC4]) < 0)) [[unlikely]]
  {
    s.Exceptions |= EXCEPTION_PERFORMANCE_MONITOR;
  }
  FAST_NEXT(MonitorOperands);
}

// Where to go on after a branch to target: the next block, or STOP when it isn't built yet or the
// time slice is over.
[[gnu::always_inline]] inline const void* Leave(State& s, u32 target, u32 downcount)
{
  s.pc = target;
  s.npc = target;
  s.downcount -= downcount;
  const Context::Entry& entry = g.Find(target);
  if (s.downcount > 0 && entry.key == Context::Key(target, s.feature_flags)) [[likely]]
    return entry.code;
  return &STOP;
}
#define LEAVE(target, downcount)                                                                   \
  {                                                                                                \
    const void* const code = Leave(s, target, downcount);                                          \
    FAST_CALL(code);                                                                               \
  }

inline s32 Exit(State& s, const void* p)
{
  LEAVE(s.npc, static_cast<const BranchOperands*>(p)->downcount);
}

template <bool link>
s32 Branch(State& s, const void* p)
{
  const auto& o = *static_cast<const BranchOperands*>(p);
  if constexpr (link)
    LR(s) = o.return_address;
  LEAVE(o.target, o.downcount);
}

template <u32 bit, bool wanted>
[[gnu::always_inline]] inline bool CRIs(u64 cr)
{
  bool set;
  if constexpr (bit == 0)
    set = (cr >> PowerPC::CR_EMU_LT_BIT) & 1;
  else if constexpr (bit == 1)
    set = s64(cr) > 0;
  else if constexpr (bit == 2)
    set = u32(cr) == 0;
  else
    set = (cr >> PowerPC::CR_EMU_SO_BIT) & 1;
  return set == wanted;
}

template <u32 bit, bool wanted, bool link>
s32 BranchIf(State& s, const void* p)
{
  const auto& o = *static_cast<const BranchOperands*>(p);
  if (CRIs<bit, wanted>(At<u64>(s, o.cr)))
  {
    if constexpr (link)
      LR(s) = o.return_address;
    LEAVE(o.target, o.downcount);
  }
  FAST_NEXT(BranchOperands);
}

template <bool until_zero>
s32 BranchCounter(State& s, const void* p)
{
  const auto& o = *static_cast<const BranchOperands*>(p);
  if ((--CTR(s) == 0) == until_zero)
    LEAVE(o.target, o.downcount);
  FAST_NEXT(BranchOperands);
}

template <bool link>
s32 BranchToLR(State& s, const void* p)
{
  const auto& o = *static_cast<const BranchOperands*>(p);
  const u32 target = LR(s) & ~3;
  if constexpr (link)
    LR(s) = o.return_address;
  LEAVE(target, o.downcount);
}

template <u32 bit, bool wanted>
s32 BranchToLRIf(State& s, const void* p)
{
  const auto& o = *static_cast<const BranchOperands*>(p);
  if (CRIs<bit, wanted>(At<u64>(s, o.cr)))
    LEAVE(LR(s) & ~3, o.downcount);
  FAST_NEXT(BranchOperands);
}

template <bool link>
s32 BranchToCTR(State& s, const void* p)
{
  const auto& o = *static_cast<const BranchOperands*>(p);
  if constexpr (link)
    LR(s) = o.return_address;
  LEAVE(CTR(s) & ~3, o.downcount);
}

// mtmsr when only EE and RI change and no exception waits (games turn interrupts off and on all the
// time). Anything else goes on to the interpreter's own, right after this one. cr is the GPR's offset.
inline s32 MoveToMSR(State& s, const void* p)
{
  const auto& o = *static_cast<const BranchOperands*>(p);
  constexpr u32 EE_RI = 0x8002;
  const u32 value = Gpr(s, o.cr);
  if (((value ^ s.msr.Hex) & ~EE_RI) == 0 && !s.msr.PR && s.Exceptions == 0 && !s.fpscr.FEX &&
      !s.pagetable_update_pending) [[likely]]
  {
    s.msr.Hex = value;
    LEAVE(o.target, o.downcount);
  }
  FAST_NEXT(BranchOperands);
}

// ---- Integers

// value's low half is the result, and its sign says less or greater (see ConditionRegister).
[[gnu::always_inline]] inline u64 MakeCR(const State& s, s64 value)
{
  u64 cr = u64(value) & ~(1ULL << PowerPC::CR_EMU_SO_BIT);
  if (s.GetXER_SO()) [[unlikely]]
    cr |= 1ULL << PowerPC::CR_EMU_SO_BIT | (value > 0 ? 0 : 1ULL << 63);
  return cr;
}

enum class Int
{
  Load,   // d = imm
  AddI,   // d = a + imm (addi, addis)
  AddIC,  // with carry
  SubfIC,
  MulI,
  AndI,
  OrI,
  XorI,
  Move,
  Add,
  Sub,  // d = b - a
  Neg,
  Mul,
  And,
  AndC,
  Or,
  OrC,
  Nor,
  Xor,
  Nand,
  Eqv,
  Rlwinm,
  Rlwimi,
  Slw,
  Srw,
  Srawi,
  Sraw,
  AddC,
  AddE,
  AddZE,
  SubfC,
  SubfE,
  SubfZE,
  MulHW,
  MulHWU,
  DivW,
  DivWU,
  ExtSB,
  ExtSH,
  CntLZ,
};

template <Int op, bool rc>
s32 Integer(State& s, const void* p)
{
  const Operands& o = Get(p);
  u32 r;
  if constexpr (op == Int::Load)
  {
    r = o.imm;
  }
  else
  {
    const u32 a = Gpr(s, o.a);
    if constexpr (op == Int::AddI)
      r = a + o.imm;
    else if constexpr (op == Int::AddIC)
    {
      r = a + o.imm;
      s.SetCarry(r < a);
    }
    else if constexpr (op == Int::SubfIC)
    {
      r = o.imm - a;
      s.SetCarry(o.imm >= a);
    }
    else if constexpr (op == Int::MulI)
      r = a * o.imm;
    else if constexpr (op == Int::AndI)
      r = a & o.imm;
    else if constexpr (op == Int::OrI)
      r = a | o.imm;
    else if constexpr (op == Int::XorI)
      r = a ^ o.imm;
    else if constexpr (op == Int::Move)
      r = a;
    else if constexpr (op == Int::Neg)
      r = 0 - a;
    else if constexpr (op == Int::Rlwinm)
      r = std::rotl(a, o.c) & o.imm;
    else if constexpr (op == Int::Rlwimi)
      r = (Gpr(s, o.d) & ~o.imm) | (std::rotl(a, o.c) & o.imm);
    else if constexpr (op == Int::Srawi)
    {
      r = u32(s32(a) >> o.c);
      s.SetCarry(s32(a) < 0 && (a & o.imm) != 0);
    }
    else if constexpr (op == Int::AddZE || op == Int::SubfZE)
    {
      const u64 sum = u64{op == Int::AddZE ? a : ~a} + s.GetCarry();
      r = u32(sum);
      s.SetCarry(u32(sum >> 32));
    }
    else if constexpr (op == Int::ExtSB)
      r = u32(s32(s8(a)));
    else if constexpr (op == Int::ExtSH)
      r = u32(s32(s16(a)));
    else if constexpr (op == Int::CntLZ)
      r = u32(std::countl_zero(a));
    else
    {
      const u32 b = Gpr(s, o.b);
      if constexpr (op == Int::Add)
        r = a + b;
      else if constexpr (op == Int::Sub)
        r = b - a;
      else if constexpr (op == Int::Mul)
        r = a * b;
      else if constexpr (op == Int::And)
        r = a & b;
      else if constexpr (op == Int::AndC)
        r = a & ~b;
      else if constexpr (op == Int::Or)
        r = a | b;
      else if constexpr (op == Int::OrC)
        r = a | ~b;
      else if constexpr (op == Int::Nor)
        r = ~(a | b);
      else if constexpr (op == Int::Xor)
        r = a ^ b;
      else if constexpr (op == Int::Nand)
        r = ~(a & b);
      else if constexpr (op == Int::Eqv)
        r = ~(a ^ b);
      else if constexpr (op == Int::MulHW)
        r = u32((s64{s32(a)} * s64{s32(b)}) >> 32);
      else if constexpr (op == Int::MulHWU)
        r = u32((u64{a} * b) >> 32);
      else if constexpr (op == Int::DivW)
        r = b == 0 || (a == 0x80000000 && b == ~0u) ? u32(s32(a) >> 31) : u32(s32(a) / s32(b));
      else if constexpr (op == Int::DivWU)
        r = b == 0 ? 0 : a / b;
      else if constexpr (op == Int::Sraw)
      {
        const s64 value = s64{s32(a)} << 32 >> (b & 0x3f);  // the bits shifted out stay below
        r = u32(value >> 32);
        s.SetCarry(value < 0 && u32(value) != 0);
      }
      else if constexpr (op == Int::AddC || op == Int::AddE || op == Int::SubfC || op == Int::SubfE)
      {
        const u32 carry = op == Int::AddC ? 0 : op == Int::SubfC ? 1 : s.GetCarry();
        const u64 sum = u64{op == Int::AddC || op == Int::AddE ? a : ~a} + b + carry;
        r = u32(sum);
        s.SetCarry(u32(sum >> 32));
      }
      else if constexpr (op == Int::Slw)
        r = u32(u64{a} << (b & 0x3f));
      else if constexpr (op == Int::Srw)
        r = u32(u64{a} >> (b & 0x3f));
    }
  }
  Gpr(s, o.d) = r;
  if constexpr (rc)
    s.cr.fields[0] = MakeCR(s, s32(r));
  NEXT;
}

template <bool is_signed>
[[gnu::always_inline]] inline s64 Difference(u32 a, u32 b)
{
  if constexpr (is_signed)
    return s64{s32(a)} - s64{s32(b)};
  else
    return s64{a} - s64{b};
}

template <bool is_signed, bool immediate>
s32 Compare(State& s, const void* p)
{
  const Operands& o = Get(p);
  At<u64>(s, o.d) =
      MakeCR(s, Difference<is_signed>(Gpr(s, o.a), immediate ? o.imm : Gpr(s, o.b)));
  NEXT;
}

// A comparison and the conditional branch right after it.
template <bool is_signed, bool immediate, u32 bit, bool wanted>
s32 CompareBranch(State& s, const void* p)
{
  const auto& o = *static_cast<const CompareBranchOperands*>(p);
  const s64 value = Difference<is_signed>(Gpr(s, o.a), immediate ? o.imm : Gpr(s, o.b));
  At<u64>(s, o.branch.cr) = MakeCR(s, value);
  const bool set = bit == 0 ? value < 0 : bit == 1 ? value > 0 : value == 0;
  if (set == wanted)
    LEAVE(o.branch.target, o.branch.downcount);
  FAST_NEXT(CompareBranchOperands);
}

// mtlr, mflr, mtctr, mfctr
inline s32 MoveSpecial(State& s, const void* p)
{
  Gpr(s, Get(p).d) = Gpr(s, Get(p).a);
  NEXT;
}

// Between a GPR and a register only the supervisor may touch, which does nothing else.
inline s32 MovePrivileged(State& s, const void* p)
{
  if (s.msr.PR) [[unlikely]]
    SLOW;
  Gpr(s, Get(p).d) = Gpr(s, Get(p).a);
  NEXT;
}

// The crand family: bit n of table is the result for a * 2 + b == n.
template <u32 table>
s32 ConditionBits(State& s, const void* p)
{
  const Operands& o = Get(p);
  s.cr.SetBit(o.d, table >> (s.cr.GetBit(o.a) * 2 + s.cr.GetBit(o.b)));
  NEXT;
}

// ---- Memory

// The host address of size bytes at address, or null when it isn't plain memory in one page.
[[gnu::always_inline]] inline u8* Host(const State& s, u32 address, u32 size)
{
  constexpr u32 PAGE = PowerPC::BAT_PAGE_SIZE;
  u8* const page = reinterpret_cast<u8* const*>(s.mem_ptr)[address >> PowerPC::BAT_INDEX_SHIFT];
  const u32 offset = address & (PAGE - 1);
  if (!page || offset > PAGE - size) [[unlikely]]
    return nullptr;
  return page + offset;
}

template <class T>
[[gnu::always_inline]] inline T Swap(T value)
{
  if constexpr (sizeof(T) == 1)
    return value;
  else if constexpr (sizeof(T) == 2)
    return Common::swap16(value);
  else if constexpr (sizeof(T) == 4)
    return Common::swap32(value);
  else
    return Common::swap64(value);
}

template <class T>
[[gnu::always_inline]] inline T Load(const u8* host)
{
  T value;
  std::memcpy(&value, host, sizeof(T));
  return Swap(value);
}

// Graphics commands go through the gather pipe, one small write after another.
template <class T>
[[gnu::noinline]] bool StoreToPipe(State& s, u32 address, T value)
{
  if (!g.mmu->IsOptimizableGatherPipeWrite(address & ~0xfff))
    return false;
  value = Swap(value);
  std::memcpy(s.gather_pipe_ptr, &value, sizeof(T));
  s.gather_pipe_ptr += sizeof(T);
  if (s.gather_pipe_ptr - s.gather_pipe_base_ptr >= GPFifo::GATHER_PIPE_SIZE)
    g.gpfifo->UpdateGatherPipe();
  return true;
}

template <class T>
[[gnu::always_inline]] inline bool Store(State& s, u32 address, T value)
{
  if (u8* const host = Host(s, address, sizeof(T))) [[likely]]
  {
    value = Swap(value);
    std::memcpy(host, &value, sizeof(T));
    return true;
  }
  return StoreToPipe<T>(s, address, value);
}

enum class EA
{
  Imm,       // imm (a is 0)
  BaseImm,   // [a] + imm
  Index,     // [b] (a is 0)
  BaseIndex  // [a] + [b]
};

template <EA mode>
[[gnu::always_inline]] inline u32 Address(State& s, const Operands& o)
{
  if constexpr (mode == EA::Imm)
    return o.imm;
  else if constexpr (mode == EA::BaseImm)
    return Gpr(s, o.a) + o.imm;
  else if constexpr (mode == EA::Index)
    return Gpr(s, o.b);
  else
    return Gpr(s, o.a) + Gpr(s, o.b);
}

template <class T, EA mode, bool update>
s32 LoadInt(State& s, const void* p)
{
  const Operands& o = Get(p);
  const u32 address = Address<mode>(s, o);
  const u8* const host = Host(s, address, sizeof(T));
  if (!host) [[unlikely]]
    SLOW;
  Gpr(s, o.d) = u32(s32(T(Load<std::make_unsigned_t<T>>(host))));
  if constexpr (update)
    Gpr(s, o.a) = address;
  NEXT;
}

template <class T, EA mode, bool update>
s32 StoreInt(State& s, const void* p)
{
  const Operands& o = Get(p);
  const u32 address = Address<mode>(s, o);
  if (!Store<T>(s, address, T(Gpr(s, o.d)))) [[unlikely]]
    SLOW;
  if constexpr (update)
    Gpr(s, o.a) = address;
  NEXT;
}

template <bool zero_base>
s32 LoadMultiple(State& s, const void* p)
{
  const Operands& o = Get(p);
  const u32 address = zero_base ? o.imm : Gpr(s, o.a) + o.imm;
  const u32 size = (32 - o.inst.RD) * 4;
  const u8* const host = Host(s, address, size);
  if (!host || address % 4 != 0 || s.msr.LE) [[unlikely]]
    SLOW;
  for (u32 i = 0; i < size; i += 4)
    Gpr(s, o.d + i) = Load<u32>(host + i);
  NEXT;
}

template <bool zero_base>
s32 StoreMultiple(State& s, const void* p)
{
  const Operands& o = Get(p);
  const u32 address = zero_base ? o.imm : Gpr(s, o.a) + o.imm;
  const u32 size = (32 - o.inst.RS) * 4;
  u8* const host = Host(s, address, size);
  if (!host || address % 4 != 0 || s.msr.LE) [[unlikely]]
    SLOW;
  for (u32 i = 0; i < size; i += 4)
  {
    const u32 value = Common::swap32(Gpr(s, o.d + i));
    std::memcpy(host + i, &value, sizeof(value));
  }
  NEXT;
}

// One at a time: another page, a device or the gather pipe.
template <u32 count, bool store>
[[gnu::noinline]] void WordsSlow(State& s, const WordsOperands<count>& o)
{
  for (u32 i = 0; i < count; ++i)
  {
    if (store && Store<u32>(s, Gpr(s, o.a) + o.imm + o.offset[i], Gpr(s, o.d[i])))
      continue;
    Interpreter::GetInterpreterOp(o.inst[i])(*g.interpreter, o.inst[i]);
  }
}

template <u32 count, bool store>
s32 Words(State& s, const void* p)
{
  const auto& o = *static_cast<const WordsOperands<count>*>(p);
  if (u8* const host = Host(s, Gpr(s, o.a) + o.imm, o.size)) [[likely]]
  {
#pragma clang loop unroll(full)
    for (u32 i = 0; i < count; ++i)
    {
      if constexpr (store)
      {
        const u32 value = Common::swap32(Gpr(s, o.d[i]));
        std::memcpy(host + o.offset[i], &value, sizeof(value));
      }
      else
      {
        Gpr(s, o.d[i]) = Load<u32>(host + o.offset[i]);
      }
    }
  }
  else
  {
    WordsSlow<count, store>(s, o);
  }
  FAST_NEXT(WordsOperands<count>);
}

// A function's start: mflr d and stwu a, imm(a), in either order.
inline s32 Enter(State& s, const void* p)
{
  const Operands& o = Get(p);
  Gpr(s, o.d) = LR(s);
  const u32 old = Gpr(s, o.a);
  if (!Store<u32>(s, old + o.imm, old)) [[unlikely]]
    SLOW;
  Gpr(s, o.a) = old + o.imm;
  NEXT;
}

struct ReturnOperands
{
  u32 imm;
  u32 downcount;
  u16 d, a;
  u32 : 32;
};
static_assert(sizeof(ReturnOperands) == 16);

// A function's end: mtlr d and addi a, a, imm, in either order, then blr.
inline s32 Return(State& s, const void* p)
{
  const auto& o = *static_cast<const ReturnOperands*>(p);
  const u32 target = Gpr(s, o.d);
  LR(s) = target;
  Gpr(s, o.a) += o.imm;
  LEAVE(target & ~3, o.downcount);
}

// ConvertToDouble, with the host's conversion where it gives the same bits.
[[gnu::always_inline]] inline u64 SingleToDouble(u32 x)
{
  const u32 exponent = x & 0x7f800000;
  if ((exponent != 0 && exponent != 0x7f800000) || (x << 1) == 0) [[likely]]
    return std::bit_cast<u64>(double(std::bit_cast<float>(x)));
  return ConvertToDouble(x);
}

template <class T, EA mode, bool update>
s32 LoadFloat(State& s, const void* p)
{
  const Operands& o = Get(p);
  const u32 address = Address<mode>(s, o);
  const u8* const host = Host(s, address, sizeof(T));
  if (!host || address % 4 != 0) [[unlikely]]
    SLOW;
  auto& d = At<PowerPC::PairedSingle>(s, o.d);
  if constexpr (sizeof(T) == 4)
    d.Fill(SingleToDouble(Load<u32>(host)));
  else
    d.SetPS0(Load<u64>(host));
  if constexpr (update)
    Gpr(s, o.a) = address;
  NEXT;
}

template <class T, EA mode, bool update>
s32 StoreFloat(State& s, const void* p)
{
  const Operands& o = Get(p);
  const u32 address = Address<mode>(s, o);
  const u64 value = At<PowerPC::PairedSingle>(s, o.d).PS0AsU64();
  if (address % 4 != 0) [[unlikely]]
    SLOW;
  if constexpr (sizeof(T) == 4)
  {
    if (!Store<u32>(s, address, ConvertToSingle(value))) [[unlikely]]
      SLOW;
  }
  else
  {
    if (!Store<u64>(s, address, value)) [[unlikely]]
      SLOW;
  }
  if constexpr (update)
    Gpr(s, o.a) = address;
  NEXT;
}

// 2^n for a quantizer's 6-bit signed scale n.
[[gnu::always_inline]] inline float Scale(int n)
{
  return std::bit_cast<float>(u32(n + 127) << 23);
}
[[gnu::always_inline]] inline int SignedScale(u32 scale)
{
  return s32(scale << 26) >> 26;
}

template <class T>
[[gnu::always_inline]] inline u64 Dequantize(const u8* host, u32 scale)
{
  const float value = float(T(Load<std::make_unsigned_t<T>>(host))) * Scale(-SignedScale(scale));
  return std::bit_cast<u64>(double(value));
}

// c is the byte offset of the quantizer, inst.W says one value instead of two.
template <EA mode, bool update, bool single>
s32 LoadPaired(State& s, const void* p)
{
  const Operands& o = Get(p);
  const UGQR gqr(At<u32>(s, o.c));
  const u32 address = Address<mode>(s, o);
  const u32 scale = gqr.ld_scale;
  const u8* const host = Host(s, address, 8);  // shortcut: up to 8 bytes, a page's last few go slow
  if (!host || !HID2(s).LSQE) [[unlikely]]
    SLOW;

  u64 ps0, ps1 = std::bit_cast<u64>(1.0);
  switch (gqr.ld_type)
  {
  case QUANTIZE_FLOAT:
    ps0 = SingleToDouble(Load<u32>(host));
    if constexpr (!single)
      ps1 = SingleToDouble(Load<u32>(host + 4));
    break;
#define FAST_DEQUANTIZE(TYPE, T)                                                                   \
  case TYPE:                                                                                       \
    ps0 = Dequantize<T>(host, scale);                                                              \
    if constexpr (!single)                                                                         \
      ps1 = Dequantize<T>(host + sizeof(T), scale);                                                \
    break;
    FAST_DEQUANTIZE(QUANTIZE_U8, u8)
    FAST_DEQUANTIZE(QUANTIZE_U16, u16)
    FAST_DEQUANTIZE(QUANTIZE_S8, s8)
    FAST_DEQUANTIZE(QUANTIZE_S16, s16)
#undef FAST_DEQUANTIZE
  default:
    SLOW;
  }
  At<PowerPC::PairedSingle>(s, o.d).SetBoth(ps0, ps1);
  if constexpr (update)
    Gpr(s, o.a) = address;
  NEXT;
}

template <class T, bool single>
[[gnu::always_inline]] inline bool Quantize(State& s, u32 address, double ps0, double ps1, u32 scale)
{
  using U = std::make_unsigned_t<T>;
  constexpr float min = std::numeric_limits<T>::min();
  constexpr float max = std::numeric_limits<T>::max();
  const float factor = Scale(SignedScale(scale));
  if (std::isnan(ps0) || (!single && std::isnan(ps1))) [[unlikely]]
    return false;
  const U first = U(T(std::clamp(float(ps0) * factor, min, max)));
  if constexpr (single)
    return Store<U>(s, address, first);
  const U second = U(T(std::clamp(float(ps1) * factor, min, max)));
  if constexpr (sizeof(T) == 1)
    return Store<u16>(s, address, u16(first << 8 | second));
  else
    return Store<u32>(s, address, u32{first} << 16 | second);
}

template <EA mode, bool update, bool single>
s32 StorePaired(State& s, const void* p)
{
  const Operands& o = Get(p);
  const UGQR gqr(At<u32>(s, o.c));
  const u32 address = Address<mode>(s, o);
  const u32 scale = gqr.st_scale;
  const auto& d = At<PowerPC::PairedSingle>(s, o.d);
  if (!HID2(s).LSQE) [[unlikely]]
    SLOW;

  bool stored;
  switch (gqr.st_type)
  {
  case QUANTIZE_FLOAT:
    if constexpr (single)
      stored = Store<u32>(s, address, ConvertToSingleFTZ(d.PS0AsU64()));
    else
      stored = Store<u64>(s, address,
                          u64{ConvertToSingleFTZ(d.PS0AsU64())} << 32 |
                              ConvertToSingleFTZ(d.PS1AsU64()));
    break;
  case QUANTIZE_U8:
    stored = Quantize<u8, single>(s, address, d.PS0AsDouble(), d.PS1AsDouble(), scale);
    break;
  case QUANTIZE_U16:
    stored = Quantize<u16, single>(s, address, d.PS0AsDouble(), d.PS1AsDouble(), scale);
    break;
  case QUANTIZE_S8:
    stored = Quantize<s8, single>(s, address, d.PS0AsDouble(), d.PS1AsDouble(), scale);
    break;
  case QUANTIZE_S16:
    stored = Quantize<s16, single>(s, address, d.PS0AsDouble(), d.PS1AsDouble(), scale);
    break;
  default:
    SLOW;
  }
  if (!stored) [[unlikely]]
    SLOW;
  if constexpr (update)
    Gpr(s, o.a) = address;
  NEXT;
}

// ---- Floating point

enum class Fp
{
  Add,
  Sub,
  Mul,
  MAdd,
  MSub,
  NMAdd,
  NMSub,
};

// Rounds to single as ForceSingle does. False for NaN, infinity and results too small for a normal
// single, which the interpreter sorts out.
[[gnu::always_inline]] inline bool ToSingle(double value, double* result)
{
  const u64 magnitude = std::bit_cast<u64>(value) & ~Common::DOUBLE_SIGN;
  *result = double(float(value));
  return magnitude - 0x3810000000000000 < 0x7ff0000000000000 - 0x3810000000000000 ||
         magnitude == 0;
}

// FPRF for a result that is a normal number or zero. False for infinity, which a sum can round to.
[[gnu::always_inline]] inline bool KeepFPRF(State& s, double result)
{
  const u64 bits = std::bit_cast<u64>(result);
  const u32 negative = u32(bits >> 63);
  s.fpscr.FPRF = result == 0.0 ? Common::PPC_FPCLASS_PZ + (negative << 4) :
                                 Common::PPC_FPCLASS_PN << negative;
  return (bits & Common::DOUBLE_EXP) != Common::DOUBLE_EXP;
}

template <Fp op>
[[gnu::always_inline]] inline bool SingleResult(double a, double b, double c, double* result)
{
  if constexpr (op == Fp::Add)
    return ToSingle(a + b, result);
  else if constexpr (op == Fp::Sub)
    return ToSingle(a - b, result);
  else if constexpr (op == Fp::Mul)
    return ToSingle(a * Force25Bit(c), result);
  else
  {
    constexpr bool subtract = op == Fp::MSub || op == Fp::NMSub;
    const double value = std::fma(a, Force25Bit(c), subtract ? -b : b);
    // A tie needs the rounding correction in NI_madd_msub.
    const bool tie = (std::bit_cast<u64>(value) & 0x1fffffff) == 0x10000000;
    const bool ok = ToSingle(value, result);
    if constexpr (op == Fp::NMAdd || op == Fp::NMSub)
      *result = -*result;
    return ok && !tie;
  }
}

template <Fp op, bool fprf>
s32 FloatSingle(State& s, const void* p)
{
  const Operands& o = Get(p);
  double result;
  if (!SingleResult<op>(At<double>(s, o.a), At<double>(s, o.b), At<double>(s, o.c), &result))
      [[unlikely]]
    SLOW;
  if constexpr (fprf)
  {
    if (!KeepFPRF(s, result)) [[unlikely]]
      SLOW;
  }
  At<PowerPC::PairedSingle>(s, o.d).Fill(std::bit_cast<u64>(result));
  NEXT;
}

template <Fp op, bool fprf>
s32 FloatDouble(State& s, const void* p)
{
  const Operands& o = Get(p);
  const double a = At<double>(s, o.a), b = At<double>(s, o.b), c = At<double>(s, o.c);
  double value;
  if constexpr (op == Fp::Add)
    value = a + b;
  else if constexpr (op == Fp::Sub)
    value = a - b;
  else if constexpr (op == Fp::Mul)
    value = a * c;
  else
    value = std::fma(a, c, op == Fp::MSub || op == Fp::NMSub ? -b : b);
  if constexpr (op == Fp::NMAdd || op == Fp::NMSub)
    value = -value;
  const u64 exponent = std::bit_cast<u64>(value) & Common::DOUBLE_EXP;
  if (exponent == Common::DOUBLE_EXP || (exponent == 0 && value != 0.0)) [[unlikely]]
    SLOW;
  if constexpr (fprf)
    KeepFPRF(s, value);
  At<PowerPC::PairedSingle>(s, o.d).SetPS0(std::bit_cast<u64>(value));
  NEXT;
}

// c0 and c1 say which half of c each result uses (for ps_muls and ps_madds).
template <Fp op, u32 c0, u32 c1, bool fprf>
s32 FloatPaired(State& s, const void* p)
{
  const Operands& o = Get(p);
  double ps0, ps1;
  const bool ok0 = SingleResult<op>(At<double>(s, o.a), At<double>(s, o.b),
                                    At<double>(s, o.c + c0 * 8), &ps0);
  const bool ok1 = SingleResult<op>(At<double>(s, o.a + 8), At<double>(s, o.b + 8),
                                    At<double>(s, o.c + c1 * 8), &ps1);
  if (!(ok0 & ok1)) [[unlikely]]
    SLOW;
  if constexpr (fprf)
  {
    if (!KeepFPRF(s, ps0)) [[unlikely]]
      SLOW;
  }
  At<PowerPC::PairedSingle>(s, o.d).SetBoth(std::bit_cast<u64>(ps0), std::bit_cast<u64>(ps1));
  NEXT;
}

// ps_sum0 and ps_sum1: a0 + b1 in one half, and c's own half in the other.
template <u32 half, bool fprf>
s32 PairedSum(State& s, const void* p)
{
  const Operands& o = Get(p);
  double sum, other;
  const bool ok0 = ToSingle(At<double>(s, o.a) + At<double>(s, o.b + 8), &sum);
  const bool ok1 = ToSingle(At<double>(s, o.c + (1 - half) * 8), &other);
  if (!(ok0 & ok1)) [[unlikely]]
    SLOW;
  if constexpr (fprf)
  {
    if (!KeepFPRF(s, sum)) [[unlikely]]
      SLOW;
  }
  At<PowerPC::PairedSingle>(s, o.d).SetBoth(
      std::bit_cast<u64>(half == 0 ? sum : other), std::bit_cast<u64>(half == 0 ? other : sum));
  NEXT;
}

template <u32 a_half, u32 b_half>
s32 PairedMerge(State& s, const void* p)
{
  const Operands& o = Get(p);
  At<PowerPC::PairedSingle>(s, o.d).SetBoth(At<u64>(s, o.a + a_half * 8),
                                            At<u64>(s, o.b + b_half * 8));
  NEXT;
}

template <bool paired>
s32 FloatSelect(State& s, const void* p)
{
  const Operands& o = Get(p);
  const u64 ps0 = At<u64>(s, At<double>(s, o.a) >= -0.0 ? o.c : o.b);
  if constexpr (paired)
  {
    const u64 ps1 = At<u64>(s, (At<double>(s, o.a + 8) >= -0.0 ? o.c : o.b) + 8);
    At<PowerPC::PairedSingle>(s, o.d).SetBoth(ps0, ps1);
  }
  else
  {
    At<PowerPC::PairedSingle>(s, o.d).SetPS0(ps0);
  }
  NEXT;
}

enum class Sign
{
  Keep,
  Flip,
  Clear,
  Set,
};

template <Sign sign, bool paired>
s32 FloatMove(State& s, const void* p)
{
  const Operands& o = Get(p);
  for (u32 half = 0; half <= u32{paired}; ++half)
  {
    u64 value = At<u64>(s, o.b + half * 8);
    if constexpr (sign == Sign::Flip)
      value ^= Common::DOUBLE_SIGN;
    else if constexpr (sign == Sign::Clear)
      value &= ~Common::DOUBLE_SIGN;
    else if constexpr (sign == Sign::Set)
      value |= Common::DOUBLE_SIGN;
    At<u64>(s, o.d + half * 8) = value;
  }
  NEXT;
}

template <bool fprf>
s32 RoundToSingle(State& s, const void* p)
{
  const Operands& o = Get(p);
  double result;
  if (!ToSingle(At<double>(s, o.b), &result)) [[unlikely]]
    SLOW;
  if constexpr (fprf)
  {
    if (!KeepFPRF(s, result)) [[unlikely]]
      SLOW;
  }
  At<PowerPC::PairedSingle>(s, o.d).Fill(std::bit_cast<u64>(result));
  NEXT;
}

inline s32 ToIntegerTruncate(State& s, const void* p)
{
  const Operands& o = Get(p);
  const double b = At<double>(s, o.b);
  if (!(std::fabs(b) < 2147483648.0)) [[unlikely]]
    SLOW;
  const s32 value = s32(b);
  u64 result = 0xfff8000000000000ull | u32(value);
  if (value == 0 && std::signbit(b))
    result |= 0x100000000ull;
  At<PowerPC::PairedSingle>(s, o.d).SetPS0(result);
  NEXT;
}

// d is the byte offset of the CR field.
template <bool fprf>
s32 FloatCompare(State& s, const void* p)
{
  using CR = PowerPC::ConditionRegister;
  constexpr u64 LESS = CR::PPCToInternal(PowerPC::CR_LT);
  constexpr u64 GREATER = CR::PPCToInternal(PowerPC::CR_GT);
  constexpr u64 EQUAL = CR::PPCToInternal(PowerPC::CR_EQ);
  const Operands& o = Get(p);
  const double a = At<double>(s, o.a), b = At<double>(s, o.b);
  if (std::isunordered(a, b)) [[unlikely]]
    SLOW;
  At<u64>(s, o.d) = a < b ? LESS : a > b ? GREATER : EQUAL;
  if constexpr (fprf)
  {
    const FPCC result = a < b ? FPCC::FL : a > b ? FPCC::FG : FPCC::FE;
    s.fpscr.FPRF = (s.fpscr.FPRF & ~(FPCC_MASK >> FPRF_SHIFT)) | u32(result);
  }
  NEXT;
}

// ---- Picking the handler for an instruction

struct Choice
{
  Op op = nullptr;  // null: no fast handler
  Operands operands{};
};

#ifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Winvalid-offsetof"
#endif
inline u16 GprOffset(u32 n)
{
  return u16(offsetof(State, gpr) + n * sizeof(u32));
}
inline u16 PsOffset(u32 n)
{
  return u16(offsetof(State, ps) + n * sizeof(PowerPC::PairedSingle));
}
inline u16 SprOffset(u32 n)
{
  return u16(offsetof(State, spr) + n * sizeof(u32));
}
inline u16 CrOffset(u32 n)
{
  return u16(offsetof(State, cr) + n * sizeof(u64));
}
inline u16 MsrOffset()
{
  return u16(offsetof(State, msr));
}
// The registers the interpreter's mfspr and mtspr only copy.
inline bool IsPlainSpr(u32 spr)
{
  return spr == SPR_DSISR || spr == SPR_DAR || spr == SPR_SRR0 || spr == SPR_SRR1 ||
         (spr >= SPR_SPRG0 && spr <= SPR_SPRG3) || (spr >= SPR_GQR0 && spr < SPR_GQR0 + 8);
}
#ifdef __GNUC__
#pragma GCC diagnostic pop
#endif

// The four bit tests times the wanted value, for one branch template.
template <template <u32, bool> class F>
Op ByCondition(u32 bit, bool wanted)
{
  static constexpr std::array<Op, 8> ops{F<0, false>::op, F<0, true>::op, F<1, false>::op,
                                         F<1, true>::op,  F<2, false>::op, F<2, true>::op,
                                         F<3, false>::op, F<3, true>::op};
  return ops[bit * 2 + wanted];
}
template <u32 bit, bool wanted>
struct IfOp
{
  static constexpr Op op = BranchIf<bit, wanted, false>;
};
template <u32 bit, bool wanted>
struct IfLinkOp
{
  static constexpr Op op = BranchIf<bit, wanted, true>;
};
template <u32 bit, bool wanted>
struct IfToLROp
{
  static constexpr Op op = BranchToLRIf<bit, wanted>;
};
template <bool is_signed, bool immediate>
struct CompareOps
{
  // There's no comparison that sets SO, so bit 3 has none.
  template <u32 bit, bool wanted>
  struct With
  {
    static constexpr Op op = bit < 3 ? CompareBranch<is_signed, immediate, bit, wanted> : nullptr;
  };
};

enum class BranchKind
{
  Always,
  Condition,
  Counter,
  Other,
};
inline BranchKind KindOf(u32 bo)
{
  switch (bo & (BO_DONT_CHECK_CONDITION | BO_DONT_DECREMENT_FLAG))
  {
  case BO_DONT_CHECK_CONDITION | BO_DONT_DECREMENT_FLAG:
    return BranchKind::Always;
  case BO_DONT_DECREMENT_FLAG:
    return BranchKind::Condition;
  case BO_DONT_CHECK_CONDITION:
    return BranchKind::Counter;
  default:
    return BranchKind::Other;
  }
}
constexpr u32 BO_WANTED = 8;
constexpr u32 BO_UNTIL_ZERO = 2;

// Null when there's no fast handler. may_continue: the next instruction can follow in the block.
inline Op PickBranch(UGeckoInstruction inst, u32 address, u32 downcount, BranchOperands* o,
                     bool* may_continue)
{
  *o = {0, downcount, address + 4, CrOffset(inst.BI >> 2)};
  *may_continue = false;
  if (inst.OPCD == 18)
  {
    o->target = u32(SignExt26(inst.LI << 2)) + (inst.AA ? 0 : address);
    return inst.LK ? Branch<true> : Branch<false>;
  }
  const BranchKind kind = KindOf(inst.BO);
  const u32 bit = inst.BI & 3;
  const bool wanted = (inst.BO & BO_WANTED) != 0;
  if (inst.OPCD == 16)
  {
    o->target = u32(SignExt16(s16(inst.BD << 2))) + (inst.AA ? 0 : address);
    *may_continue = kind != BranchKind::Always;
    if (kind == BranchKind::Always)
      return inst.LK ? Branch<true> : Branch<false>;
    if (kind == BranchKind::Condition)
      return inst.LK ? ByCondition<IfLinkOp>(bit, wanted) : ByCondition<IfOp>(bit, wanted);
    if (kind == BranchKind::Counter && !inst.LK)
      return (inst.BO & BO_UNTIL_ZERO) ? BranchCounter<true> : BranchCounter<false>;
    return nullptr;
  }
  if (inst.OPCD == 19 && inst.SUBOP10 == 16)
  {
    *may_continue = kind != BranchKind::Always;
    if (kind == BranchKind::Always)
      return inst.LK ? BranchToLR<true> : BranchToLR<false>;
    if (kind == BranchKind::Condition && !inst.LK)
      return ByCondition<IfToLROp>(bit, wanted);
    return nullptr;
  }
  if (inst.OPCD == 19 && inst.SUBOP10 == 528 && kind == BranchKind::Always)
    return inst.LK ? BranchToCTR<true> : BranchToCTR<false>;
  return nullptr;
}

constexpr u32 MFLR = 0x7c0802a6, MTLR = 0x7c0803a6, BLR = 0x4e800020;
inline bool IsLR(UGeckoInstruction inst, u32 op)
{
  return (inst.hex & ~0x03e00000) == op;
}

// The first instruction of something the handlers below do together.
inline bool MayStartRun(UGeckoInstruction inst)
{
  return inst.OPCD == 32 || inst.OPCD == 36 || inst.OPCD == 37 || IsLR(inst, MFLR) ||
         IsLR(inst, MTLR) || (inst.OPCD == 14 && inst.RD == inst.RA);
}

inline bool PickEnter(UGeckoInstruction first, UGeckoInstruction second, Operands* o)
{
  if (IsLR(second, MFLR))
    std::swap(first, second);
  if (!IsLR(first, MFLR) || second.OPCD != 37 || second.RS != second.RA || second.RA == 0 ||
      first.RD == second.RA)
  {
    return false;
  }
  *o = {GprOffset(first.RD), GprOffset(second.RA), 0, 0, u32(s32{second.SIMM_16}), second};
  return true;
}

inline bool PickReturn(UGeckoInstruction first, UGeckoInstruction second, UGeckoInstruction third,
                       ReturnOperands* o)
{
  if (IsLR(second, MTLR))
    std::swap(first, second);
  if (!IsLR(first, MTLR) || second.OPCD != 14 || second.RD != second.RA || second.RA == 0 ||
      first.RS == second.RA || third.hex != BLR)
  {
    return false;
  }
  o->imm = u32(s32{second.SIMM_16});
  o->d = GprOffset(first.RS);
  o->a = GprOffset(second.RA);
  return true;
}

// How many of these instructions, from the first, one Words handler does.
inline u32 CountWords(const UGeckoInstruction* inst, u32 count)
{
  const u32 op = inst[0].OPCD;
  if ((op != 32 && op != 36) || inst[0].RA == 0)
    return 1;
  s32 low = inst[0].SIMM_16, high = low;
  u32 n = 1;
  for (; n < count && inst[n].OPCD == op && inst[n].RA == inst[0].RA; ++n)
  {
    if (op == 32 && inst[n - 1].RD == inst[0].RA)  // the base register changed
      break;
    low = std::min<s32>(low, inst[n].SIMM_16);
    high = std::max<s32>(high, inst[n].SIMM_16);
    if (high - low > 0x1000)
      break;
  }
  return n;
}

template <u32 count>
Op PickWords(const UGeckoInstruction* inst, WordsOperands<count>* o)
{
  s32 low = inst[0].SIMM_16, high = low;
  for (u32 i = 1; i < count; ++i)
  {
    low = std::min<s32>(low, inst[i].SIMM_16);
    high = std::max<s32>(high, inst[i].SIMM_16);
  }
  o->imm = u32(low);
  o->a = GprOffset(inst[0].RA);
  o->size = u16(high - low + 4);
  for (u32 i = 0; i < count; ++i)
  {
    o->d[i] = GprOffset(inst[i].RD);
    o->offset[i] = u16(inst[i].SIMM_16 - low);
    o->inst[i] = inst[i];
  }
  return inst[0].OPCD == 32 ? Words<count, false> : Words<count, true>;
}

// A comparison and the plain conditional branch after it, on the same CR field.
inline Op PickCompareBranch(UGeckoInstruction compare, UGeckoInstruction branch, u32 branch_address,
                            u32 downcount, CompareBranchOperands* o)
{
  const bool immediate = compare.OPCD == 11 || compare.OPCD == 10;
  const bool is_signed = compare.OPCD == 11 || (compare.OPCD == 31 && compare.SUBOP10 == 0);
  if (!immediate && !(compare.OPCD == 31 && (compare.SUBOP10 == 0 || compare.SUBOP10 == 32)))
    return nullptr;
  if (branch.OPCD != 16 || branch.LK || KindOf(branch.BO) != BranchKind::Condition ||
      branch.BI >> 2 != compare.CRFD)
  {
    return nullptr;
  }
  bool may_continue;
  *o = {};
  PickBranch(branch, branch_address, downcount, &o->branch, &may_continue);
  o->a = GprOffset(compare.RA);
  o->b = GprOffset(compare.RB);
  o->imm = is_signed ? u32(s32{compare.SIMM_16}) : u32{compare.UIMM};
  const u32 bit = branch.BI & 3;
  const bool wanted = (branch.BO & BO_WANTED) != 0;
  if (is_signed)
  {
    return immediate ? ByCondition<CompareOps<true, true>::With>(bit, wanted) :
                       ByCondition<CompareOps<true, false>::With>(bit, wanted);
  }
  return immediate ? ByCondition<CompareOps<false, true>::With>(bit, wanted) :
                     ByCondition<CompareOps<false, false>::With>(bit, wanted);
}

template <Int op>
Op WithRc(UGeckoInstruction inst)
{
  return inst.Rc ? Integer<op, true> : Integer<op, false>;
}

// Loads and stores share their forms: d(a), the same with update, a+b, and a+b with update.
enum class Form
{
  D,
  DU,
  X,
  XU,
};
#define FAST_FORMS(NAME, HANDLER)                                                                  \
  template <class T>                                                                               \
  Op NAME(UGeckoInstruction inst, Form form)                                                       \
  {                                                                                                \
    switch (form)                                                                                  \
    {                                                                                              \
    case Form::D:                                                                                  \
      return inst.RA ? HANDLER<T, EA::BaseImm, false> : HANDLER<T, EA::Imm, false>;                \
    case Form::DU:                                                                                 \
      return HANDLER<T, EA::BaseImm, true>;                                                        \
    case Form::X:                                                                                  \
      return inst.RA ? HANDLER<T, EA::BaseIndex, false> : HANDLER<T, EA::Index, false>;            \
    default:                                                                                       \
      return HANDLER<T, EA::BaseIndex, true>;                                                      \
    }                                                                                              \
  }
FAST_FORMS(IntLoad, LoadInt)
FAST_FORMS(IntStore, StoreInt)
FAST_FORMS(FloatLoad, LoadFloat)
FAST_FORMS(FloatStore, StoreFloat)
#undef FAST_FORMS

template <bool update>
Op PairedLoad(UGeckoInstruction inst)
{
  if (!inst.RA && !update)
    return inst.W ? LoadPaired<EA::Imm, false, true> : LoadPaired<EA::Imm, false, false>;
  return inst.W ? LoadPaired<EA::BaseImm, update, true> : LoadPaired<EA::BaseImm, update, false>;
}
template <bool update>
Op PairedStore(UGeckoInstruction inst)
{
  if (!inst.RA && !update)
    return inst.W ? StorePaired<EA::Imm, false, true> : StorePaired<EA::Imm, false, false>;
  return inst.W ? StorePaired<EA::BaseImm, update, true> : StorePaired<EA::BaseImm, update, false>;
}

inline bool IsNop(UGeckoInstruction inst)
{
  return inst.hex == 0x60000000;
}

// memory: plain loads and stores may skip the MMU. fprf: this instruction's FPRF result is wanted.
inline Choice Pick(UGeckoInstruction inst, bool memory, bool fprf)
{
  const u32 simm = u32(s32{inst.SIMM_16});
  const u16 d = GprOffset(inst.RD), a = GprOffset(inst.RA), b = GprOffset(inst.RB);
  const u16 fd = PsOffset(inst.FD), fa = PsOffset(inst.FA), fb = PsOffset(inst.FB),
            fc = PsOffset(inst.FC);

  const auto choose = [&](Op op, u16 d_, u16 a_, u16 b_, u16 c_, u32 imm) {
    return Choice{op, {d_, a_, b_, c_, imm, inst}};
  };
  const auto load = [&](Op op) { return memory ? choose(op, d, a, b, 0, simm) : Choice{}; };
  const auto load_float = [&](Op op) { return memory ? choose(op, fd, a, b, 0, simm) : Choice{}; };
  const auto paired = [&](Op op) {
    return memory ? choose(op, fd, a, 0, SprOffset(SPR_GQR0 + inst.I), u32(s32{inst.SIMM_12})) :
                    Choice{};
  };
  // Integer instructions that read RS and write RA.
  const auto logic = [&](Op op, u32 imm = 0, u16 c = 0) { return choose(op, a, d, b, c, imm); };
  // Floating point instructions that change FPSCR or CR1 have no fast handler.
  const auto fp = [&](Op op) { return choose(op, fd, fa, fb, fc, 0); };
  const auto compare = [&](Op op, u32 imm = 0) {
    return choose(op, CrOffset(inst.CRFD), a, b, 0, imm);
  };

  switch (inst.OPCD)
  {
  case 4:
    if (inst.Rc)
      return {};
    switch (inst.SUBOP10)
    {
    case 0:   // ps_cmpu0
    case 32:  // ps_cmpo0
      return choose(fprf ? FloatCompare<true> : FloatCompare<false>, CrOffset(inst.CRFD), fa, fb, 0,
                    0);
    case 40:
      return fp(FloatMove<Sign::Flip, true>);
    case 72:
      return fp(FloatMove<Sign::Keep, true>);
    case 136:
      return fp(FloatMove<Sign::Set, true>);
    case 264:
      return fp(FloatMove<Sign::Clear, true>);
    case 528:
      return fp(PairedMerge<0, 0>);
    case 560:
      return fp(PairedMerge<0, 1>);
    case 592:
      return fp(PairedMerge<1, 0>);
    case 624:
      return fp(PairedMerge<1, 1>);
    }
    switch (inst.SUBOP5)
    {
    case 10:
      return fp(fprf ? PairedSum<0, true> : PairedSum<0, false>);
    case 11:
      return fp(fprf ? PairedSum<1, true> : PairedSum<1, false>);
    case 12:
      return fp(fprf ? FloatPaired<Fp::Mul, 0, 0, true> : FloatPaired<Fp::Mul, 0, 0, false>);
    case 13:
      return fp(fprf ? FloatPaired<Fp::Mul, 1, 1, true> : FloatPaired<Fp::Mul, 1, 1, false>);
    case 14:
      return fp(fprf ? FloatPaired<Fp::MAdd, 0, 0, true> : FloatPaired<Fp::MAdd, 0, 0, false>);
    case 15:
      return fp(fprf ? FloatPaired<Fp::MAdd, 1, 1, true> : FloatPaired<Fp::MAdd, 1, 1, false>);
    case 20:
      return fp(fprf ? FloatPaired<Fp::Sub, 0, 1, true> : FloatPaired<Fp::Sub, 0, 1, false>);
    case 21:
      return fp(fprf ? FloatPaired<Fp::Add, 0, 1, true> : FloatPaired<Fp::Add, 0, 1, false>);
    case 25:
      return fp(fprf ? FloatPaired<Fp::Mul, 0, 1, true> : FloatPaired<Fp::Mul, 0, 1, false>);
    case 28:
      return fp(fprf ? FloatPaired<Fp::MSub, 0, 1, true> : FloatPaired<Fp::MSub, 0, 1, false>);
    case 29:
      return fp(fprf ? FloatPaired<Fp::MAdd, 0, 1, true> : FloatPaired<Fp::MAdd, 0, 1, false>);
    case 30:
      return fp(fprf ? FloatPaired<Fp::NMSub, 0, 1, true> : FloatPaired<Fp::NMSub, 0, 1, false>);
    case 31:
      return fp(fprf ? FloatPaired<Fp::NMAdd, 0, 1, true> : FloatPaired<Fp::NMAdd, 0, 1, false>);
    case 23:
      return fp(FloatSelect<true>);
    }
    return {};
  case 7:
    return choose(Integer<Int::MulI, false>, d, a, 0, 0, simm);
  case 8:
    return choose(Integer<Int::SubfIC, false>, d, a, 0, 0, simm);
  case 10:
    return compare(Compare<false, true>, inst.UIMM);
  case 11:
    return compare(Compare<true, true>, simm);
  case 12:
    return choose(Integer<Int::AddIC, false>, d, a, 0, 0, simm);
  case 13:
    return choose(Integer<Int::AddIC, true>, d, a, 0, 0, simm);
  case 14:
    return choose(inst.RA ? Integer<Int::AddI, false> : Integer<Int::Load, false>, d, a, 0, 0,
                  simm);
  case 15:
    return choose(inst.RA ? Integer<Int::AddI, false> : Integer<Int::Load, false>, d, a, 0, 0,
                  simm << 16);
  case 19:
  {
    const auto bits = [&](Op op) { return choose(op, inst.CRBD, inst.CRBA, inst.CRBB, 0, 0); };
    switch (inst.SUBOP10)
    {
    case 33:
      return bits(ConditionBits<0b0001>);  // crnor
    case 129:
      return bits(ConditionBits<0b0100>);  // crandc
    case 193:
      return bits(ConditionBits<0b0110>);  // crxor
    case 225:
      return bits(ConditionBits<0b0111>);  // crnand
    case 257:
      return bits(ConditionBits<0b1000>);  // crand
    case 289:
      return bits(ConditionBits<0b1001>);  // creqv
    case 417:
      return bits(ConditionBits<0b1101>);  // crorc
    case 449:
      return bits(ConditionBits<0b1110>);  // cror
    }
    return {};
  }
  case 20:
    return logic(WithRc<Int::Rlwimi>(inst), MakeRotationMask(inst.MB, inst.ME), inst.SH);
  case 21:
    return logic(WithRc<Int::Rlwinm>(inst), MakeRotationMask(inst.MB, inst.ME), inst.SH);
  case 24:
    return logic(Integer<Int::OrI, false>, inst.UIMM);
  case 25:
    return logic(Integer<Int::OrI, false>, inst.UIMM << 16);
  case 26:
    return logic(Integer<Int::XorI, false>, inst.UIMM);
  case 27:
    return logic(Integer<Int::XorI, false>, inst.UIMM << 16);
  case 28:
    return logic(Integer<Int::AndI, true>, inst.UIMM);
  case 29:
    return logic(Integer<Int::AndI, true>, inst.UIMM << 16);
  case 31:
    switch (inst.SUBOP10)
    {
    case 0:
      return compare(Compare<true, false>);
    case 32:
      return compare(Compare<false, false>);
    case 8:
      return choose(WithRc<Int::SubfC>(inst), d, a, b, 0, 0);
    case 10:
      return choose(WithRc<Int::AddC>(inst), d, a, b, 0, 0);
    case 11:
      return choose(WithRc<Int::MulHWU>(inst), d, a, b, 0, 0);
    case 75:
      return choose(WithRc<Int::MulHW>(inst), d, a, b, 0, 0);
    case 136:
      return choose(WithRc<Int::SubfE>(inst), d, a, b, 0, 0);
    case 138:
      return choose(WithRc<Int::AddE>(inst), d, a, b, 0, 0);
    case 200:
      return choose(WithRc<Int::SubfZE>(inst), d, a, b, 0, 0);
    case 202:
      return choose(WithRc<Int::AddZE>(inst), d, a, b, 0, 0);
    case 459:
      return choose(WithRc<Int::DivWU>(inst), d, a, b, 0, 0);
    case 491:
      return choose(WithRc<Int::DivW>(inst), d, a, b, 0, 0);
    case 792:
      return logic(WithRc<Int::Sraw>(inst));
    case 83:
      return choose(MovePrivileged, d, MsrOffset(), 0, 0, 0);
    case 40:
      return choose(WithRc<Int::Sub>(inst), d, a, b, 0, 0);
    case 104:
      return choose(WithRc<Int::Neg>(inst), d, a, b, 0, 0);
    case 235:
      return choose(WithRc<Int::Mul>(inst), d, a, b, 0, 0);
    case 266:
      return choose(WithRc<Int::Add>(inst), d, a, b, 0, 0);
    case 24:
      return logic(WithRc<Int::Slw>(inst));
    case 26:
      return logic(WithRc<Int::CntLZ>(inst));
    case 28:
      return logic(WithRc<Int::And>(inst));
    case 60:
      return logic(WithRc<Int::AndC>(inst));
    case 124:
      return logic(WithRc<Int::Nor>(inst));
    case 284:
      return logic(WithRc<Int::Eqv>(inst));
    case 316:
      return logic(WithRc<Int::Xor>(inst));
    case 412:
      return logic(WithRc<Int::OrC>(inst));
    case 444:
      return logic(inst.RS == inst.RB ? WithRc<Int::Move>(inst) : WithRc<Int::Or>(inst));
    case 476:
      return logic(WithRc<Int::Nand>(inst));
    case 536:
      return logic(WithRc<Int::Srw>(inst));
    case 824:
      return logic(WithRc<Int::Srawi>(inst), (1u << inst.SH) - 1, inst.SH);
    case 922:
      return logic(WithRc<Int::ExtSH>(inst));
    case 954:
      return logic(WithRc<Int::ExtSB>(inst));
    case 339:  // mfspr
    case 467:  // mtspr
    {
      const u32 spr = (inst.SPRU << 5) | (inst.SPRL & 0x1F);
      const bool anyone = spr == SPR_LR || spr == SPR_CTR;
      if (!anyone && !IsPlainSpr(spr))
        return {};
      const bool to_spr = inst.SUBOP10 == 467;
      return choose(anyone ? MoveSpecial : MovePrivileged, to_spr ? SprOffset(spr) : d, to_spr ? d : SprOffset(spr), 0, 0, 0);
    }
    case 23:
      return load(IntLoad<u32>(inst, Form::X));
    case 55:
      return load(IntLoad<u32>(inst, Form::XU));
    case 87:
      return load(IntLoad<u8>(inst, Form::X));
    case 119:
      return load(IntLoad<u8>(inst, Form::XU));
    case 279:
      return load(IntLoad<u16>(inst, Form::X));
    case 311:
      return load(IntLoad<u16>(inst, Form::XU));
    case 343:
      return load(IntLoad<s16>(inst, Form::X));
    case 375:
      return load(IntLoad<s16>(inst, Form::XU));
    case 151:
      return load(IntStore<u32>(inst, Form::X));
    case 183:
      return load(IntStore<u32>(inst, Form::XU));
    case 215:
      return load(IntStore<u8>(inst, Form::X));
    case 247:
      return load(IntStore<u8>(inst, Form::XU));
    case 407:
      return load(IntStore<u16>(inst, Form::X));
    case 439:
      return load(IntStore<u16>(inst, Form::XU));
    case 535:
      return load_float(FloatLoad<u32>(inst, Form::X));
    case 567:
      return load_float(FloatLoad<u32>(inst, Form::XU));
    case 599:
      return load_float(FloatLoad<u64>(inst, Form::X));
    case 631:
      return load_float(FloatLoad<u64>(inst, Form::XU));
    case 663:
      return load_float(FloatStore<u32>(inst, Form::X));
    case 695:
      return load_float(FloatStore<u32>(inst, Form::XU));
    case 727:
      return load_float(FloatStore<u64>(inst, Form::X));
    case 759:
      return load_float(FloatStore<u64>(inst, Form::XU));
    }
    return {};
  case 32:
    return load(IntLoad<u32>(inst, Form::D));
  case 33:
    return load(IntLoad<u32>(inst, Form::DU));
  case 34:
    return load(IntLoad<u8>(inst, Form::D));
  case 35:
    return load(IntLoad<u8>(inst, Form::DU));
  case 36:
    return load(IntStore<u32>(inst, Form::D));
  case 37:
    return load(IntStore<u32>(inst, Form::DU));
  case 38:
    return load(IntStore<u8>(inst, Form::D));
  case 39:
    return load(IntStore<u8>(inst, Form::DU));
  case 40:
    return load(IntLoad<u16>(inst, Form::D));
  case 41:
    return load(IntLoad<u16>(inst, Form::DU));
  case 42:
    return load(IntLoad<s16>(inst, Form::D));
  case 43:
    return load(IntLoad<s16>(inst, Form::DU));
  case 44:
    return load(IntStore<u16>(inst, Form::D));
  case 45:
    return load(IntStore<u16>(inst, Form::DU));
  case 46:
    return load(inst.RA ? LoadMultiple<false> : LoadMultiple<true>);
  case 47:
    return load(inst.RA ? StoreMultiple<false> : StoreMultiple<true>);
  case 48:
    return load_float(FloatLoad<u32>(inst, Form::D));
  case 49:
    return load_float(FloatLoad<u32>(inst, Form::DU));
  case 50:
    return load_float(FloatLoad<u64>(inst, Form::D));
  case 51:
    return load_float(FloatLoad<u64>(inst, Form::DU));
  case 52:
    return load_float(FloatStore<u32>(inst, Form::D));
  case 53:
    return load_float(FloatStore<u32>(inst, Form::DU));
  case 54:
    return load_float(FloatStore<u64>(inst, Form::D));
  case 55:
    return load_float(FloatStore<u64>(inst, Form::DU));
  case 56:
    return paired(PairedLoad<false>(inst));
  case 57:
    return paired(PairedLoad<true>(inst));
  case 60:
    return paired(PairedStore<false>(inst));
  case 61:
    return paired(PairedStore<true>(inst));
  case 59:
    if (inst.Rc)
      return {};
    switch (inst.SUBOP5)
    {
    case 20:
      return fp(fprf ? FloatSingle<Fp::Sub, true> : FloatSingle<Fp::Sub, false>);
    case 21:
      return fp(fprf ? FloatSingle<Fp::Add, true> : FloatSingle<Fp::Add, false>);
    case 25:
      return fp(fprf ? FloatSingle<Fp::Mul, true> : FloatSingle<Fp::Mul, false>);
    case 28:
      return fp(fprf ? FloatSingle<Fp::MSub, true> : FloatSingle<Fp::MSub, false>);
    case 29:
      return fp(fprf ? FloatSingle<Fp::MAdd, true> : FloatSingle<Fp::MAdd, false>);
    case 30:
      return fp(fprf ? FloatSingle<Fp::NMSub, true> : FloatSingle<Fp::NMSub, false>);
    case 31:
      return fp(fprf ? FloatSingle<Fp::NMAdd, true> : FloatSingle<Fp::NMAdd, false>);
    }
    return {};
  case 63:
    if (inst.Rc)
      return {};
    switch (inst.SUBOP10)
    {
    case 0:   // fcmpu
    case 32:  // fcmpo
      return choose(fprf ? FloatCompare<true> : FloatCompare<false>, CrOffset(inst.CRFD), fa, fb, 0,
                    0);
    case 12:
      return fp(fprf ? RoundToSingle<true> : RoundToSingle<false>);
    case 15:
      return fp(ToIntegerTruncate);
    case 40:
      return fp(FloatMove<Sign::Flip, false>);
    case 72:
      return fp(FloatMove<Sign::Keep, false>);
    case 136:
      return fp(FloatMove<Sign::Set, false>);
    case 264:
      return fp(FloatMove<Sign::Clear, false>);
    }
    switch (inst.SUBOP5)
    {
    case 23:
      return fp(FloatSelect<false>);
    case 20:
      return fp(fprf ? FloatDouble<Fp::Sub, true> : FloatDouble<Fp::Sub, false>);
    case 21:
      return fp(fprf ? FloatDouble<Fp::Add, true> : FloatDouble<Fp::Add, false>);
    case 25:
      return fp(fprf ? FloatDouble<Fp::Mul, true> : FloatDouble<Fp::Mul, false>);
    case 28:
      return fp(fprf ? FloatDouble<Fp::MSub, true> : FloatDouble<Fp::MSub, false>);
    case 29:
      return fp(fprf ? FloatDouble<Fp::MAdd, true> : FloatDouble<Fp::MAdd, false>);
    case 30:
      return fp(fprf ? FloatDouble<Fp::NMSub, true> : FloatDouble<Fp::NMSub, false>);
    case 31:
      return fp(fprf ? FloatDouble<Fp::NMAdd, true> : FloatDouble<Fp::NMAdd, false>);
    }
    return {};
  }
  return {};
}

#undef NEXT
#undef SLOW
#undef LEAVE
#undef FAST_NEXT
#undef FAST_CALL
#undef FAST_TAIL
}  // namespace FastOps

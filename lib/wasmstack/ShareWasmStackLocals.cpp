//===- ShareWasmStackLocals.cpp - Reuse locals ------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Linear scan over the instruction sequence. The live range of a local reaches
// from its first write to its last read, so it covers a single interval. Only a
// local whose first write runs before every other access is shared: any other
// one may be read before it is written, which yields zero or the value of an
// earlier loop iteration.
//
//===----------------------------------------------------------------------===//

#include "wasmstack/WasmStackOps.h"
#include "wasmstack/WasmStackPasses.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include <functional>
#include <queue>

namespace mlir::wasmstack {

#define GEN_PASS_DEF_SHAREWASMSTACKLOCALS
#include "wasmstack/WasmStackPasses.h.inc"

namespace {

struct LiveRange {
  uint32_t local = 0;
  unsigned start = 0;
  unsigned end = 0;
  /// Whether the first write runs before every other access.
  bool startsAtWrite = false;
  /// Whether the block of the first write is still being visited. Control
  /// enters a nested block only through the operation that holds it, so exactly
  /// the accesses up to the end of that block run after the write.
  bool isInScope = false;
};

class LiveRangeAnalysis {
public:
  explicit LiveRangeAnalysis(FuncOp func)
      : numParams(func.getFuncType().getNumInputs()) {
    visitBlock(func.getBody().front());
  }

  /// The ranges of all accessed locals in the order of their first access.
  ArrayRef<LiveRange> getRanges() const { return ranges; }

private:
  struct EnclosingLoop {
    unsigned start;
    /// Indices of ranges that began before the loop: every iteration reads
    /// these locals, so they stay live until the loop ends.
    SmallVector<size_t> liveThroughout;
  };

  void visitBlock(Block &block) {
    size_t firstOfBlock = scopedRanges.size();
    for (Operation &op : block)
      visitOperation(&op);
    for (size_t range : ArrayRef(scopedRanges).drop_front(firstOfBlock))
      ranges[range].isInScope = false;
    scopedRanges.truncate(firstOfBlock);
  }

  void visitOperation(Operation *op) {
    unsigned position = nextPosition++;
    llvm::TypeSwitch<Operation *>(op)
        .Case([&](LocalGetOp get) {
          visitAccess(get.getIndex(), position, /*isWrite=*/false);
        })
        .Case<LocalSetOp, LocalTeeOp>([&](auto write) {
          visitAccess(write.getIndex(), position, /*isWrite=*/true);
        })
        .Case([&](LoopOp loop) {
          loops.push_back({position, {}});
          visitRegions(loop);
          for (size_t range : loops.pop_back_val().liveThroughout)
            ranges[range].end = nextPosition;
          ++nextPosition;
        })
        .Default([&](Operation *) { visitRegions(op); });
  }

  void visitRegions(Operation *op) {
    for (Region &region : op->getRegions())
      for (Block &block : region)
        visitBlock(block);
  }

  void visitAccess(uint32_t local, unsigned position, bool isWrite) {
    if (local < numParams)
      return;

    auto [it, isFirstAccess] = rangeOfLocal.try_emplace(local, ranges.size());
    size_t index = it->second;
    if (isFirstAccess) {
      ranges.push_back({local, position, position, /*startsAtWrite=*/isWrite,
                        /*isInScope=*/isWrite});
      if (isWrite)
        scopedRanges.push_back(index);
      return;
    }

    LiveRange &range = ranges[index];
    range.startsAtWrite &= range.isInScope;
    range.end = position;
    auto *outermostLaterLoop =
        llvm::partition_point(loops, [&](const EnclosingLoop &loop) {
          return loop.start < range.start;
        });
    if (outermostLaterLoop != loops.end())
      outermostLaterLoop->liveThroughout.push_back(index);
  }

  uint32_t numParams;
  unsigned nextPosition = 0;
  SmallVector<LiveRange> ranges;
  DenseMap<uint32_t, size_t> rangeOfLocal;
  /// Ranges that started in the blocks being visited, innermost block last.
  SmallVector<size_t> scopedRanges;
  SmallVector<EnclosingLoop> loops;
};

/// Hands out local indices, preferring the one freed last: it often holds the
/// value that is about to be copied into the new local.
class LocalSlots {
public:
  explicit LocalSlots(uint32_t numParams) : numParams(numParams) {}

  uint32_t allocate(const LiveRange &range, Type type) {
    while (!active.empty() && active.top().end < range.start) {
      uint32_t expired = active.top().slot;
      freeSlots[types[expired - numParams]].push_back(expired);
      active.pop();
    }

    uint32_t slot;
    SmallVector<uint32_t> &reusable = freeSlots[type];
    if (range.startsAtWrite && !reusable.empty()) {
      slot = reusable.pop_back_val();
    } else {
      slot = numParams + types.size();
      types.push_back(type);
    }
    if (range.startsAtWrite)
      active.push({range.end, slot});
    return slot;
  }

  ArrayRef<Type> getTypes() const { return types; }

private:
  struct Occupied {
    unsigned end;
    uint32_t slot;
    bool operator>(const Occupied &other) const {
      return std::tie(end, slot) > std::tie(other.end, other.slot);
    }
  };

  uint32_t numParams;
  SmallVector<Type> types;
  DenseMap<Type, SmallVector<uint32_t>> freeSlots;
  std::priority_queue<Occupied, std::vector<Occupied>, std::greater<>> active;
};

} // namespace

static void renameLocals(FuncOp func,
                         const DenseMap<uint32_t, uint32_t> &slotOfLocal) {
  func.walk([&](Operation *op) {
    llvm::TypeSwitch<Operation *>(op).Case<LocalGetOp, LocalSetOp, LocalTeeOp>(
        [&](auto access) {
          auto slot = slotOfLocal.find(access.getIndex());
          if (slot != slotOfLocal.end())
            access.setIndex(slot->second);
        });
  });
}

static void replaceDeclarations(FuncOp func, ArrayRef<LocalOp> oldLocals,
                                ArrayRef<Type> newTypes) {
  Block &entry = func.getBody().front();
  OpBuilder builder(&entry, entry.begin());
  uint32_t nextIndex = func.getFuncType().getNumInputs();
  for (Type type : newTypes)
    LocalOp::create(builder, func.getLoc(), nextIndex++, type);
  for (LocalOp local : oldLocals)
    local.erase();
}

static void shareLocals(FuncOp func) {
  auto declarations = llvm::to_vector(func.getBody().front().getOps<LocalOp>());
  DenseMap<uint32_t, Type> typeOfLocal;
  for (LocalOp local : declarations)
    typeOfLocal[local.getIndex()] = local.getTypeAttr().getValue();

  LiveRangeAnalysis liveness(func);
  LocalSlots slots(func.getFuncType().getNumInputs());
  DenseMap<uint32_t, uint32_t> slotOfLocal;
  for (const LiveRange &range : liveness.getRanges())
    slotOfLocal[range.local] =
        slots.allocate(range, typeOfLocal.at(range.local));

  renameLocals(func, slotOfLocal);
  replaceDeclarations(func, declarations, slots.getTypes());
}

static void eraseSelfCopies(FuncOp func) {
  SmallVector<LocalSetOp> sets;
  func.walk([&](LocalSetOp set) { sets.push_back(set); });
  for (LocalSetOp set : sets) {
    auto get = dyn_cast_if_present<LocalGetOp>(set->getPrevNode());
    if (!get || get.getIndex() != set.getIndex())
      continue;
    set.erase();
    get.erase();
  }
}

namespace {
struct ShareWasmStackLocals final
    : impl::ShareWasmStackLocalsBase<ShareWasmStackLocals> {
  using ShareWasmStackLocalsBase::ShareWasmStackLocalsBase;

  void runOnOperation() override {
    getOperation().walk([](FuncOp func) {
      shareLocals(func);
      eraseSelfCopies(func);
      return WalkResult::skip();
    });
  }
};
} // namespace

} // namespace mlir::wasmstack

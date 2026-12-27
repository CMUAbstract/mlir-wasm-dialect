//===- FoldWasmStackLocals.cpp - Remove redundant locals --------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "wasmstack/WasmStackOps.h"
#include "wasmstack/WasmStackPasses.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/TypeSwitch.h"

namespace mlir::wasmstack {

#define GEN_PASS_DEF_FOLDWASMSTACKLOCALS
#include "wasmstack/WasmStackPasses.h.inc"

namespace {
struct LocalAccesses {
  SmallVector<LocalGetOp> gets;
  SmallVector<LocalSetOp> sets;
  SmallVector<LocalTeeOp> tees;

  bool empty() const { return gets.empty() && sets.empty() && tees.empty(); }
};
} // namespace

using AccessesByLocal = llvm::DenseMap<uint32_t, LocalAccesses>;

static AccessesByLocal collectAccesses(FuncOp func) {
  AccessesByLocal accesses;
  func.walk([&](Operation *op) {
    llvm::TypeSwitch<Operation *>(op)
        .Case([&](LocalGetOp get) {
          accesses[get.getIndex()].gets.push_back(get);
        })
        .Case([&](LocalSetOp set) {
          accesses[set.getIndex()].sets.push_back(set);
        })
        .Case([&](LocalTeeOp tee) {
          accesses[tee.getIndex()].tees.push_back(tee);
        });
  });
  return accesses;
}

/// Whether every path to `op` passes through `earlier`. Control enters a nested
/// region only through the operation that holds it, so this is the case for all
/// operations after `earlier` in its block, at any depth.
static bool alwaysRunsAfter(Operation *op, Operation *earlier) {
  Operation *ancestor = earlier->getBlock()->findAncestorOpInBlock(*op);
  return ancestor && earlier->isBeforeInBlock(ancestor);
}

/// Repeats the constant a local holds in place of every read of the local.
static void forwardConstant(const LocalAccesses &accesses) {
  if (accesses.sets.size() != 1 || !accesses.tees.empty())
    return;
  LocalSetOp set = accesses.sets.front();
  Operation *constant = set->getPrevNode();
  if (!isa_and_present<I32ConstOp, I64ConstOp, F32ConstOp, F64ConstOp>(
          constant) ||
      !llvm::all_of(accesses.gets,
                    [&](LocalGetOp get) { return alwaysRunsAfter(get, set); }))
    return;
  for (LocalGetOp get : accesses.gets) {
    OpBuilder(get).clone(*constant);
    get.erase();
  }
  set.erase();
  constant->erase();
}

static void forwardConstants(FuncOp func) {
  AccessesByLocal accesses = collectAccesses(func);
  // A parameter has a value before its first local.set.
  for (LocalOp local : func.getBody().front().getOps<LocalOp>())
    forwardConstant(accesses.lookup(local.getIndex()));
}

static void formTees(FuncOp func) {
  SmallVector<LocalSetOp> sets;
  func.walk([&](LocalSetOp set) { sets.push_back(set); });
  for (LocalSetOp set : sets) {
    auto get = dyn_cast_if_present<LocalGetOp>(set->getNextNode());
    if (!get || get.getIndex() != set.getIndex())
      continue;
    OpBuilder builder(set);
    LocalTeeOp::create(builder, set.getLoc(), set.getIndex(), set.getType());
    get.erase();
    set.erase();
  }
}

static void eraseUnreadTees(FuncOp func) {
  AccessesByLocal accesses = collectAccesses(func);
  func.walk([&](LocalTeeOp tee) {
    if (accesses.lookup(tee.getIndex()).gets.empty())
      tee.erase();
  });
}

/// Local indices have no gaps, so the locals after an erased one move up.
static void eraseUnusedLocals(FuncOp func) {
  AccessesByLocal accesses = collectAccesses(func);
  uint32_t nextIndex = func.getFuncType().getNumInputs();
  auto locals = llvm::to_vector(func.getBody().front().getOps<LocalOp>());
  for (LocalOp local : locals) {
    const LocalAccesses &uses = accesses[local.getIndex()];
    if (uses.empty()) {
      local.erase();
      continue;
    }
    uint32_t index = nextIndex++;
    local.setIndex(index);
    for (LocalGetOp get : uses.gets)
      get.setIndex(index);
    for (LocalSetOp set : uses.sets)
      set.setIndex(index);
    for (LocalTeeOp tee : uses.tees)
      tee.setIndex(index);
  }
}

namespace {
struct FoldWasmStackLocals final
    : impl::FoldWasmStackLocalsBase<FoldWasmStackLocals> {
  using FoldWasmStackLocalsBase::FoldWasmStackLocalsBase;

  void runOnOperation() override {
    getOperation().walk([](FuncOp func) {
      forwardConstants(func);
      formTees(func);
      eraseUnreadTees(func);
      eraseUnusedLocals(func);
      return WalkResult::skip();
    });
  }
};
} // namespace

} // namespace mlir::wasmstack

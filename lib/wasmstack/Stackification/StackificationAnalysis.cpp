//===- StackificationAnalysis.cpp - Stackification analysis -----*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements analysis utilities for stackification.
//
//===----------------------------------------------------------------------===//

#include "StackificationAnalysis.h"
#include "WAMI/WAMIOps.h"
#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace mlir::wasmstack {

namespace {
/// WebAssembly has no volatile semantics, so memory accesses can be reordered
/// unless they have data dependencies.
struct DepInfo {
  bool readsMemory = false;
  bool writesMemory = false;
  bool hasSideEffects = false;
};
} // namespace

static DepInfo queryDependencies(Operation *op) {
  DepInfo info;

  // Cheap SSA-only operations are safe to reorder.
  if (isa<wasmssa::ConstOp, wasmssa::LocalGetOp, wasmssa::LocalSetOp,
          wasmssa::LocalTeeOp>(op)) {
    return info;
  }

  // Memory loads.
  if (isa<wami::LoadOp>(op)) {
    info.readsMemory = true;
    return info;
  }

  // Memory stores - both write memory and have side effects.
  if (isa<wami::StoreOp>(op)) {
    info.writesMemory = true;
    info.hasSideEffects = true;
    return info;
  }

  // Global reads behave like memory reads for ordering.
  if (isa<wasmssa::GlobalGetOp>(op)) {
    info.readsMemory = true;
    return info;
  }

  // Calls conservatively read/write memory and have side effects.
  if (isa<wasmssa::FuncCallOp>(op)) {
    info.hasSideEffects = true;
    info.readsMemory = true;
    info.writesMemory = true;
    return info;
  }

  // Trapping operations must not be moved across side effects.
  if (isa<wasmssa::DivSIOp, wasmssa::DivUIOp, wasmssa::RemSIOp,
          wasmssa::RemUIOp>(op)) {
    info.hasSideEffects = true;
    return info;
  }

  // Use memory effects interface when available.
  if (auto effectIface = dyn_cast<MemoryEffectOpInterface>(op)) {
    SmallVector<MemoryEffects::EffectInstance, 4> effects;
    effectIface.getEffects(effects);
    for (const auto &effect : effects) {
      if (isa<MemoryEffects::Read>(effect.getEffect())) {
        info.readsMemory = true;
        continue;
      }
      if (isa<MemoryEffects::Write>(effect.getEffect())) {
        info.writesMemory = true;
        continue;
      }
      if (isa<MemoryEffects::Allocate, MemoryEffects::Free>(
              effect.getEffect())) {
        info.readsMemory = true;
        info.writesMemory = true;
        info.hasSideEffects = true;
        continue;
      }
      info.hasSideEffects = true;
    }
    return info;
  }

  // Unknown operations are treated conservatively.
  info.readsMemory = true;
  info.writesMemory = true;
  info.hasSideEffects = true;
  return info;
}

static bool mayInterfere(const DepInfo &moved, const DepInfo &crossed) {
  bool memoryHazard =
      (moved.readsMemory && crossed.writesMemory) ||
      (moved.writesMemory && (crossed.readsMemory || crossed.writesMemory));
  return memoryHazard || moved.hasSideEffects || crossed.hasSideEffects;
}

bool isSafeToMove(Operation *defOp, Operation *insertBefore) {
  if (defOp->getBlock() != insertBefore->getBlock())
    return false;

  DepInfo defDeps = queryDependencies(defOp);
  Operation *crossed = defOp->getNextNode();
  for (; crossed && crossed != insertBefore; crossed = crossed->getNextNode())
    if (mayInterfere(defDeps, queryDependencies(crossed)))
      return false;
  bool insertBeforeFollowsDef = crossed == insertBefore;
  return insertBeforeFollowsDef;
}

bool shouldRematerialize(Operation *op) {
  return isa<wasmssa::ConstOp, wasmssa::LocalGetOp>(op);
}

} // namespace mlir::wasmstack

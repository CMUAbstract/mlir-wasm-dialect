//===- WasmStackEmitter.h - WasmStack code emitter --------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_WASMSTACK_STACKIFICATION_WASMSTACKEMITTER_H
#define LIB_WASMSTACK_STACKIFICATION_WASMSTACKEMITTER_H

#include "LocalAllocator.h"
#include "StackificationPlan.h"
#include "mlir/IR/Builders.h"

namespace mlir::wasmstack {

/// Emits the WasmStack function for the stackified, non-empty `srcFunc` at
/// the insertion point of `builder`.
LogicalResult emitWasmStackFunction(OpBuilder &builder,
                                    const LocalAllocator &allocator,
                                    const StackificationPlan &plan,
                                    wasmssa::FuncOp srcFunc);

} // namespace mlir::wasmstack

#endif // LIB_WASMSTACK_STACKIFICATION_WASMSTACKEMITTER_H

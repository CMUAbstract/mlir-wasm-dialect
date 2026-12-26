//===- OpcodeEmitter.h - WasmStack op to binary opcode emitter --*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_TARGET_WASMSTACK_OPCODEEMITTER_H
#define LIB_TARGET_WASMSTACK_OPCODEEMITTER_H

#include "BinaryWriter.h"
#include "IndexSpace.h"
#include "RelocationTracker.h"
#include "mlir/IR/Block.h"

namespace mlir::wasmstack {

/// Emits the operations of `block` followed by `end`, i.e. a function body
/// or a constant expression. With a `tracker`, indices that the linker must
/// patch are emitted as fixed-width relocation slots, recorded at their offset
/// in `writer`.
LogicalResult emitExpression(Block &block, BinaryWriter &writer,
                             const IndexSpace &indexSpace,
                             RelocationTracker *tracker = nullptr);

} // namespace mlir::wasmstack

#endif // LIB_TARGET_WASMSTACK_OPCODEEMITTER_H

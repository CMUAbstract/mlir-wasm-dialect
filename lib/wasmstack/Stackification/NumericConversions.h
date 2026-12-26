//===- NumericConversions.h - Numeric conversion selection ------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_WASMSTACK_STACKIFICATION_NUMERICCONVERSIONS_H
#define LIB_WASMSTACK_STACKIFICATION_NUMERICCONVERSIONS_H

#include "mlir/IR/Builders.h"

namespace mlir::wasmstack {

/// Emits the instruction for `op`, which converts its operand between an
/// integer and a floating-point type. Fails without a diagnostic if
/// WebAssembly has no instruction for the types.
LogicalResult emitIntFloatInstruction(OpBuilder &builder, Operation *op);

/// Emits the instruction that sign-extends the low `lowBits` bits of a `type`.
/// Fails without a diagnostic if WebAssembly has none.
LogicalResult emitSignExtendInstruction(OpBuilder &builder, Location loc,
                                        Type type, uint64_t lowBits);

} // namespace mlir::wasmstack

#endif // LIB_WASMSTACK_STACKIFICATION_NUMERICCONVERSIONS_H

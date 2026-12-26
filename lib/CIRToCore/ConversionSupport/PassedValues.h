//===- PassedValues.h - Values crossing a call boundary ---------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares how both sides of a call translate between converted
// ClangIR values and the wasm-level values the C ABI prescribes for them.
//
//===----------------------------------------------------------------------===//

#ifndef LIB_CIRTOCORE_CONVERSIONSUPPORT_PASSEDVALUES_H
#define LIB_CIRTOCORE_CONVERSIONSUPPORT_PASSEDVALUES_H

#include "../ConversionContext.h"

namespace mlir::cirtocore {

/// Returns the wasm-level values the sender of `value` passes. SRet results
/// have none and are not accepted.
FailureOr<SmallVector<Value>>
createPassedValues(ConversionContext &context, OpBuilder &builder, Location loc,
                   const ValuePassing &passing, Value value);

/// Rebuilds the converted value from the wasm-level values `passed`.
FailureOr<Value> createReceivedValue(ConversionContext &context,
                                     OpBuilder &builder, Location loc,
                                     const ValuePassing &passing,
                                     ValueRange passed);

} // namespace mlir::cirtocore

#endif // LIB_CIRTOCORE_CONVERSIONSUPPORT_PASSEDVALUES_H

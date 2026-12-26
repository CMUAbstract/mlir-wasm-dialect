//===- CIRConvertVarArgs.h - ClangIR variadic argument patterns -*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_CIRTOCORE_CONVERSIONPATTERNS_CIRCONVERTVARARGS_H
#define LIB_CIRTOCORE_CONVERSIONPATTERNS_CIRCONVERTVARARGS_H

#include "../ConversionContext.h"

namespace mlir::cirtocore {

/// Stores the variadic arguments of a call in a new stack buffer and returns
/// its address, which is zero if no argument occupies memory. `types` are the
/// ClangIR types of `arguments`.
FailureOr<Value> createVariadicBuffer(ConversionContext &context,
                                      OpBuilder &builder, Location loc,
                                      TypeRange types, ValueRange arguments);

} // namespace mlir::cirtocore

#endif // LIB_CIRTOCORE_CONVERSIONPATTERNS_CIRCONVERTVARARGS_H

//===- LibraryCalls.h - Calls of C library functions ------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares how conversion patterns call functions of the C library
// that the source program does not name.
//
//===----------------------------------------------------------------------===//

#ifndef LIB_CIRTOCORE_CONVERSIONSUPPORT_LIBRARYCALLS_H
#define LIB_CIRTOCORE_CONVERSIONSUPPORT_LIBRARYCALLS_H

#include "../ConversionContext.h"

namespace mlir::cirtocore {

/// C prototype of a library function in ClangIR types.
struct LibraryFunction {
  std::string name;
  SmallVector<Type> parameterTypes;
  Type resultType;
};

/// Calls `function` with converted arguments and returns the converted result,
/// which is null for a `void` function.
/// Declares the function unless the module already does, and rejects modules
/// that use its name for something incompatible.
FailureOr<Value> callLibraryFunction(ConversionContext &context,
                                     OpBuilder &builder, Location loc,
                                     const LibraryFunction &function,
                                     ArrayRef<Value> arguments);

/// Name of the variant of the libm function `doubleName` for the ClangIR
/// floating-point type `type`: `sin`, `sinf` or `sinl`.
std::string getMathFunctionName(StringRef doubleName, Type type);

} // namespace mlir::cirtocore

#endif // LIB_CIRTOCORE_CONVERSIONSUPPORT_LIBRARYCALLS_H

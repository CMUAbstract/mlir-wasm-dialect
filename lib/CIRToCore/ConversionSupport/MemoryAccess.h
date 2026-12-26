//===- MemoryAccess.h - Loads, stores and temporaries -----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_CIRTOCORE_CONVERSIONSUPPORT_MEMORYACCESS_H
#define LIB_CIRTOCORE_CONVERSIONSUPPORT_MEMORYACCESS_H

#include "../ConversionContext.h"

namespace mlir::cirtocore {

struct AccessFlags {
  std::optional<uint64_t> alignment;
  bool isVolatile = false;
};

/// Reads a value of the ClangIR type `type` from `address`. An aggregate is
/// copied into a fresh temporary, whose address is the value.
FailureOr<Value> loadValue(ConversionContext &context, OpBuilder &builder,
                           Location loc, Type type, Value address,
                           AccessFlags flags = {});

/// Writes `value`, the converted form of a value of the ClangIR type `type`,
/// to `address`.
LogicalResult storeValue(ConversionContext &context, OpBuilder &builder,
                         Location loc, Type type, Value value, Value address,
                         AccessFlags flags = {});

/// Reserves a frame slot that can hold one object of `type`.
Value createTemporary(ConversionContext &context, OpBuilder &builder,
                      Location loc, Type type);

void copyObject(ConversionContext &context, OpBuilder &builder, Location loc,
                Type type, Value destination, Value source);

} // namespace mlir::cirtocore

#endif // LIB_CIRTOCORE_CONVERSIONSUPPORT_MEMORYACCESS_H

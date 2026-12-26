//===- TypeEncoding.h - WasmStack type to binary encoding -------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_TARGET_WASMSTACK_TYPEENCODING_H
#define LIB_TARGET_WASMSTACK_TYPEENCODING_H

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Types.h"
#include "mlir/Support/LogicalResult.h"

namespace mlir::wasmstack {

class BinaryWriter;
class IndexSpace;

/// Returns the name of the continuation type that `type` is a reference to, or
/// null if it is no continuation reference.
FlatSymbolRefAttr getContTypeName(Type type);

/// Writes the value type encoding of `type`. Fails, without a diagnostic, on
/// types that have none, such as references to an undeclared continuation
/// type.
LogicalResult writeValType(BinaryWriter &writer, Type type,
                           const IndexSpace &indexSpace);

/// Writes the heap type immediate of the reference type `type`, with the
/// failure mode of `writeValType`.
LogicalResult writeHeapType(BinaryWriter &writer, Type type,
                            const IndexSpace &indexSpace);

} // namespace mlir::wasmstack

#endif // LIB_TARGET_WASMSTACK_TYPEENCODING_H

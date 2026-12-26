//===- LocalAllocator.h - Local variable allocation -------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_WASMSTACK_STACKIFICATION_LOCALALLOCATOR_H
#define LIB_WASMSTACK_STACKIFICATION_LOCALALLOCATOR_H

#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include <optional>

namespace mlir::wasmstack {

/// Assigns WebAssembly local indices: parameters take [0, numParams), then
/// the values of `localOrder` and `teeOrder` follow in that order.
class LocalAllocator {
public:
  LocalAllocator(wasmssa::FuncOp funcOp, ArrayRef<Value> localOrder,
                 ArrayRef<Value> teeOrder);

  std::optional<unsigned> getLocalIndex(Value value) const;

  unsigned getNumParams() const { return numParams; }

  /// Number of locals including parameters.
  unsigned getNumLocals() const { return localTypes.size(); }

  Type getLocalType(unsigned idx) const {
    assert(idx < localTypes.size() && "local index was not allocated");
    return localTypes[idx];
  }

private:
  DenseMap<Value, unsigned> localIndices;
  SmallVector<Type> localTypes;
  unsigned numParams;
};

} // namespace mlir::wasmstack

#endif // LIB_WASMSTACK_STACKIFICATION_LOCALALLOCATOR_H

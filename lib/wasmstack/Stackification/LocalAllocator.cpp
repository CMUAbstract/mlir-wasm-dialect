//===- LocalAllocator.cpp - Local variable allocation -----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the LocalAllocator class.
//
//===----------------------------------------------------------------------===//

#include "LocalAllocator.h"
#include "LoweringUtils.h"

namespace mlir::wasmstack {

static Type localStorageType(Value value) {
  Type type = value.getType();
  if (auto localRef = dyn_cast<wasmssa::LocalRefType>(type))
    type = localRef.getElementType();
  return toWasmStackType(type);
}

LocalAllocator::LocalAllocator(wasmssa::FuncOp funcOp,
                               ArrayRef<Value> localOrder,
                               ArrayRef<Value> teeOrder) {
  auto assignNextIndex = [&](Value value) {
    if (localIndices.try_emplace(value, localTypes.size()).second)
      localTypes.push_back(localStorageType(value));
  };

  if (!funcOp.getBody().empty())
    llvm::for_each(funcOp.getBody().front().getArguments(), assignNextIndex);
  numParams = localTypes.size();
  llvm::for_each(localOrder, assignNextIndex);
  llvm::for_each(teeOrder, assignNextIndex);
}

std::optional<unsigned> LocalAllocator::getLocalIndex(Value value) const {
  auto it = localIndices.find(value);
  if (it == localIndices.end())
    return std::nullopt;
  return it->second;
}

} // namespace mlir::wasmstack

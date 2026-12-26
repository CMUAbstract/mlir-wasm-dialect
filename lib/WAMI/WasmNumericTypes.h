//===- WasmNumericTypes.h - WebAssembly numeric types -----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_WAMI_WASMNUMERICTYPES_H
#define LIB_WAMI_WASMNUMERICTYPES_H

#include "mlir/IR/Types.h"

namespace mlir::wami {

inline bool isWasmInteger(Type type) {
  return type.isInteger(32) || type.isInteger(64);
}

inline bool isWasmFloat(Type type) { return type.isF32() || type.isF64(); }

inline bool isWasmNumericType(Type type) {
  return isWasmInteger(type) || isWasmFloat(type);
}

} // namespace mlir::wami

#endif // LIB_WAMI_WASMNUMERICTYPES_H

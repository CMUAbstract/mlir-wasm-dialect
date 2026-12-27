//===- FunctionLinkage.h - Link-time binding of functions -------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_WASMSTACK_STACKIFICATION_FUNCTIONLINKAGE_H
#define LIB_WASMSTACK_STACKIFICATION_FUNCTIONLINKAGE_H

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Operation.h"

namespace mlir::wasmstack {

/// How a function symbol binds at link time, read from the attributes the
/// front end leaves on a function: `sym_visibility = "private"` or
/// `wasm.binding = "local"` (C `static`), `wasm.binding = "weak"`,
/// `wasm.retain` (`__attribute__((used))`), `wasm.init_priority = N`
/// (constructor), and `exported` or `wasm.export_name = "name"`.
struct FunctionLinkage {
  bool isLocal = false;
  bool isWeak = false;
  bool isRetained = false;
  /// Null unless the function is a constructor.
  IntegerAttr initPriority;
  /// Null unless the host sees the function.
  StringAttr exportName;

  /// Reports malformed attributes on `funcOp`.
  static FailureOr<FunctionLinkage> get(Operation *funcOp);
};

} // namespace mlir::wasmstack

#endif // LIB_WASMSTACK_STACKIFICATION_FUNCTIONLINKAGE_H

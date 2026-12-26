//===- CoroIntrinsics.h - Coro intrinsic naming ABI -------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the `coro.<op>.<kind>` / `coro.impl.<kind>` symbol naming
// convention shared by the Coro passes.
//
//===----------------------------------------------------------------------===//

#ifndef LIB_CORO_COROINTRINSICS_H
#define LIB_CORO_COROINTRINSICS_H

#include "mlir/IR/BuiltinAttributes.h"

#include "llvm/ADT/StringRef.h"

#include <optional>
#include <string>

namespace mlir::coro {

enum class CoroIntrinsicOp {
  Spawn,
  Resume,
  Yield,
  IsDone,
  Cancel,
};

struct CoroIntrinsicRef {
  CoroIntrinsicOp op;
  StringRef kind;
};

/// Returns `<op>` as spelled in `coro.<op>.<kind>`.
StringRef getCoroIntrinsicOpName(CoroIntrinsicOp op);

/// Parses `coro.<op>.<kind>`.
std::optional<CoroIntrinsicRef> parseCoroIntrinsicName(StringRef name);

bool isCoroIntrinsicSymbol(StringRef name);

/// Returns the intrinsic a direct call refers to, if any.
template <typename CallOpT>
std::optional<CoroIntrinsicRef> getCalledCoroIntrinsic(CallOpT callOp) {
  FlatSymbolRefAttr callee = callOp.getCalleeAttr();
  return callee ? parseCoroIntrinsicName(callee.getValue()) : std::nullopt;
}

/// Returns `<kind>` if `symName` is `coro.impl.<kind>`.
std::optional<StringRef> getCoroImplKind(StringRef symName);

std::string buildImplSymbolForKind(StringRef kind);

/// Replaces every character of `raw` outside [A-Za-z0-9_] with '_'.
std::string sanitizeSymbolPiece(StringRef raw);

} // namespace mlir::coro

#endif // LIB_CORO_COROINTRINSICS_H

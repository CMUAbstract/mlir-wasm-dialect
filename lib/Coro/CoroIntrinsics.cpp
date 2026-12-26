//===- CoroIntrinsics.cpp - Coro intrinsic naming ABI ---------------------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "CoroIntrinsics.h"

#include "llvm/ADT/Twine.h"
#include "llvm/Support/ErrorHandling.h"

namespace mlir::coro {

static constexpr StringLiteral implSymbolPrefix("coro.impl.");

StringRef getCoroIntrinsicOpName(CoroIntrinsicOp op) {
  switch (op) {
  case CoroIntrinsicOp::Spawn:
    return "spawn";
  case CoroIntrinsicOp::Resume:
    return "resume";
  case CoroIntrinsicOp::Yield:
    return "yield";
  case CoroIntrinsicOp::IsDone:
    return "is_done";
  case CoroIntrinsicOp::Cancel:
    return "cancel";
  }
  llvm_unreachable("unknown coro intrinsic op");
}

std::optional<CoroIntrinsicRef> parseCoroIntrinsicName(StringRef name) {
  if (!name.consume_front("coro."))
    return std::nullopt;
  auto [opName, kind] = name.split('.');
  if (kind.empty())
    return std::nullopt;
  for (CoroIntrinsicOp op :
       {CoroIntrinsicOp::Spawn, CoroIntrinsicOp::Resume, CoroIntrinsicOp::Yield,
        CoroIntrinsicOp::IsDone, CoroIntrinsicOp::Cancel}) {
    if (opName == getCoroIntrinsicOpName(op))
      return CoroIntrinsicRef{op, kind};
  }
  return std::nullopt;
}

bool isCoroIntrinsicSymbol(StringRef name) {
  return parseCoroIntrinsicName(name).has_value();
}

std::optional<StringRef> getCoroImplKind(StringRef symName) {
  if (!symName.consume_front(implSymbolPrefix))
    return std::nullopt;
  return symName;
}

std::string buildImplSymbolForKind(StringRef kind) {
  return (implSymbolPrefix + kind).str();
}

std::string sanitizeSymbolPiece(StringRef raw) {
  std::string out;
  out.reserve(raw.size());
  for (char c : raw) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
        (c >= '0' && c <= '9') || c == '_') {
      out.push_back(c);
    } else {
      out.push_back('_');
    }
  }
  if (out.empty())
    out = "anon";
  return out;
}

} // namespace mlir::coro

//===- Diagnostics.cpp - Rejection of unsupported ClangIR -------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Diagnostics.h"

#include "llvm/Support/raw_ostream.h"

namespace mlir::cirtocore {

LogicalResult unsupported(Location loc, const Twine &what) {
  return emitError(loc) << "convert-cir-to-core: unsupported " << what;
}

LogicalResult unsupportedOnType(Operation *op, Type type) {
  return unsupported(op->getLoc(), "'" + op->getName().getStringRef() +
                                       "' on " + describe(type));
}

template <typename PrintableT>
static std::string printToString(PrintableT printable) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  printable.print(stream);
  return text;
}

std::string describe(Type type) { return "'" + printToString(type) + "'"; }

std::string describe(Attribute attribute) {
  return "'" + printToString(attribute) + "'";
}

} // namespace mlir::cirtocore

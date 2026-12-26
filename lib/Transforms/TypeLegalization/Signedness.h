//===- Signedness.h - Signedness of integer operations ---------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_TRANSFORMS_TYPELEGALIZATION_SIGNEDNESS_H
#define LIB_TRANSFORMS_TYPELEGALIZATION_SIGNEDNESS_H

#include "mlir/Dialect/Arith/IR/Arith.h"

namespace mlir::transforms {

enum class Signedness { Unsigned, Signed };

inline bool isSignedPredicate(arith::CmpIPredicate predicate) {
  switch (predicate) {
  case arith::CmpIPredicate::slt:
  case arith::CmpIPredicate::sle:
  case arith::CmpIPredicate::sgt:
  case arith::CmpIPredicate::sge:
    return true;
  default:
    return false;
  }
}

} // namespace mlir::transforms

#endif // LIB_TRANSFORMS_TYPELEGALIZATION_SIGNEDNESS_H

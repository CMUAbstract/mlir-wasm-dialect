//===- LanewiseOperations.h - Vector operations by lanes ---*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_CIRTOCORE_PREPARATION_LANEWISEOPERATIONS_H
#define LIB_CIRTOCORE_PREPARATION_LANEWISEOPERATIONS_H

#include "../ConversionContext.h"

namespace mlir::cirtocore {

/// Splits elementwise vector operations, comparisons and reductions into the
/// same scalar ClangIR operation on every lane, so that a lane means exactly
/// what the scalar patterns make it mean. This precedes the conversion because
/// a conversion pattern may not create operations that turn out to be
/// unsupported.
LogicalResult splitLanewiseOperations(ConversionContext &context);

} // namespace mlir::cirtocore

#endif // LIB_CIRTOCORE_PREPARATION_LANEWISEOPERATIONS_H

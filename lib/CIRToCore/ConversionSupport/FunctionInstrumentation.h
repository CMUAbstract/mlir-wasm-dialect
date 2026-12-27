//===- FunctionInstrumentation.h - Profiling hooks --------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_CIRTOCORE_CONVERSIONSUPPORT_FUNCTIONINSTRUMENTATION_H
#define LIB_CIRTOCORE_CONVERSIONSUPPORT_FUNCTIONINSTRUMENTATION_H

#include "../ConversionContext.h"

namespace mlir::cirtocore {

/// Rejects the instrumentation of a definition that needs a return address or
/// patchable code.
LogicalResult verifyInstrumentation(cir::FuncOp function);

/// Calls the hooks that `-pg` and `-finstrument-function-entry-bare` request
/// through attributes of `function`, a definition that passed
/// `verifyInstrumentation`.
LogicalResult callEntryHooks(ConversionContext &context, OpBuilder &builder,
                             cir::FuncOp function);

} // namespace mlir::cirtocore

#endif // LIB_CIRTOCORE_CONVERSIONSUPPORT_FUNCTIONINSTRUMENTATION_H

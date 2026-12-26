//===- CoroNormalize.cpp - Coro intrinsic declaration normalizer ----------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Coro/CoroPasses.h"
#include "CoroIntrinsics.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"

namespace mlir::coro {

#define GEN_PASS_DEF_CORONORMALIZE
#include "Coro/CoroPasses.h.inc"

namespace {
class CoroNormalize : public impl::CoroNormalizeBase<CoroNormalize> {
public:
  using impl::CoroNormalizeBase<CoroNormalize>::CoroNormalizeBase;

  void runOnOperation() final {
    for (func::FuncOp funcOp : getOperation().getOps<func::FuncOp>()) {
      if (!isCoroIntrinsicSymbol(funcOp.getSymName()))
        continue;
      if (!funcOp.isDeclaration()) {
        funcOp.emitError("coro intrinsic symbols must be declarations");
        return signalPassFailure();
      }
      funcOp.setVisibility(SymbolTable::Visibility::Private);
    }
  }
};
} // namespace

} // namespace mlir::coro

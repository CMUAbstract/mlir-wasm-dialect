//===- UbPoisonToZero.cpp - Replace ub.poison by zero -----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Transforms/TransformsPasses.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/BuiltinOps.h"

namespace mlir::transforms {

#define GEN_PASS_DEF_UBPOISONTOZERO
#include "Transforms/TransformsPasses.h.inc"

static bool hasZeroConstant(Type type) {
  return isa<IntegerType, IndexType, FloatType>(type);
}

static LogicalResult replaceByZero(ub::PoisonOp poison) {
  Type type = poison.getType();
  if (!hasZeroConstant(type))
    return poison.emitError()
           << "cannot replace poison of type " << type
           << " by a zero constant: only integer, index and floating-point "
              "types are supported";

  OpBuilder builder(poison);
  Value zero =
      arith::ConstantOp::create(builder, poison.getLoc(), type,
                                cast<TypedAttr>(builder.getZeroAttr(type)));
  poison.getResult().replaceAllUsesWith(zero);
  poison.erase();
  return success();
}

namespace {

struct UbPoisonToZero final : impl::UbPoisonToZeroBase<UbPoisonToZero> {
  using UbPoisonToZeroBase::UbPoisonToZeroBase;

  void runOnOperation() override {
    SmallVector<ub::PoisonOp> poisons;
    getOperation()->walk(
        [&](ub::PoisonOp poison) { poisons.push_back(poison); });

    for (ub::PoisonOp poison : poisons)
      if (failed(replaceByZero(poison)))
        signalPassFailure();
  }
};

} // namespace

} // namespace mlir::transforms

//===- CIRConvertConstants.cpp - ClangIR constant patterns ------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../ConversionSupport/ConversionUtils.h"
#include "../Diagnostics.h"
#include "../GlobalInitializer.h"
#include "CIRConversionPatterns.h"
#include "WAMI/WAMIOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/UB/IR/UBOps.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

namespace mlir::cirtocore {

static FailureOr<Value> createSymbolAddress(FailureOr<SymbolAddress> address,
                                            cir::ConstantOp op,
                                            OpBuilder &builder) {
  if (failed(address))
    return failure();
  Location loc = op.getLoc();
  Value value;
  if (address->isFunction) {
    value = wami::FuncAddressOp::create(builder, loc, address->symbol);
  } else {
    Value base = wami::SymbolAddressOp::create(builder, loc, address->symbol);
    value = offsetAddress(builder, loc, base, address->offset);
  }
  if (auto integer = dyn_cast<cir::IntType>(op.getType()))
    return resizeInteger(builder, loc, value, integer.getWidth(),
                         /*signExtend=*/false);
  return value;
}

namespace {

struct ConstantOpLowering : CIRToCorePattern<cir::ConstantOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::ConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    FailureOr<Value> value = isAggregateType(op.getType())
                                 ? createConstantObject(op, rewriter)
                                 : createScalar(op, rewriter);
    if (failed(value))
      return failure();
    rewriter.replaceOp(op, *value);
    return success();
  }

private:
  FailureOr<Value> createConstantObject(cir::ConstantOp op,
                                        OpBuilder &builder) const;
  FailureOr<Value> createScalar(cir::ConstantOp op, OpBuilder &builder) const;
};

/// Nothing writes through the address of an aggregate value, so every use of
/// the constant can share one read-only object.
FailureOr<Value>
ConstantOpLowering::createConstantObject(cir::ConstantOp op,
                                         OpBuilder &builder) const {
  Location loc = op.getLoc();
  FailureOr<SerializedInitializer> initializer =
      serializeInitializer(context, op.getValue(), op.getType(), loc);
  if (failed(initializer))
    return failure();
  GlobalProperties properties;
  properties.name = context.createConstantName();
  properties.alignment = context.getLayout().alignOf(op.getType());
  properties.isPrivate = true;
  properties.isConstant = true;
  {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(context.getModule().getBody());
    createGlobalDefinition(builder, loc, properties, *initializer);
  }
  return Value(wami::SymbolAddressOp::create(builder, loc, properties.name));
}

FailureOr<Value> ConstantOpLowering::createScalar(cir::ConstantOp op,
                                                  OpBuilder &builder) const {
  Location loc = op.getLoc();
  Attribute value = op.getValue();
  if (auto view = dyn_cast<cir::GlobalViewAttr>(value))
    return createSymbolAddress(resolveGlobalView(context, view, loc), op,
                               builder);
  if (auto globalOffset = dyn_cast<cir::GlobalOffsetAttr>(value))
    return createSymbolAddress(resolveGlobalOffset(context, globalOffset, loc),
                               op, builder);

  FailureOr<Type> type = context.convertType(op.getType(), loc);
  if (failed(type))
    return failure();
  if (auto integer = dyn_cast<cir::IntAttr>(value))
    return Value(arith::ConstantOp::create(
        builder, loc, *type,
        builder.getIntegerAttr(*type, integer.getValue())));
  if (auto boolean = dyn_cast<cir::BoolAttr>(value))
    return createIntegerConstant(builder, loc, *type, boolean.getValue());
  if (auto floating = dyn_cast<cir::FPAttr>(value))
    return Value(arith::ConstantOp::create(
        builder, loc, *type, builder.getFloatAttr(*type, floating.getValue())));
  if (auto pointer = dyn_cast<cir::ConstPtrAttr>(value))
    return createAddressConstant(builder, loc,
                                 pointer.getValue().getValue().getZExtValue());
  if (isa<cir::UndefAttr, cir::PoisonAttr>(value))
    return Value(ub::PoisonOp::create(builder, loc, *type));
  return unsupported(loc, "constant " + describe(value));
}

} // namespace

void populateCIRConvertConstantsPatterns(ConversionContext &context,
                                         RewritePatternSet &patterns) {
  patterns.add<ConstantOpLowering>(context, patterns.getContext());
}

} // namespace mlir::cirtocore

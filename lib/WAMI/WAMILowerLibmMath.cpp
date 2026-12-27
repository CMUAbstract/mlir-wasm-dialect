//===- WAMILowerLibmMath.cpp - Math as C library calls ----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ConversionPatterns/WAMIConversionUtils.h"
#include "WAMI/WAMIPasses.h"
#include "WasmNumericTypes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::wami {

#define GEN_PASS_DEF_WAMILOWERLIBMMATH
#include "WAMI/WAMIPasses.h.inc"

namespace {

/// Lowers a math op to a call of the C library function `doubleName` (for
/// f64) or `doubleName` followed by `f` (for f32).
template <typename MathOp>
struct LibmCallLowering final : OpConversionPattern<MathOp> {
  using OpAdaptor = typename OpConversionPattern<MathOp>::OpAdaptor;

  LibmCallLowering(MLIRContext *context, StringRef doubleName)
      : OpConversionPattern<MathOp>(context), doubleName(doubleName) {}

  LogicalResult
  matchAndRewrite(MathOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type type = op.getType();
    SmallVector<Type> operandTypes(op->getNumOperands(), type);
    FunctionType signature = rewriter.getFunctionType(operandTypes, {type});
    std::string name = type.isF32() ? doubleName + "f" : doubleName;
    FailureOr<SmallVector<Value>> results =
        createRuntimeCall(rewriter, op, name, signature, adaptor.getOperands());
    if (failed(results))
      return failure();
    rewriter.replaceOp(op, *results);
    return success();
  }

private:
  std::string doubleName;
};

} // namespace

template <typename MathOp>
static void addLibmCall(ConversionTarget &target, RewritePatternSet &patterns,
                        StringRef doubleName) {
  target.addDynamicallyLegalOp<MathOp>(
      [](MathOp op) { return !isWasmFloat(op.getType()); });
  patterns.add<LibmCallLowering<MathOp>>(patterns.getContext(), doubleName);
}

static void addLibmCalls(ConversionTarget &target,
                         RewritePatternSet &patterns) {
  addLibmCall<math::FmaOp>(target, patterns, "fma");
  addLibmCall<math::RoundOp>(target, patterns, "round");
  addLibmCall<math::PowFOp>(target, patterns, "pow");
  addLibmCall<math::Atan2Op>(target, patterns, "atan2");
  addLibmCall<math::ExpOp>(target, patterns, "exp");
  addLibmCall<math::Exp2Op>(target, patterns, "exp2");
  addLibmCall<math::ExpM1Op>(target, patterns, "expm1");
  addLibmCall<math::LogOp>(target, patterns, "log");
  addLibmCall<math::Log2Op>(target, patterns, "log2");
  addLibmCall<math::Log10Op>(target, patterns, "log10");
  addLibmCall<math::Log1pOp>(target, patterns, "log1p");
  addLibmCall<math::SinOp>(target, patterns, "sin");
  addLibmCall<math::CosOp>(target, patterns, "cos");
  addLibmCall<math::TanOp>(target, patterns, "tan");
  addLibmCall<math::AsinOp>(target, patterns, "asin");
  addLibmCall<math::AcosOp>(target, patterns, "acos");
  addLibmCall<math::AtanOp>(target, patterns, "atan");
  addLibmCall<math::SinhOp>(target, patterns, "sinh");
  addLibmCall<math::CoshOp>(target, patterns, "cosh");
  addLibmCall<math::TanhOp>(target, patterns, "tanh");
  addLibmCall<math::AsinhOp>(target, patterns, "asinh");
  addLibmCall<math::AcoshOp>(target, patterns, "acosh");
  addLibmCall<math::AtanhOp>(target, patterns, "atanh");
  addLibmCall<math::CbrtOp>(target, patterns, "cbrt");
  addLibmCall<math::ErfOp>(target, patterns, "erf");
  addLibmCall<math::ErfcOp>(target, patterns, "erfc");
}

namespace {

struct WAMILowerLibmMath final
    : impl::WAMILowerLibmMathBase<WAMILowerLibmMath> {
  using WAMILowerLibmMathBase::WAMILowerLibmMathBase;

  void runOnOperation() override {
    ConversionTarget target(getContext());
    target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });
    RewritePatternSet patterns(&getContext());
    addLibmCalls(target, patterns);
    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

} // namespace mlir::wami

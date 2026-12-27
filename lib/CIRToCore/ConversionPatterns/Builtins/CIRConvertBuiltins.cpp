//===- CIRConvertBuiltins.cpp - Hint and query builtins ---------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../../ConversionSupport/ConversionUtils.h"
#include "../../ConversionSupport/LibraryCalls.h"
#include "../../Diagnostics.h"
#include "../CIRConversionPatterns.h"
#include "WAMI/WAMIOps.h"

#include "mlir/IR/Matchers.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

#include "llvm/ADT/TypeSwitch.h"

namespace mlir::cirtocore {

namespace {

template <typename SourceOp>
struct EraseHintOpLowering : CIRToCorePattern<SourceOp> {
  using CIRToCorePattern<SourceOp>::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.eraseOp(op);
    return success();
  }
};

template <typename SourceOp>
struct ForwardOperandOpLowering : CIRToCorePattern<SourceOp> {
  using CIRToCorePattern<SourceOp>::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOp(op, adaptor.getOperands().front());
    return success();
  }
};

/// Whatever clang's frontend could not fold is not a constant.
struct IsConstantOpLowering : CIRToCorePattern<cir::IsConstantOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::IsConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOp(op, createIntegerConstant(rewriter, op.getLoc(),
                                                 rewriter.getI1Type(), 0));
    return success();
  }
};

/// Answers "unknown", which `__builtin_object_size` permits for every object:
/// the largest size, or zero when a lower bound is asked for.
struct ObjSizeOpLowering : CIRToCorePattern<cir::ObjSizeOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::ObjSizeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    FailureOr<Type> type = context.convertType(op.getType(), op.getLoc());
    if (failed(type))
      return failure();
    uint64_t unknownSize = op.getMin() ? 0 : ~uint64_t(0);
    rewriter.replaceOp(
        op, createIntegerConstant(rewriter, op.getLoc(), *type, unknownSize));
    return success();
  }
};

/// The frame address is the stack pointer. The frames of callers cannot be
/// found, for which the builtin returns null.
struct FrameAddrOpLowering : CIRToCorePattern<cir::FrameAddrOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::FrameAddrOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    APInt level;
    if (!matchPattern(adaptor.getLevel(), m_ConstantInt(&level)))
      return unsupported(op.getLoc(),
                         "frame address of a level that is not constant");
    if (level.isZero())
      rewriter.replaceOpWithNewOp<wami::StackSaveOp>(op);
    else
      rewriter.replaceOp(op, createAddressConstant(rewriter, op.getLoc(), 0));
    return success();
  }
};

struct ReturnAddrOpLowering : CIRToCorePattern<cir::ReturnAddrOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::ReturnAddrOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    return unsupported(op.getLoc(),
                       "return address, which wasm code cannot observe");
  }
};

struct MemChrOpLowering : CIRToCorePattern<cir::MemChrOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::MemChrOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    FailureOr<Value> found =
        callLibraryFunction(context, rewriter, op.getLoc(),
                            {"memchr", llvm::to_vector(op->getOperandTypes()),
                             op.getResult().getType()},
                            llvm::to_vector(adaptor.getOperands()));
    if (failed(found))
      return failure();
    rewriter.replaceOp(op, *found);
    return success();
  }
};

struct LLVMIntrinsicCallOpLowering
    : CIRToCorePattern<cir::LLVMIntrinsicCallOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::LLVMIntrinsicCallOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // The value `FLT_ROUNDS` has for the only rounding mode of wasm.
    constexpr uint64_t roundToNearest = 1;

    StringRef name = op.getIntrinsicName();
    if (name.starts_with("wasm."))
      return rewriter.notifyMatchFailure(op, "converted by another pattern");
    if (name == "powi")
      return callPower(op, adaptor, rewriter);
    if (name == "get.rounding")
      return replaceByConstant(op, roundToNearest, rewriter);
    // Zero stands for a counter that the target does not have.
    if (name == "readcyclecounter" || name == "readsteadycounter")
      return replaceByConstant(op, 0, rewriter);
    if (name == "debugtrap") {
      wami::TrapOp::create(rewriter, op.getLoc());
      rewriter.eraseOp(op);
      return success();
    }
    return unsupported(op.getLoc(), "LLVM intrinsic '" + name + "'");
  }

private:
  LogicalResult replaceByConstant(cir::LLVMIntrinsicCallOp op, uint64_t value,
                                  ConversionPatternRewriter &rewriter) const {
    Location loc = op.getLoc();
    FailureOr<Type> type = context.convertType(op.getResult().getType(), loc);
    if (failed(type))
      return failure();
    rewriter.replaceOp(op, createIntegerConstant(rewriter, loc, *type, value));
    return success();
  }

  /// The power functions of libm round differently from the repeated
  /// multiplication that defines this intrinsic.
  LogicalResult callPower(cir::LLVMIntrinsicCallOp op, OpAdaptor adaptor,
                          ConversionPatternRewriter &rewriter) const {
    Type type = op.getResult().getType();
    StringRef function = llvm::TypeSwitch<Type, StringRef>(type)
                             .Case([](cir::SingleType) { return "__powisf2"; })
                             .Case([](cir::DoubleType) { return "__powidf2"; })
                             .Case<cir::LongDoubleType, cir::FP128Type>(
                                 [](Type) { return "__powitf2"; })
                             .Default(StringRef());
    if (function.empty())
      return unsupported(op.getLoc(),
                         "LLVM intrinsic 'powi' on " + describe(type));
    FailureOr<Value> power = callLibraryFunction(
        context, rewriter, op.getLoc(),
        {function.str(), llvm::to_vector(op->getOperandTypes()), type},
        llvm::to_vector(adaptor.getOperands()));
    if (failed(power))
      return failure();
    rewriter.replaceOp(op, *power);
    return success();
  }
};

} // namespace

void populateCIRConvertBuiltinsPatterns(ConversionContext &context,
                                        RewritePatternSet &patterns) {
  MLIRContext *mlirContext = patterns.getContext();
  patterns.add<EraseHintOpLowering<cir::AssumeOp>,
               EraseHintOpLowering<cir::PrefetchOp>,
               EraseHintOpLowering<cir::ClearCacheOp>,
               EraseHintOpLowering<cir::LifetimeStartOp>,
               EraseHintOpLowering<cir::LifetimeEndOp>,
               EraseHintOpLowering<cir::VarAnnotationOp>,
               ForwardOperandOpLowering<cir::ExpectOp>,
               ForwardOperandOpLowering<cir::FreezeOp>,
               ForwardOperandOpLowering<cir::LaunderOp>,
               ForwardOperandOpLowering<cir::PtrAnnotationOp>,
               ForwardOperandOpLowering<cir::AnnotationOp>,
               IsConstantOpLowering, ObjSizeOpLowering>(context, mlirContext);
  patterns.add<FrameAddrOpLowering, ReturnAddrOpLowering, MemChrOpLowering,
               LLVMIntrinsicCallOpLowering>(context, mlirContext);
}

} // namespace mlir::cirtocore

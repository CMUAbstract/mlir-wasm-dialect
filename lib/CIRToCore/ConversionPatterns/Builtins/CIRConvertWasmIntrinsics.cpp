//===- CIRConvertWasmIntrinsics.cpp - WebAssembly builtins ------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../../ConversionSupport/ConversionUtils.h"
#include "../../Diagnostics.h"
#include "../CIRConversionPatterns.h"
#include "WAMI/WAMIOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"
#include "mlir/IR/Matchers.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

namespace mlir::cirtocore {

/// Makes the pattern run before the one that rejects unknown intrinsics.
static constexpr unsigned wasmIntrinsicBenefit = 2;

/// Every operand that chooses a memory comes before the other ones.
static LogicalResult requireFirstMemory(cir::LLVMIntrinsicCallOp op,
                                        ValueRange memories) {
  if (llvm::all_of(memories,
                   [](Value memory) { return matchPattern(memory, m_Zero()); }))
    return success();
  return unsupported(op.getLoc(), "LLVM intrinsic '" + op.getIntrinsicName() +
                                      "' on a memory other than memory 0");
}

namespace {

/// Lowers the intrinsics behind the `__builtin_wasm_*` functions. They take
/// scalars, since vector operations were split into lanes before.
struct WasmIntrinsicOpLowering : CIRToCorePattern<cir::LLVMIntrinsicCallOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::LLVMIntrinsicCallOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    StringRef name = op.getIntrinsicName();
    if (name.starts_with("wasm.memory.") &&
        !name.starts_with("wasm.memory.atomic."))
      return convertMemoryIntrinsic(op, adaptor, rewriter);
    if (name == "wasm.trunc.signed")
      return convertFloat<wasmssa::TruncSIOp>(op, adaptor, rewriter);
    if (name == "wasm.trunc.unsigned")
      return convertFloat<wasmssa::TruncUIOp>(op, adaptor, rewriter);
    if (name == "fptosi.sat")
      return convertFloat<wami::TruncSOp>(op, adaptor, rewriter);
    if (name == "fptoui.sat")
      return convertFloat<wami::TruncUOp>(op, adaptor, rewriter);
    if (name == "wasm.pmin")
      return selectOperand(op, adaptor, arith::CmpFPredicate::OLT, rewriter);
    if (name == "wasm.pmax")
      return selectOperand(op, adaptor, arith::CmpFPredicate::OGT, rewriter);
    if (name.starts_with("wasm."))
      return unsupported(op.getLoc(), "LLVM intrinsic '" + name + "'");
    return rewriter.notifyMatchFailure(op, "not a WebAssembly intrinsic");
  }

private:
  LogicalResult
  convertMemoryIntrinsic(cir::LLVMIntrinsicCallOp op, OpAdaptor adaptor,
                         ConversionPatternRewriter &rewriter) const;

  template <typename TargetOp>
  LogicalResult convertFloat(cir::LLVMIntrinsicCallOp op, OpAdaptor adaptor,
                             ConversionPatternRewriter &rewriter) const {
    FailureOr<Type> type =
        context.convertType(op.getResult().getType(), op.getLoc());
    if (failed(type))
      return failure();
    rewriter.replaceOpWithNewOp<TargetOp>(op, *type, adaptor.getArgOps()[0]);
    return success();
  }

  /// Yields the second operand if it compares as `better` than the first one,
  /// so NaN and zeros of either sign select the first one.
  LogicalResult selectOperand(cir::LLVMIntrinsicCallOp op, OpAdaptor adaptor,
                              arith::CmpFPredicate better,
                              ConversionPatternRewriter &rewriter) const {
    Value first = adaptor.getArgOps()[0];
    Value second = adaptor.getArgOps()[1];
    Value isBetter =
        arith::CmpFOp::create(rewriter, op.getLoc(), better, second, first);
    rewriter.replaceOpWithNewOp<arith::SelectOp>(op, isBetter, second, first);
    return success();
  }
};

LogicalResult WasmIntrinsicOpLowering::convertMemoryIntrinsic(
    cir::LLVMIntrinsicCallOp op, OpAdaptor adaptor,
    ConversionPatternRewriter &rewriter) const {
  StringRef name = op.getIntrinsicName();
  ValueRange operands = adaptor.getArgOps();
  unsigned memoryCount = name == "wasm.memory.copy" ? 2 : 1;
  if (failed(requireFirstMemory(op, operands.take_front(memoryCount))))
    return failure();
  operands = operands.drop_front(memoryCount);

  if (name == "wasm.memory.size") {
    rewriter.replaceOpWithNewOp<wami::MemorySizeOp>(op);
    return success();
  }
  if (name == "wasm.memory.grow") {
    rewriter.replaceOpWithNewOp<wami::MemoryGrowOp>(op, operands[0]);
    return success();
  }
  if (name == "wasm.memory.copy")
    wami::MemoryCopyOp::create(rewriter, op.getLoc(), operands[0], operands[1],
                               operands[2]);
  else if (name == "wasm.memory.fill")
    wami::MemoryFillOp::create(rewriter, op.getLoc(), operands[0], operands[1],
                               operands[2]);
  else
    return unsupported(op.getLoc(), "LLVM intrinsic '" + name + "'");
  rewriter.eraseOp(op);
  return success();
}

} // namespace

void populateCIRConvertWasmIntrinsicsPatterns(ConversionContext &context,
                                              RewritePatternSet &patterns) {
  patterns.add<WasmIntrinsicOpLowering>(context, patterns.getContext(),
                                        wasmIntrinsicBenefit);
}

} // namespace mlir::cirtocore

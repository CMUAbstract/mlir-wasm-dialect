//===- CIRConvertMemory.cpp - ClangIR memory patterns -----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../ConversionSupport/ConversionUtils.h"
#include "../ConversionSupport/MemoryAccess.h"
#include "../Diagnostics.h"
#include "CIRConversionPatterns.h"
#include "WAMI/WAMIOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

namespace mlir::cirtocore {

static Value resizeToAddressWidth(OpBuilder &builder, Location loc,
                                  Value integer, Type sourceType) {
  return resizeInteger(builder, loc, integer, addressWidth,
                       isSignedInteger(sourceType));
}

static Value zextOrTruncToAddressWidth(OpBuilder &builder, Location loc,
                                       Value integer) {
  return resizeInteger(builder, loc, integer, addressWidth,
                       /*signExtend=*/false);
}

static Value multiplyByElementSize(OpBuilder &builder, Location loc,
                                   Value count, uint64_t elementSize) {
  if (elementSize == 1)
    return count;
  Value factor = createAddressConstant(builder, loc, elementSize);
  return arith::MulIOp::create(builder, loc, count, factor);
}

/// Computes `base + index * elementSize`; `index` is extended according to
/// the signedness of its ClangIR type `indexType`.
static Value createElementAddress(OpBuilder &builder, Location loc, Value base,
                                  Value index, Type indexType,
                                  uint64_t elementSize) {
  Value addressIndex = resizeToAddressWidth(builder, loc, index, indexType);
  Value offset = multiplyByElementSize(builder, loc, addressIndex, elementSize);
  return arith::AddIOp::create(builder, loc, base, offset);
}

namespace {

struct AllocaOpLowering : CIRToCorePattern<cir::AllocaOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::AllocaOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    uint64_t elementSize = context.getLayout().sizeOf(op.getAllocaType());
    if (!op.isDynamic()) {
      rewriter.replaceOpWithNewOp<wami::AllocaOp>(op, elementSize,
                                                  op.getAlignment());
      return success();
    }
    Value count = resizeToAddressWidth(rewriter, loc, adaptor.getDynAllocSize(),
                                       op.getDynAllocSize().getType());
    Value byteCount = multiplyByElementSize(rewriter, loc, count, elementSize);
    rewriter.replaceOpWithNewOp<wami::DynamicAllocaOp>(op, byteCount,
                                                       op.getAlignment());
    return success();
  }
};

struct StackSaveOpLowering : CIRToCorePattern<cir::StackSaveOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::StackSaveOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<wami::StackSaveOp>(op);
    return success();
  }
};

struct StackRestoreOpLowering : CIRToCorePattern<cir::StackRestoreOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::StackRestoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<wami::StackRestoreOp>(op, adaptor.getPtr());
    return success();
  }
};

struct LoadOpLowering : CIRToCorePattern<cir::LoadOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    FailureOr<Value> value =
        loadValue(context, rewriter, op.getLoc(), op.getResult().getType(),
                  adaptor.getAddr(), {op.getAlignment(), op.getIsVolatile()});
    if (failed(value))
      return failure();
    rewriter.replaceOp(op, *value);
    return success();
  }
};

struct StoreOpLowering : CIRToCorePattern<cir::StoreOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (failed(storeValue(context, rewriter, op.getLoc(),
                          op.getValue().getType(), adaptor.getValue(),
                          adaptor.getAddr(),
                          {op.getAlignment(), op.getIsVolatile()})))
      return failure();
    rewriter.eraseOp(op);
    return success();
  }
};

struct GetGlobalOpLowering : CIRToCorePattern<cir::GetGlobalOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::GetGlobalOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    StringRef name = op.getName();
    if (const FunctionSymbol *function = context.lookupFunction(name)) {
      rewriter.replaceOpWithNewOp<wami::FuncAddressOp>(op, function->coreName);
      return success();
    }
    if (!context.lookupGlobalType(name))
      return unsupported(op.getLoc(),
                         "reference to undeclared symbol @" + name);
    rewriter.replaceOpWithNewOp<wami::SymbolAddressOp>(op, name);
    return success();
  }
};

struct GetMemberOpLowering : CIRToCorePattern<cir::GetMemberOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::GetMemberOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto record = cast<cir::RecordType>(op.getAddrTy().getPointee());
    uint64_t offset =
        record.isUnion()
            ? 0
            : context.getLayout().memberOffset(record, op.getIndex());
    rewriter.replaceOp(
        op, offsetAddress(rewriter, op.getLoc(), adaptor.getAddr(), offset));
    return success();
  }
};

struct GetElementOpLowering : CIRToCorePattern<cir::GetElementOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::GetElementOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOp(
        op,
        createElementAddress(rewriter, op.getLoc(), adaptor.getBase(),
                             adaptor.getIndex(), op.getIndex().getType(),
                             context.getLayout().sizeOf(op.getElementType())));
    return success();
  }
};

struct PtrStrideOpLowering : CIRToCorePattern<cir::PtrStrideOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::PtrStrideOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOp(
        op,
        createElementAddress(rewriter, op.getLoc(), adaptor.getBase(),
                             adaptor.getStride(), op.getStride().getType(),
                             context.getLayout().sizeOf(op.getElementType())));
    return success();
  }
};

/// The distance in elements; ClangIR guarantees it is exact.
struct PtrDiffOpLowering : CIRToCorePattern<cir::PtrDiffOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::PtrDiffOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    cir::IntType resultType = op.getResult().getType();
    uint64_t elementSize =
        context.getLayout().sizeOf(op.getLhs().getType().getPointee());
    Value distance = arith::SubIOp::create(rewriter, loc, adaptor.getLhs(),
                                           adaptor.getRhs());
    if (elementSize != 1) {
      Value divisor = createAddressConstant(rewriter, loc, elementSize);
      if (resultType.isSigned())
        distance = arith::DivSIOp::create(rewriter, loc, distance, divisor);
      else
        distance = arith::DivUIOp::create(rewriter, loc, distance, divisor);
    }
    rewriter.replaceOp(op, resizeInteger(rewriter, loc, distance,
                                         resultType.getWidth(),
                                         resultType.isSigned()));
    return success();
  }
};

struct PtrMaskOpLowering : CIRToCorePattern<cir::PtrMaskOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::PtrMaskOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value mask =
        zextOrTruncToAddressWidth(rewriter, op.getLoc(), adaptor.getMask());
    rewriter.replaceOpWithNewOp<arith::AndIOp>(op, adaptor.getPtr(), mask);
    return success();
  }
};

struct CopyOpLowering : CIRToCorePattern<cir::CopyOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::CopyOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op.getSkipTailPadding())
      return unsupported(op.getLoc(), "cir.copy with skip_tail_padding");
    copyObject(context, rewriter, op.getLoc(), op.getType().getPointee(),
               adaptor.getDst(), adaptor.getSrc());
    rewriter.eraseOp(op);
    return success();
  }
};

/// The length of a copy or fill: a value, or an attribute if it is constant.
Value getByteCount(OpBuilder &builder, Location loc, Value length) {
  return zextOrTruncToAddressWidth(builder, loc, length);
}
Value getByteCount(OpBuilder &builder, Location loc, uint64_t length) {
  return createAddressConstant(builder, loc, length);
}

/// wasm's memory.copy has memmove semantics, so it serves every kind of copy.
/// The libc functions themselves are never called: programs may redefine them,
/// and the inline builtins promise not to call anything.
template <typename SourceOp>
struct MemoryCopyOpLowering : CIRToCorePattern<SourceOp> {
  using CIRToCorePattern<SourceOp>::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value length = getByteCount(rewriter, op.getLoc(), adaptor.getLen());
    rewriter.replaceOpWithNewOp<wami::MemoryCopyOp>(op, adaptor.getDst(),
                                                    adaptor.getSrc(), length);
    return success();
  }
};

template <typename SourceOp>
struct MemoryFillOpLowering : CIRToCorePattern<SourceOp> {
  using CIRToCorePattern<SourceOp>::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value byte = zextOrTruncToAddressWidth(rewriter, loc, adaptor.getVal());
    Value length = getByteCount(rewriter, loc, adaptor.getLen());
    rewriter.replaceOpWithNewOp<wami::MemoryFillOp>(op, adaptor.getDst(), byte,
                                                    length);
    return success();
  }
};

} // namespace

void populateCIRConvertMemoryPatterns(ConversionContext &context,
                                      RewritePatternSet &patterns) {
  MLIRContext *mlirContext = patterns.getContext();
  patterns.add<AllocaOpLowering, StackSaveOpLowering, StackRestoreOpLowering,
               LoadOpLowering, StoreOpLowering>(context, mlirContext);
  patterns.add<GetGlobalOpLowering, GetMemberOpLowering, GetElementOpLowering,
               PtrStrideOpLowering, PtrDiffOpLowering, PtrMaskOpLowering>(
      context, mlirContext);
  patterns.add<CopyOpLowering, MemoryCopyOpLowering<cir::MemCpyOp>,
               MemoryCopyOpLowering<cir::MemCpyInlineOp>,
               MemoryCopyOpLowering<cir::MemMoveOp>,
               MemoryFillOpLowering<cir::MemSetOp>,
               MemoryFillOpLowering<cir::MemSetInlineOp>>(context, mlirContext);
}

} // namespace mlir::cirtocore

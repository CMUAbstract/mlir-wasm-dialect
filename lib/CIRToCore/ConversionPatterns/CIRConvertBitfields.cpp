//===- CIRConvertBitfields.cpp - Bit-field patterns -------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../ConversionSupport/ConversionUtils.h"
#include "../ConversionSupport/ScalarBuilder.h"
#include "../Diagnostics.h"
#include "CIRConversionPatterns.h"
#include "WAMI/WAMIOps.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

#include "llvm/Support/MathExtras.h"

namespace mlir::cirtocore {

static constexpr uint64_t bitsPerByte = 8;
static constexpr uint64_t widestSplitAccessBytes = 8;

namespace {

/// Part of a bit range that one memory access covers.
struct BitRangePiece {
  uint64_t byteOffset;
  /// Bits the access transfers.
  unsigned accessWidth;
  /// Position of the piece inside the accessed bits.
  unsigned positionInAccess;
  /// Position of the piece inside the bit range.
  uint64_t positionInRange;
  unsigned width;

  bool coversAccess() const { return width == accessWidth; }
  APInt accessMask() const {
    return APInt::getBitsSet(accessWidth, positionInAccess,
                             positionInAccess + width);
  }
};

struct BitRange {
  uint64_t begin;
  uint64_t end;

  BitRangePiece pieceIn(uint64_t byteOffset, unsigned accessWidth) const {
    uint64_t accessBegin = byteOffset * bitsPerByte;
    uint64_t pieceBegin = std::max(begin, accessBegin);
    uint64_t pieceEnd = std::min(end, accessBegin + accessWidth);
    return {byteOffset, accessWidth,
            static_cast<unsigned>(pieceBegin - accessBegin), pieceBegin - begin,
            static_cast<unsigned>(pieceEnd - pieceBegin)};
  }
};

} // namespace

/// Splits `range` into accesses of 1, 2, 4 or 8 bytes that touch only the
/// bytes the range has bits in.
static SmallVector<BitRangePiece> splitByteExactly(BitRange range) {
  SmallVector<BitRangePiece> pieces;
  uint64_t offset = range.begin / bitsPerByte;
  uint64_t endOffset = llvm::divideCeil(range.end, bitsPerByte);
  while (offset < endOffset) {
    uint64_t bytes =
        std::min(llvm::bit_floor(endOffset - offset), widestSplitAccessBytes);
    pieces.push_back(range.pieceIn(offset, bytes * bitsPerByte));
    offset += bytes;
  }
  return pieces;
}

/// A storage unit wasm can access is accessed as a whole, as clang does; any
/// other unit would need an access that reaches into neighbouring members.
static SmallVector<BitRangePiece> splitField(cir::BitfieldInfoAttr info) {
  BitRange field{info.getOffset(), info.getOffset() + info.getSize()};
  auto storage = dyn_cast<cir::IntType>(info.getStorageType());
  if (storage && storage.getWidth() >= bitsPerByte &&
      storage.getWidth() <= maxIntegerWidth &&
      llvm::isPowerOf2_32(storage.getWidth()))
    return {field.pieceIn(0, storage.getWidth())};
  return splitByteExactly(field);
}

static Value extendLowBits(ScalarBuilder scalars, Value value, unsigned size,
                           bool isSigned) {
  unsigned width = ScalarBuilder::widthOf(value);
  if (!isSigned)
    return scalars.mask(value, APInt::getLowBitsSet(width, size));
  unsigned highBits = width - size;
  return scalars.shiftRight(scalars.shiftLeft(value, highBits), highBits,
                            /*isSigned=*/true);
}

static LogicalResult
requireFieldFitsType(Operation *op, cir::BitfieldInfoAttr info, Type coreType) {
  if (info.getSize() <= cast<IntegerType>(coreType).getWidth())
    return success();
  return unsupported(op->getLoc(),
                     "bit-field wider than its type " + describe(info));
}

namespace {

class BitRangeAccess {
public:
  BitRangeAccess(OpBuilder &builder, Location loc, Value address,
                 uint64_t alignment, bool isVolatile)
      : builder(builder), loc(loc), scalars(builder, loc), address(address),
        alignment(alignment), isVolatile(isVolatile) {}

  /// Returns the pieces assembled into the low bits of a zero-extended
  /// integer of `width` bits.
  Value read(ArrayRef<BitRangePiece> pieces, unsigned width) {
    Value assembled;
    for (const BitRangePiece &piece : pieces) {
      Value bits = scalars.mask(loadAccess(piece), piece.accessMask());
      bits = scalars.shiftRight(bits, piece.positionInAccess,
                                /*isSigned=*/false);
      bits = resizeInteger(builder, loc, bits, width, /*signExtend=*/false);
      bits = scalars.shiftLeft(bits, piece.positionInRange);
      assembled = assembled ? scalars.bitOr(assembled, bits) : bits;
    }
    return assembled;
  }

  /// Writes the low bits of `value` to the pieces and preserves the other
  /// bits of the bytes they share.
  void write(ArrayRef<BitRangePiece> pieces, Value value) {
    for (const BitRangePiece &piece : pieces) {
      Value bits = scalars.shiftRight(value, piece.positionInRange,
                                      /*isSigned=*/false);
      bits = resizeInteger(builder, loc, bits, piece.accessWidth,
                           /*signExtend=*/false);
      bits = scalars.shiftLeft(bits, piece.positionInAccess);
      replacePiece(piece, scalars.mask(bits, piece.accessMask()));
    }
  }

  void clear(ArrayRef<BitRangePiece> pieces) {
    for (const BitRangePiece &piece : pieces)
      replacePiece(piece, scalars.constant(APInt::getZero(piece.accessWidth)));
  }

private:
  Value pieceAddress(const BitRangePiece &piece) {
    return offsetAddress(builder, loc, address, piece.byteOffset);
  }
  uint64_t pieceAlignment(const BitRangePiece &piece) const {
    return llvm::MinAlign(alignment, piece.byteOffset);
  }

  Value loadAccess(const BitRangePiece &piece) {
    return wami::createLoad(
        builder, loc, builder.getIntegerType(piece.accessWidth),
        pieceAddress(piece), pieceAlignment(piece), isVolatile);
  }

  void replacePiece(const BitRangePiece &piece, Value bits) {
    if (!piece.coversAccess())
      bits = scalars.bitOr(scalars.mask(loadAccess(piece), ~piece.accessMask()),
                           bits);
    wami::createStore(builder, loc, pieceAddress(piece), bits,
                      pieceAlignment(piece), isVolatile);
  }

  OpBuilder &builder;
  Location loc;
  ScalarBuilder scalars;
  Value address;
  uint64_t alignment;
  bool isVolatile;
};

struct GetBitfieldOpLowering : CIRToCorePattern<cir::GetBitfieldOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::GetBitfieldOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    cir::BitfieldInfoAttr info = op.getBitfieldInfo();
    FailureOr<Type> type = context.convertType(op.getType(), loc);
    if (failed(type) || failed(requireFieldFitsType(op, info, *type)))
      return failure();
    BitRangeAccess access(rewriter, loc, adaptor.getAddr(),
                          op.getAlignment().value_or(1), op.getIsVolatile());
    Value field =
        access.read(splitField(info), cast<IntegerType>(*type).getWidth());
    if (info.getIsSigned())
      field = extendLowBits(ScalarBuilder(rewriter, loc), field, info.getSize(),
                            /*isSigned=*/true);
    rewriter.replaceOp(op, field);
    return success();
  }
};

/// The result is the value the field holds after the assignment.
struct SetBitfieldOpLowering : CIRToCorePattern<cir::SetBitfieldOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::SetBitfieldOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    cir::BitfieldInfoAttr info = op.getBitfieldInfo();
    Value source = adaptor.getSrc();
    FailureOr<Type> type = context.convertType(op.getType(), loc);
    if (failed(type) ||
        failed(requireFieldFitsType(op, info, source.getType())) ||
        failed(requireFieldFitsType(op, info, *type)))
      return failure();
    BitRangeAccess access(rewriter, loc, adaptor.getAddr(),
                          op.getAlignment().value_or(1), op.getIsVolatile());
    access.write(splitField(info), source);
    Value stored = resizeInteger(rewriter, loc, source,
                                 cast<IntegerType>(*type).getWidth(),
                                 /*signExtend=*/false);
    rewriter.replaceOp(op, extendLowBits(ScalarBuilder(rewriter, loc), stored,
                                         info.getSize(), info.getIsSigned()));
    return success();
  }
};

struct ClearPaddingOpLowering : CIRToCorePattern<cir::ClearPaddingOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::ClearPaddingOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    BitRangeAccess access(rewriter, op.getLoc(), adaptor.getArg(),
                          op.getAlignment(), /*isVolatile=*/false);
    for (auto padding : op.getPadding().getAsRange<cir::OffsetPairAttr>())
      access.clear(splitByteExactly({padding.getStart(), padding.getEnd()}));
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

void populateCIRConvertBitfieldsPatterns(ConversionContext &context,
                                         RewritePatternSet &patterns) {
  patterns.add<GetBitfieldOpLowering, SetBitfieldOpLowering,
               ClearPaddingOpLowering>(context, patterns.getContext());
}

} // namespace mlir::cirtocore

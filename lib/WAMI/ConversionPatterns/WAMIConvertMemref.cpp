//===- WAMIConvertMemref.cpp - MemRef to WasmSSA/WAMI conversion ----------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements conversion patterns from MemRef dialect to the upstream
// WasmSSA dialect and WAMI dialect for memory operations.
//
//===----------------------------------------------------------------------===//

#include "WAMIConvertMemref.h"
#include "WAMIConversionUtils.h"

#include "WAMI/WAMIOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::wami {

/// WebAssembly toolchains conventionally leave the first 1KB of linear memory
/// unused.
static constexpr uint32_t kFirstDataAddress = 1024;

static int64_t elementSizeInBytes(Type elementType) {
  return elementType.getIntOrFloatBitWidth() / 8;
}

/// Returns the size of \p memRefType rounded up to \p alignment, or nullopt
/// if it has a dynamic shape or its elements are neither integers nor floats.
static std::optional<int64_t> staticSizeInBytes(MemRefType memRefType,
                                                int64_t alignment) {
  Type elementType = memRefType.getElementType();
  if (!memRefType.hasStaticShape() || !elementType.isIntOrFloat())
    return std::nullopt;
  return llvm::alignTo(
      memRefType.getNumElements() * elementSizeInBytes(elementType), alignment);
}

/// Name of the wasmssa.global holding the address of a memref.global.
static std::string baseAddressGlobalName(StringRef memrefGlobalName) {
  return (memrefGlobalName + "_base").str();
}

/// Declares the runtime function \p symName as a wasmssa.import_func at the
/// top of the module unless a symbol with that name already exists.
static void ensureRuntimeImport(Operation *anchor,
                                ConversionPatternRewriter &rewriter,
                                StringRef symName, FunctionType type) {
  auto module = anchor->getParentOfType<ModuleOp>();
  assert(module && "conversion runs on a ModuleOp");
  if (SymbolTable::lookupSymbolIn(module, symName))
    return;

  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPointToStart(module.getBody());
  wasmssa::FuncImportOp::create(rewriter, anchor->getLoc(), symName,
                                kDefaultImportModule, symName, type);
}

WAMIBaseAddressAnalysis::WAMIBaseAddressAnalysis(ModuleOp moduleOp) {
  uint32_t baseAddress = kFirstDataAddress;
  moduleOp.walk([&](memref::GlobalOp op) {
    int64_t alignment = op.getAlignment().value_or(1);
    if (alignment > 1)
      baseAddress = llvm::alignTo(baseAddress, alignment);
    baseAddresses.try_emplace(op.getSymName(), baseAddress);

    std::optional<int64_t> size = staticSizeInBytes(op.getType(), alignment);
    if (size && *size > 0)
      baseAddress += *size;
  });
}

/// Returns the value of \p index if it is an integer arith.constant, possibly
/// behind an unrealized_conversion_cast: applyPartialConversion does not
/// materialize converted constants, so type-converted constant indices appear
/// as unrealized_conversion_cast(arith.constant).
static std::optional<int64_t> getConstantIndexValue(Value index) {
  if (auto castOp = index.getDefiningOp<UnrealizedConversionCastOp>();
      castOp && castOp.getNumOperands() == 1)
    index = castOp.getOperand(0);
  auto constOp = index.getDefiningOp<arith::ConstantOp>();
  if (!constOp)
    return std::nullopt;
  auto intAttr = dyn_cast<IntegerAttr>(constOp.getValue());
  if (!intAttr)
    return std::nullopt;
  return intAttr.getValue().getSExtValue();
}

/// Computes the i32 linear-memory address of the element of \p memRefType at
/// \p indices:
///   base + offset * elementSize + sum(indices[i] * strides[i] * elementSize)
///
/// Address arithmetic uses arith ops (not wasmssa ops) so that MLIR's
/// standard CSE and LICM passes can optimize them before final lowering.
static FailureOr<Value>
computeElementAddress(Operation *op, Value base, MemRefType memRefType,
                      ValueRange indices, ConversionPatternRewriter &rewriter) {
  Location loc = op->getLoc();
  SmallVector<int64_t, 4> strides;
  int64_t offset;
  if (failed(memRefType.getStridesAndOffset(strides, offset)))
    return rewriter.notifyMatchFailure(
        op, "Cannot compute strides and offset for the given MemRefType.");
  if (ShapedType::isDynamic(offset))
    return rewriter.notifyMatchFailure(
        op, "Cannot handle dynamic offset in the MemRefType.");

  Type elementType = memRefType.getElementType();
  Value address = base;
  if (offset != 0) {
    Value byteOffset = arith::ConstantOp::create(
        rewriter, loc,
        rewriter.getI32IntegerAttr(offset * elementSizeInBytes(elementType)));
    address = arith::AddIOp::create(rewriter, loc, address, byteOffset);
  }

  for (auto [index, stride] : llvm::zip(indices, strides)) {
    if (ShapedType::isDynamic(stride))
      return rewriter.notifyMatchFailure(
          op, "Cannot handle dynamic strides in the MemRefType.");

    int64_t byteStride = stride * elementSizeInBytes(elementType);
    Value byteStrideConst = arith::ConstantOp::create(
        rewriter, loc, rewriter.getI32IntegerAttr(byteStride));

    Value indexOffset;
    if (std::optional<int64_t> constIndex = getConstantIndexValue(index)) {
      indexOffset = arith::ConstantOp::create(
          rewriter, loc, rewriter.getI32IntegerAttr(*constIndex * byteStride));
    } else {
      Value i32Index = index;
      if (!index.getType().isInteger(32))
        i32Index = arith::TruncIOp::create(rewriter, loc, rewriter.getI32Type(),
                                           index);
      indexOffset =
          arith::MulIOp::create(rewriter, loc, i32Index, byteStrideConst);
    }
    address = arith::AddIOp::create(rewriter, loc, address, indexOffset);
  }

  return address;
}

namespace {

/// Converts memref.global to wami.data + wasmssa.global
struct GlobalOpLowering : public OpConversionPattern<memref::GlobalOp> {
  GlobalOpLowering(TypeConverter &typeConverter, MLIRContext *context,
                   const WAMIBaseAddressAnalysis &baseAddressAnalysis)
      : OpConversionPattern<memref::GlobalOp>(typeConverter, context),
        baseAddressAnalysis(baseAddressAnalysis) {}

  LogicalResult
  matchAndRewrite(memref::GlobalOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    StringRef symName = op.getSymName();
    IntegerAttr baseAddress =
        rewriter.getI32IntegerAttr(baseAddressAnalysis.getBaseAddress(symName));

    if (std::optional<Attribute> initialValue = op.getInitialValue())
      DataOp::create(rewriter, loc, rewriter.getStringAttr(symName + "_data"),
                     cast<ElementsAttr>(*initialValue), baseAddress);

    auto globalOp = wasmssa::GlobalOp::create(
        rewriter, loc, rewriter.getStringAttr(baseAddressGlobalName(symName)),
        TypeAttr::get(rewriter.getI32Type()),
        /*isMutable=*/rewriter.getUnitAttr(),
        /*exported=*/nullptr);
    Block *initBlock = rewriter.createBlock(&globalOp.getInitializer());
    rewriter.setInsertionPointToStart(initBlock);
    Value baseAddressConst =
        wasmssa::ConstOp::create(rewriter, loc, baseAddress);
    wasmssa::ReturnOp::create(rewriter, loc, baseAddressConst);

    rewriter.eraseOp(op);
    return success();
  }

private:
  const WAMIBaseAddressAnalysis &baseAddressAnalysis;
};

/// Converts memref.get_global to wasmssa.global_get
struct GetGlobalOpLowering : public OpConversionPattern<memref::GetGlobalOp> {
  using OpConversionPattern<memref::GetGlobalOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(memref::GetGlobalOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<wasmssa::GlobalGetOp>(
        op, rewriter.getI32Type(),
        rewriter.getStringAttr(baseAddressGlobalName(op.getName())));
    return success();
  }
};

/// Converts memref.load to wami.load with address computation
struct LoadOpLowering : public OpConversionPattern<memref::LoadOp> {
  using OpConversionPattern<memref::LoadOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(memref::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    MemRefType memRefType = op.getMemRefType();
    FailureOr<Value> address = computeElementAddress(
        op, adaptor.getMemref(), memRefType, adaptor.getIndices(), rewriter);
    if (failed(address))
      return failure();

    rewriter.replaceOpWithNewOp<LoadOp>(
        op, getTypeConverter()->convertType(memRefType.getElementType()),
        *address);
    return success();
  }
};

/// Converts memref.store to wami.store with address computation
struct StoreOpLowering : public OpConversionPattern<memref::StoreOp> {
  using OpConversionPattern<memref::StoreOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(memref::StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    FailureOr<Value> address =
        computeElementAddress(op, adaptor.getMemref(), op.getMemRefType(),
                              adaptor.getIndices(), rewriter);
    if (failed(address))
      return failure();

    rewriter.replaceOpWithNewOp<StoreOp>(op, *address, adaptor.getValue());
    return success();
  }
};

/// Converts a static-size allocation to a malloc call.
template <typename AllocLikeOp>
struct AllocLikeOpLowering : public OpConversionPattern<AllocLikeOp> {
  using OpConversionPattern<AllocLikeOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(AllocLikeOp op, typename AllocLikeOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    std::optional<int64_t> size =
        staticSizeInBytes(op.getType(), adaptor.getAlignment().value_or(1));
    if (!size)
      return rewriter.notifyMatchFailure(op, "Cannot compute memref size");

    Value sizeConst = wasmssa::ConstOp::create(
        rewriter, op.getLoc(), rewriter.getI32IntegerAttr(*size));
    ensureRuntimeImport(
        op, rewriter, "malloc",
        rewriter.getFunctionType(rewriter.getI32Type(), rewriter.getI32Type()));
    rewriter.replaceOpWithNewOp<wasmssa::FuncCallOp>(
        op, rewriter.getI32Type(), "malloc", ValueRange{sizeConst});
    return success();
  }
};
using AllocOpLowering = AllocLikeOpLowering<memref::AllocOp>;
// TODO: Could optimize small fixed-size allocas to use locals
using AllocaOpLowering = AllocLikeOpLowering<memref::AllocaOp>;

/// Converts memref.dealloc to free call
struct DeallocOpLowering : public OpConversionPattern<memref::DeallocOp> {
  using OpConversionPattern<memref::DeallocOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(memref::DeallocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    ensureRuntimeImport(
        op, rewriter, "free",
        rewriter.getFunctionType(rewriter.getI32Type(), TypeRange{}));
    rewriter.replaceOpWithNewOp<wasmssa::FuncCallOp>(
        op, TypeRange{}, "free", ValueRange{adaptor.getMemref()});
    return success();
  }
};

} // namespace

void populateWAMIConvertMemrefPatterns(
    TypeConverter &typeConverter, RewritePatternSet &patterns,
    const WAMIBaseAddressAnalysis &baseAddressAnalysis) {
  MLIRContext *context = patterns.getContext();
  patterns.add<GlobalOpLowering>(typeConverter, context, baseAddressAnalysis);
  patterns.add<GetGlobalOpLowering, LoadOpLowering, StoreOpLowering,
               AllocOpLowering, DeallocOpLowering, AllocaOpLowering>(
      typeConverter, context);
}

} // namespace mlir::wami

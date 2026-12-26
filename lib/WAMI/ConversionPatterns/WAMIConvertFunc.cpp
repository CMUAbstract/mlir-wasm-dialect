//===- WAMIConvertFunc.cpp - Func to WasmSSA conversion ---------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements conversion patterns from Func dialect to the upstream
// WasmSSA dialect.
//
//===----------------------------------------------------------------------===//

#include "WAMIConversionPatterns.h"
#include "WAMIConversionUtils.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"

namespace mlir::wami {

static constexpr StringLiteral kImportModuleAttr = "wasm.import_module";
static constexpr StringLiteral kImportNameAttr = "wasm.import_name";

static void createFuncImport(func::FuncOp op, FunctionType type,
                             ConversionPatternRewriter &rewriter) {
  StringRef moduleName = kDefaultImportModule;
  StringRef importName = op.getName();
  if (auto moduleAttr = op->getAttrOfType<StringAttr>(kImportModuleAttr))
    moduleName = moduleAttr.getValue();
  if (auto importAttr = op->getAttrOfType<StringAttr>(kImportNameAttr))
    importName = importAttr.getValue();

  wasmssa::FuncImportOp::create(rewriter, op.getLoc(), op.getName(), moduleName,
                                importName, type);
}

namespace {

struct FuncOpLowering : public OpConversionPattern<func::FuncOp> {
  using OpConversionPattern<func::FuncOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(func::FuncOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // wasmssa.func stores plain types in the function signature, but the entry
    // block arguments are LocalRefType - this asymmetry is by design and
    // handled by the wasmssa.func verifier.
    FunctionType funcType = op.getFunctionType();
    SmallVector<Type> newInputTypes =
        convertEachType(*getTypeConverter(), funcType.getInputs());
    TypeConverter::SignatureConversion signatureConverter(newInputTypes.size());
    for (auto [idx, inputType] : llvm::enumerate(newInputTypes))
      signatureConverter.addInputs(idx, wasmssa::LocalRefType::get(inputType));
    auto newFuncType = rewriter.getFunctionType(
        newInputTypes,
        convertEachType(*getTypeConverter(), funcType.getResults()));

    if (op.isDeclaration()) {
      createFuncImport(op, newFuncType, rewriter);
      rewriter.eraseOp(op);
      return success();
    }

    auto newFuncOp = wasmssa::FuncOp::create(rewriter, op.getLoc(),
                                             op.getName(), newFuncType);
    if (failed(rewriter.convertRegionTypes(&op.getBody(), *getTypeConverter(),
                                           &signatureConverter)))
      return rewriter.notifyMatchFailure(op, "failed to convert region types");
    rewriter.inlineRegionBefore(op.getBody(), newFuncOp.getBody(),
                                newFuncOp.end());

    for (const NamedAttribute &namedAttr : op->getAttrs()) {
      if (namedAttr.getName() != op.getFunctionTypeAttrName() &&
          namedAttr.getName() != SymbolTable::getSymbolAttrName())
        newFuncOp->setAttr(namedAttr.getName(), namedAttr.getValue());
    }

    rewriter.eraseOp(op);
    return success();
  }
};

struct ReturnOpLowering : public OpConversionPattern<func::ReturnOp> {
  using OpConversionPattern<func::ReturnOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(func::ReturnOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<wasmssa::ReturnOp>(op, adaptor.getOperands());
    return success();
  }
};

struct CallOpLowering : public OpConversionPattern<func::CallOp> {
  using OpConversionPattern<func::CallOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(func::CallOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto callOp = wasmssa::FuncCallOp::create(
        rewriter, op.getLoc(),
        convertEachType(*getTypeConverter(), op.getResultTypes()),
        op.getCallee(), adaptor.getOperands());
    rewriter.replaceOp(op, callOp.getResults());
    return success();
  }
};

} // namespace

void populateWAMIConvertFuncPatterns(TypeConverter &typeConverter,
                                     RewritePatternSet &patterns) {
  patterns.add<FuncOpLowering, ReturnOpLowering, CallOpLowering>(
      typeConverter, patterns.getContext());
}

} // namespace mlir::wami

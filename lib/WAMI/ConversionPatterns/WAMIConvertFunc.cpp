//===- WAMIConvertFunc.cpp - Func to WasmSSA conversion ---------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../WasmNumericTypes.h"
#include "WAMIConversionPatterns.h"
#include "WAMIConversionUtils.h"

#include "WAMI/WAMIDialect.h"
#include "WAMI/WAMIOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"

namespace mlir::wami {

/// Copies the attributes that are not part of the identity of the function
/// (visibility, `exported`, `wasm.*` linkage hints).
static void copyLinkageAttributes(func::FuncOp source, Operation *target) {
  for (const NamedAttribute &namedAttr : source->getAttrs()) {
    StringRef name = namedAttr.getName();
    if (name != source.getFunctionTypeAttrName() &&
        name != SymbolTable::getSymbolAttrName() &&
        name != WAMIDialect::getImportModuleAttrName() &&
        name != WAMIDialect::getImportNameAttrName())
      target->setAttr(namedAttr.getName(), namedAttr.getValue());
  }
}

static LogicalResult replaceWithAlias(func::FuncOp op, Attribute aliasee,
                                      FunctionType type,
                                      ConversionPatternRewriter &rewriter) {
  auto target = dyn_cast<FlatSymbolRefAttr>(aliasee);
  if (!target)
    return op.emitError(WAMIDialect::getAliasAttrName())
           << " must be a flat symbol reference, but got " << aliasee;
  if (!op.isDeclaration())
    return op.emitError("a function with ")
           << WAMIDialect::getAliasAttrName() << " must not have a body";
  auto binding =
      op->getAttrOfType<StringAttr>(WAMIDialect::getBindingAttrName());
  StringRef bindingName = binding ? binding.getValue() : StringRef();
  FuncAliasOp::create(rewriter, op.getLoc(), op.getName(), target.getValue(),
                      type, /*local=*/bindingName == "local",
                      /*weak=*/bindingName == "weak");
  rewriter.eraseOp(op);
  return success();
}

static void createFuncImport(func::FuncOp op, FunctionType type,
                             ConversionPatternRewriter &rewriter) {
  StringRef moduleName = defaultImportModule;
  StringRef importName = op.getName();
  if (auto moduleAttr =
          op->getAttrOfType<StringAttr>(WAMIDialect::getImportModuleAttrName()))
    moduleName = moduleAttr.getValue();
  if (auto importAttr =
          op->getAttrOfType<StringAttr>(WAMIDialect::getImportNameAttrName()))
    importName = importAttr.getValue();

  auto importOp = wasmssa::FuncImportOp::create(
      rewriter, op.getLoc(), op.getName(), moduleName, importName, type);
  copyLinkageAttributes(op, importOp);
  importOp->removeAttr(op.getSymVisibilityAttrName());
  // The import name alone does not show that the declaration asked for it if it
  // is the name of the symbol, but the linker treats such an import
  // differently.
  if (Attribute name = op->getAttr(WAMIDialect::getImportNameAttrName()))
    importOp->setAttr(WAMIDialect::getImportNameAttrName(), name);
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
    SmallVector<Type> newInputTypes, newResultTypes;
    if (failed(getTypeConverter()->convertTypes(funcType.getInputs(),
                                                newInputTypes)) ||
        failed(getTypeConverter()->convertTypes(funcType.getResults(),
                                                newResultTypes)))
      return rewriter.notifyMatchFailure(op, "unsupported signature type");

    TypeConverter::SignatureConversion signatureConverter(newInputTypes.size());
    for (auto [idx, inputType] : llvm::enumerate(newInputTypes))
      signatureConverter.addInputs(idx, wasmssa::LocalRefType::get(inputType));
    auto newFuncType = rewriter.getFunctionType(newInputTypes, newResultTypes);

    if (Attribute aliasee = op->getAttr(WAMIDialect::getAliasAttrName()))
      return replaceWithAlias(op, aliasee, newFuncType, rewriter);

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

    copyLinkageAttributes(op, newFuncOp);
    // wasmssa.func prints no symbol visibility, so the binding is what keeps a
    // function private in a textual round trip. An export is visible outside of
    // the object whatever the symbol visibility says.
    bool isExported = newFuncOp.getExported() ||
                      newFuncOp->hasAttr(WAMIDialect::getExportNameAttrName());
    if (op.isPrivate() && !isExported &&
        !op->hasAttr(WAMIDialect::getBindingAttrName()))
      newFuncOp->setAttr(WAMIDialect::getBindingAttrName(),
                         rewriter.getStringAttr("local"));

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

struct EarlyReturnOpConversion : public OpConversionPattern<ReturnOp> {
  using OpConversionPattern<ReturnOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ReturnOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<ReturnOp>(op, adaptor.getResults());
    return success();
  }
};

struct CallOpLowering : public OpConversionPattern<func::CallOp> {
  using OpConversionPattern<func::CallOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(func::CallOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Type> resultTypes;
    if (failed(
            getTypeConverter()->convertTypes(op.getResultTypes(), resultTypes)))
      return rewriter.notifyMatchFailure(op, "unsupported result type");

    rewriter.replaceOpWithNewOp<wasmssa::FuncCallOp>(
        op, resultTypes, op.getCallee(), adaptor.getOperands());
    return success();
  }
};

/// ub.unreachable ends a function whose last operation never completes (a
/// noreturn call, an infinite loop, wami.trap). WebAssembly still requires the
/// function body to be well typed, so the terminator becomes a trap followed
/// by a return of placeholder values that is never executed.
struct UnreachableOpLowering : public OpConversionPattern<ub::UnreachableOp> {
  using OpConversionPattern<ub::UnreachableOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ub::UnreachableOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto function = dyn_cast<FunctionOpInterface>(op->getParentOp());
    if (!function)
      return rewriter.notifyMatchFailure(
          op, "ub.unreachable is supported as a function terminator only");
    SmallVector<Type> resultTypes;
    if (failed(getTypeConverter()->convertTypes(function.getResultTypes(),
                                                resultTypes)) ||
        !llvm::all_of(resultTypes, isWasmNumericType))
      return rewriter.notifyMatchFailure(op, "unsupported result type");

    Location loc = op.getLoc();
    if (!isa_and_present<TrapOp>(op->getPrevNode()))
      TrapOp::create(rewriter, loc);
    SmallVector<Value> neverReturned;
    for (Type resultType : resultTypes)
      neverReturned.push_back(createZeroConstant(resultType, loc, rewriter));
    rewriter.replaceOpWithNewOp<wasmssa::ReturnOp>(op, neverReturned);
    return success();
  }
};

} // namespace

void populateWAMIConvertFuncPatterns(TypeConverter &typeConverter,
                                     RewritePatternSet &patterns) {
  patterns.add<FuncOpLowering, ReturnOpLowering, EarlyReturnOpConversion,
               CallOpLowering, UnreachableOpLowering>(typeConverter,
                                                      patterns.getContext());
}

} // namespace mlir::wami

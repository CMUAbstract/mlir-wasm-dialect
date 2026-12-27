//===- CIRConvertFunc.cpp - ClangIR function patterns -----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "../ConversionSupport/ConversionUtils.h"
#include "../ConversionSupport/FunctionInstrumentation.h"
#include "../ConversionSupport/PassedValues.h"
#include "../Diagnostics.h"
#include "CIRConversionPatterns.h"
#include "WAMI/WAMIDialect.h"

#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"

namespace mlir::cirtocore {

static LogicalResult setLinkage(cir::FuncOp op, func::FuncOp function,
                                bool isDefinition) {
  FailureOr<SymbolBinding> binding =
      convertLinkage(op.getLinkage(), op.getLoc());
  if (failed(binding))
    return failure();
  if (!isDefinition || *binding == SymbolBinding::Local)
    function.setPrivate();
  if (*binding == SymbolBinding::Weak)
    function->setAttr(wami::WAMIDialect::getBindingAttrName(),
                      StringAttr::get(function.getContext(), "weak"));
  return success();
}

/// Tells the linker under which names the host provides or sees the function.
static void setHostNames(cir::FuncOp op, func::FuncOp function,
                         bool isDefinition) {
  auto copyName = [&](StringRef sourceName, StringRef targetName) {
    if (Attribute name = op->getAttr(sourceName))
      function->setAttr(targetName, name);
  };
  if (!isDefinition) {
    copyName(cir::CIRDialect::getWasmImportModuleAttrName(),
             wami::WAMIDialect::getImportModuleAttrName());
    copyName(cir::CIRDialect::getWasmImportNameAttrName(),
             wami::WAMIDialect::getImportNameAttrName());
    return;
  }
  // The linker exports no `static` function, whatever its attributes say.
  if (!function.isPrivate())
    copyName(cir::CIRDialect::getWasmExportNameAttrName(),
             wami::WAMIDialect::getExportNameAttrName());
}

/// Programs may rely on an always_inline function being inlined and provide no
/// external definition. Calling a local copy of the body has the same effect.
static bool mustBeInlined(cir::FuncOp op) {
  return op.getInlineKind() == cir::InlineKind::AlwaysInline;
}

namespace {

struct FuncOpLowering : CIRToCorePattern<cir::FuncOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::FuncOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;

private:
  LogicalResult convertAlias(cir::FuncOp op, const LoweredSignature &signature,
                             ConversionPatternRewriter &rewriter) const;
  LogicalResult moveBody(cir::FuncOp op, func::FuncOp function,
                         const LoweredSignature &signature,
                         ConversionPatternRewriter &rewriter) const;
};

/// An alias has no body of its own, which makes it a declaration for MLIR and
/// forces private visibility, so its binding is always spelled out.
LogicalResult
FuncOpLowering::convertAlias(cir::FuncOp op, const LoweredSignature &signature,
                             ConversionPatternRewriter &rewriter) const {
  Location loc = op.getLoc();
  StringRef name = op.getSymName();
  if (op->hasAttr(cir::CIRDialect::getWasmExportNameAttrName()))
    return unsupported(loc, "export name of function alias @" + name);
  FailureOr<StringRef> target = context.resolveAlias(name, loc);
  FailureOr<SymbolBinding> binding = convertLinkage(op.getLinkage(), loc);
  if (failed(target) || failed(binding))
    return failure();
  const FunctionSymbol *aliasee = context.lookupFunction(*target);
  if (!aliasee || !aliasee->isDefinition)
    return unsupported(loc, "function alias @" + name + " of @" + *target +
                                ", which is not a function definition");
  FailureOr<LoweredSignature> targetSignature =
      context.lowerSignature(*aliasee, loc);
  if (failed(targetSignature))
    return failure();
  if (targetSignature->coreType != signature.coreType)
    return unsupported(loc, "function alias @" + name + " of @" + *target +
                                ", which has a different wasm signature");

  auto alias = func::FuncOp::create(rewriter, loc,
                                    context.lookupFunction(name)->coreName,
                                    signature.coreType);
  alias.setPrivate();
  alias->setAttr(
      wami::WAMIDialect::getAliasAttrName(),
      FlatSymbolRefAttr::get(rewriter.getContext(), aliasee->coreName));
  if (*binding != SymbolBinding::Global)
    alias->setAttr(wami::WAMIDialect::getBindingAttrName(),
                   rewriter.getStringAttr(
                       *binding == SymbolBinding::Local ? "local" : "weak"));
  rewriter.eraseOp(op);
  return success();
}

/// Moves the body of `op` into `function` behind a new entry block that
/// adapts the wasm-level parameters to the values the body uses.
LogicalResult
FuncOpLowering::moveBody(cir::FuncOp op, func::FuncOp function,
                         const LoweredSignature &signature,
                         ConversionPatternRewriter &rewriter) const {
  Location loc = op.getLoc();
  FailureOr<Block *> bodyEntry =
      rewriter.convertRegionTypes(&op.getBody(), *getTypeConverter());
  if (failed(bodyEntry))
    return unsupported(loc, "block argument type in @" + op.getSymName());
  rewriter.inlineRegionBefore(op.getBody(), function.getBody(), function.end());

  ArrayRef<Type> coreInputs = signature.coreType.getInputs();
  OpBuilder::InsertionGuard guard(rewriter);
  Block *prologue = rewriter.createBlock(
      &function.getBody(), function.getBody().begin(), coreInputs,
      SmallVector<Location>(coreInputs.size(), loc));
  SmallVector<Value> bodyArguments;
  unsigned coreIndex = signature.firstParameterIndex();
  for (auto [passing, bodyArgument] :
       llvm::zip_equal(signature.parameters, (*bodyEntry)->getArguments())) {
    ValueRange passed =
        prologue->getArguments().slice(coreIndex, passing.valueCount());
    coreIndex += passed.size();
    FailureOr<Value> received =
        createReceivedValue(context, rewriter, loc, passing, passed);
    if (failed(received))
      return failure();
    assert(received->getType() == bodyArgument.getType() &&
           "received value does not have the converted parameter type");
    bodyArguments.push_back(*received);
  }
  if (failed(callEntryHooks(context, rewriter, op)))
    return failure();
  cf::BranchOp::create(rewriter, loc, *bodyEntry, bodyArguments);
  return success();
}

LogicalResult
FuncOpLowering::matchAndRewrite(cir::FuncOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const {
  Location loc = op.getLoc();
  const FunctionSymbol *symbol = context.lookupFunction(op.getSymName());
  FailureOr<LoweredSignature> signature = context.lowerSignature(*symbol, loc);
  if (failed(signature))
    return failure();

  if (op.getAliasee())
    return convertAlias(op, *signature, rewriter);

  bool isInlineCopy =
      op.getLinkage() == cir::GlobalLinkageKind::AvailableExternallyLinkage;
  bool isDefinition =
      !op.isDeclaration() && (!isInlineCopy || mustBeInlined(op));
  if (isDefinition && failed(verifyInstrumentation(op)))
    return failure();
  auto function = func::FuncOp::create(rewriter, loc, symbol->coreName,
                                       signature->coreType);
  if (isInlineCopy)
    function.setPrivate();
  else if (failed(setLinkage(op, function, isDefinition)))
    return failure();
  setHostNames(op, function, isDefinition);
  if (context.isRetained(op.getSymName()))
    function->setAttr(wami::WAMIDialect::getRetainAttrName(),
                      rewriter.getUnitAttr());

  if (isDefinition) {
    context.setSignature(function, *signature);
    if (failed(moveBody(op, function, *signature, rewriter)))
      return failure();
  }
  rewriter.eraseOp(op);
  return success();
}

} // namespace

void populateCIRConvertFuncPatterns(ConversionContext &context,
                                    RewritePatternSet &patterns) {
  patterns.add<FuncOpLowering>(context, patterns.getContext());
}

} // namespace mlir::cirtocore

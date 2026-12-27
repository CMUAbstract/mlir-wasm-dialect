//===- CIRConvertGlobals.cpp - ClangIR global variables ---------*- C++ -*-===//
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

namespace mlir::cirtocore {

/// The lists of `__attribute__((used))` symbols are not objects in memory; the
/// conversion context has recorded what they say about other symbols.
static LogicalResult eraseSymbolList(cir::GlobalOp op,
                                     ConversionPatternRewriter &rewriter) {
  StringRef name = op.getSymName();
  if (name != "llvm.used" && name != "llvm.compiler.used")
    return unsupported(op.getLoc(), "symbol list @" + name);
  rewriter.eraseOp(op);
  return success();
}

static void createDeclaration(cir::GlobalOp op, SymbolBinding binding,
                              OpBuilder &builder) {
  declareExternalData(builder, op.getLoc(), op.getSymName(),
                      binding == SymbolBinding::Weak, op.getConstant());
}

/// Object writers turn the contents of these sections into start-up functions
/// instead of data.
static bool holdsInitFunctions(StringRef section) {
  return section.starts_with(".init_array") ||
         section.starts_with(".fini_array");
}

/// LLVM places a variable of address space 1 in a WebAssembly global.
static LogicalResult requireLinearMemory(cir::GlobalOp op) {
  auto space =
      dyn_cast_if_present<cir::TargetAddressSpaceAttr>(op.getAddrSpaceAttr());
  if (!space || space.getValue() == 0)
    return success();
  return unsupported(op.getLoc(), "address space " + Twine(space.getValue()) +
                                      " of @" + op.getSymName());
}

/// The linker exports the address of a variable, but only under the name of its
/// symbol.
static LogicalResult rejectExportName(cir::GlobalOp op) {
  auto name = op->getAttrOfType<StringAttr>(
      cir::CIRDialect::getWasmExportNameAttrName());
  if (!name)
    return success();
  return unsupported(op.getLoc(), "export name \"" + name.getValue() +
                                      "\" of variable @" + op.getSymName());
}

namespace {

struct GlobalOpLowering : CIRToCorePattern<cir::GlobalOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::GlobalOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    if (op.getLinkage() == cir::GlobalLinkageKind::AppendingLinkage)
      return eraseSymbolList(op, rewriter);
    if (!op.getCtorRegion().empty() || !op.getDtorRegion().empty())
      return unsupported(loc, "dynamic initializer of @" + op.getSymName());
    if (failed(requireLinearMemory(op)) || failed(rejectExportName(op)))
      return failure();
    if (op.getLinkage() == cir::GlobalLinkageKind::AvailableExternallyLinkage) {
      createDeclaration(op, SymbolBinding::Global, rewriter);
      rewriter.eraseOp(op);
      return success();
    }
    FailureOr<SymbolBinding> binding = convertLinkage(op.getLinkage(), loc);
    if (failed(binding))
      return failure();

    if (op.isDeclaration()) {
      createDeclaration(op, *binding, rewriter);
    } else if (op.getAliasee()) {
      if (failed(createAlias(op, *binding, rewriter)))
        return failure();
    } else if (failed(createDefinition(op, *binding, rewriter))) {
      return failure();
    }
    rewriter.eraseOp(op);
    return success();
  }

private:
  LogicalResult createAlias(cir::GlobalOp op, SymbolBinding binding,
                            OpBuilder &builder) const;
  LogicalResult createDefinition(cir::GlobalOp op, SymbolBinding binding,
                                 OpBuilder &builder) const;
};

LogicalResult GlobalOpLowering::createAlias(cir::GlobalOp op,
                                            SymbolBinding binding,
                                            OpBuilder &builder) const {
  Location loc = op.getLoc();
  FailureOr<StringRef> target = context.resolveAlias(op.getSymName(), loc);
  if (failed(target))
    return failure();
  if (!context.lookupGlobalType(*target))
    return unsupported(loc, "variable alias @" + op.getSymName() + " of @" +
                                *target + ", which is not a variable");
  wami::GlobalOp::create(
      builder, loc, op.getSymName(),
      binding == SymbolBinding::Local ? builder.getStringAttr("private")
                                      : StringAttr(),
      binding == SymbolBinding::Weak, op.getConstant(), /*retain=*/false,
      /*external=*/false, IntegerAttr(), IntegerAttr(), StringAttr(),
      StringAttr(), ArrayAttr(),
      FlatSymbolRefAttr::get(builder.getContext(), *target));
  return success();
}

LogicalResult GlobalOpLowering::createDefinition(cir::GlobalOp op,
                                                 SymbolBinding binding,
                                                 OpBuilder &builder) const {
  Location loc = op.getLoc();
  Type type = op.getSymType();
  StringRef section = op.getSection().value_or("");
  if (holdsInitFunctions(section))
    return unsupported(loc, "section \"" + section + "\" of @" +
                                op.getSymName() +
                                "; use the constructor or destructor "
                                "attribute on the function");
  FailureOr<SerializedInitializer> initializer =
      serializeInitializer(context, *op.getInitialValue(), type, loc);
  if (failed(initializer))
    return failure();
  GlobalProperties properties;
  properties.name = op.getSymName().str();
  properties.alignment =
      op.getAlignment().value_or(context.getLayout().alignOf(type));
  properties.section = section.str();
  properties.isPrivate = binding == SymbolBinding::Local;
  properties.isWeak = binding == SymbolBinding::Weak;
  properties.isConstant = op.getConstant();
  properties.isRetained = context.isRetained(op.getSymName());
  createGlobalDefinition(builder, loc, properties, *initializer);
  return success();
}

} // namespace

void populateCIRConvertGlobalsPatterns(ConversionContext &context,
                                       RewritePatternSet &patterns) {
  patterns.add<GlobalOpLowering>(context, patterns.getContext());
}

} // namespace mlir::cirtocore

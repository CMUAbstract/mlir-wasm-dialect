//===- CIRToCorePasses.cpp - ClangIR frontend passes ------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "CIRToCore/CIRToCorePasses.h"
#include "ConversionContext.h"
#include "ConversionPatterns/CIRConversionPatterns.h"
#include "ConversionPatterns/CIRConvertVarArgs.h"
#include "ConversionSupport/ConversionUtils.h"
#include "Diagnostics.h"
#include "Finalization/ProgramEntry.h"
#include "Finalization/StaticInitialization.h"
#include "Preparation/FortifiedCalls.h"
#include "Preparation/LabelAddresses.h"
#include "Preparation/LanewiseOperations.h"
#include "Preparation/LoopCarriedAggregates.h"
#include "Preparation/OverflowChecks.h"
#include "WAMI/WAMIDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Transforms/RegionUtils.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

namespace mlir::cirtocore {

#define GEN_PASS_DEF_CONVERTCIRTOCORE
#include "CIRToCore/CIRToCorePasses.h.inc"

static void populateCIRToCorePatterns(ConversionContext &context,
                                      RewritePatternSet &patterns) {
  populateCIRConvertArithmeticPatterns(context, patterns);
  populateCIRConvertCallsPatterns(context, patterns);
  populateCIRConvertCastsPatterns(context, patterns);
  populateCIRConvertConstantsPatterns(context, patterns);
  populateCIRConvertControlFlowPatterns(context, patterns);
  populateCIRConvertFuncPatterns(context, patterns);
  populateCIRConvertGlobalsPatterns(context, patterns);
  populateCIRConvertMemoryPatterns(context, patterns);
  populateCIRConvertVarArgsPatterns(context, patterns);
  populateCIRConvertBitfieldsPatterns(context, patterns);
  populateCIRConvertInlineAsmPatterns(context, patterns);
  populateCIRConvertAtomicsPatterns(context, patterns);
  populateCIRConvertIntegerBuiltinsPatterns(context, patterns);
  populateCIRConvertFloatBuiltinsPatterns(context, patterns);
  populateCIRConvertBuiltinsPatterns(context, patterns);
  populateCIRConvertWasmIntrinsicsPatterns(context, patterns);
  populateCIRConvertComplexPatterns(context, patterns);
  populateCIRConvertVectorsPatterns(context, patterns);
}

/// The conversion driver never visits unreachable blocks, which would leave
/// their ClangIR operations behind.
static void eraseUnreachableBlocksOfFunctions(ModuleOp module) {
  IRRewriter rewriter(module.getContext());
  for (cir::FuncOp function : module.getOps<cir::FuncOp>())
    (void)eraseUnreachableBlocks(rewriter, function->getRegions());
}

static bool describesClangIR(NamedAttribute attribute) {
  StringRef name = attribute.getName().strref();
  return name.starts_with("cir.") || name == DLTIDialect::kDataLayoutAttrName;
}

/// Module attributes of ClangIR mention ClangIR types and attributes, which
/// the consumers of the converted module cannot parse.
static void dropClangIRModuleAttributes(ModuleOp module) {
  SmallVector<StringAttr> dropped;
  for (NamedAttribute attribute : module->getAttrs())
    if (describesClangIR(attribute))
      dropped.push_back(attribute.getName());
  for (StringAttr name : dropped)
    module->removeAttr(name);
}

/// The conversion hard-codes the wasm32 representation of addresses.
static LogicalResult requireWasm32Pointers(ConversionContext &context,
                                           ModuleOp module) {
  constexpr uint64_t wasm32PointerSize = 4;
  Type pointer = cir::PointerType::get(cir::VoidType::get(module.getContext()));
  uint64_t pointerSize = context.getLayout().sizeOf(pointer);
  if (pointerSize == wasm32PointerSize)
    return success();
  return module.emitError()
         << "convert-cir-to-core: unsupported target: the data layout of the "
            "module makes pointers "
         << pointerSize << " bytes wide, wasm32 needs " << wasm32PointerSize;
}

static LogicalResult rejectFileScopeAssembly(ModuleOp module) {
  auto statements = module->getAttrOfType<ArrayAttr>(
      cir::CIRDialect::getModuleLevelAsmAttrName());
  if (!statements)
    return success();
  for (auto statement : statements.getAsRange<StringAttr>())
    if (!containsNoCode(statement))
      return unsupported(module.getLoc(),
                         "file-scope assembly '" + statement.getValue() + "'");
  return success();
}

namespace {

struct ConvertCIRToCore final : impl::ConvertCIRToCoreBase<ConvertCIRToCore> {
  using ConvertCIRToCoreBase::ConvertCIRToCoreBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    lowerLabelAddresses(module);
    simplifyFortifiedCalls(module);
    legalizeOverflowChecks(module);
    eraseUnreachableBlocksOfFunctions(module);

    ConversionContext context(module);
    if (failed(requireWasm32Pointers(context, module)) ||
        failed(rejectFileScopeAssembly(module)))
      return signalPassFailure();
    copyLoopCarriedAggregates(module, context.getLayout());
    if (failed(splitLanewiseOperations(context)))
      return signalPassFailure();

    ConversionTarget target(getContext());
    target.addIllegalDialect<cir::CIRDialect>();
    target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });

    RewritePatternSet patterns(&getContext());
    populateCIRToCorePatterns(context, patterns);

    ConversionConfig config;
    config.allowPatternRollback = false;
    if (failed(applyPartialConversion(module, target, std::move(patterns),
                                      config)) ||
        failed(lowerStaticInitialization(context)) ||
        failed(createProgramEntry(module)))
      return signalPassFailure();
    dropClangIRModuleAttributes(module);
  }
};

} // namespace

} // namespace mlir::cirtocore

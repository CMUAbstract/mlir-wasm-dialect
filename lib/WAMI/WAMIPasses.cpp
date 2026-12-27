//===- WAMIPasses.cpp - WAMI dialect passes ---------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "WAMI/WAMIPasses.h"
#include "ConversionPatterns/WAMIConversionPatterns.h"
#include "WAMI/WAMIDialect.h"
#include "WAMI/WAMIOps.h"
#include "WAMITypeConverter.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::wami {

#define GEN_PASS_DEF_WAMICONVERTARITH
#define GEN_PASS_DEF_WAMICONVERTMATH
#define GEN_PASS_DEF_WAMICONVERTFUNC
#define GEN_PASS_DEF_WAMICONVERTMEMREF
#define GEN_PASS_DEF_WAMICONVERTSCF
#define GEN_PASS_DEF_WAMICONVERTALL
#include "WAMI/WAMIPasses.h.inc"

using PopulatePatternsFn =
    function_ref<void(TypeConverter &, RewritePatternSet &)>;

template <typename DialectOrOp>
static void addIllegalSource(ConversionTarget &target) {
  if constexpr (std::is_base_of_v<Dialect, DialectOrOp>)
    target.addIllegalDialect<DialectOrOp>();
  else
    target.addIllegalOp<DialectOrOp>();
}

/// Converts every op of `Sources`, each a dialect or a single op, in `roots`
/// with the patterns added by `populatePatterns`. The roots are converted in
/// the given order; they must hold every op to convert in `module`. All other
/// source and target dialects stay legal, so that their ops (which may be
/// cloned or created by patterns) are accepted by the conversion framework.
template <typename... Sources>
static LogicalResult convertDialects(ModuleOp module,
                                     PopulatePatternsFn populatePatterns,
                                     ArrayRef<Operation *> roots) {
  MLIRContext *context = module.getContext();
  WAMITypeConverter typeConverter(context);

  ConversionTarget target(*context);
  target.addLegalDialect<wasmssa::WasmSSADialect, WAMIDialect,
                         arith::ArithDialect, math::MathDialect,
                         func::FuncDialect, scf::SCFDialect,
                         memref::MemRefDialect, ub::UBDialect>();
  target.addLegalOp<UnrealizedConversionCastOp>();
  (addIllegalSource<Sources>(target), ...);
  // Its operands have the types of the function's results.
  bool convertsFunctions = (std::is_same_v<Sources, func::FuncDialect> || ...);
  if (convertsFunctions)
    target.addDynamicallyLegalOp<ReturnOp>(
        [&](ReturnOp op) { return typeConverter.isLegal(op); });

  RewritePatternSet patterns(context);
  populatePatterns(typeConverter, patterns);
  return applyPartialConversion(roots, target, std::move(patterns));
}

template <typename... Sources>
static LogicalResult convertDialects(ModuleOp module,
                                     PopulatePatternsFn populatePatterns) {
  return convertDialects<Sources...>(module, populatePatterns,
                                     module.getOperation());
}

/// Returns all scf operations that are not nested in others, last one first.
/// The patterns move everything behind the operation they convert to a new
/// block. In this order, each operation of a function body moves only once,
/// whereas front to back it would move once for each scf operation before it.
static SmallVector<Operation *> outermostScfOpsInReverse(ModuleOp module) {
  SmallVector<Operation *> ops;
  module->walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (!isa<scf::SCFDialect>(op->getDialect()))
      return WalkResult::advance();
    ops.push_back(op);
    return WalkResult::skip();
  });
  std::reverse(ops.begin(), ops.end());
  return ops;
}

static LogicalResult reconcileAllUnrealizedCasts(ModuleOp module) {
  SmallVector<UnrealizedConversionCastOp> castOps;
  module->walk(
      [&](UnrealizedConversionCastOp castOp) { castOps.push_back(castOp); });
  SmallVector<UnrealizedConversionCastOp> remainingCasts;
  reconcileUnrealizedCasts(castOps, &remainingCasts);
  if (remainingCasts.empty())
    return success();
  return emitError(module.getLoc())
         << remainingCasts.size()
         << " unrealized conversion cast(s) could not be reconciled";
}

namespace {

struct WAMIConvertArith final : impl::WAMIConvertArithBase<WAMIConvertArith> {
  using WAMIConvertArithBase::WAMIConvertArithBase;

  void runOnOperation() override {
    if (failed(convertDialects<arith::ArithDialect, ub::PoisonOp>(
            getOperation(), populateWAMIConvertArithPatterns)))
      signalPassFailure();
  }
};

struct WAMIConvertMath final : impl::WAMIConvertMathBase<WAMIConvertMath> {
  using WAMIConvertMathBase::WAMIConvertMathBase;

  void runOnOperation() override {
    if (failed(convertDialects<math::MathDialect>(
            getOperation(), populateWAMIConvertMathPatterns)))
      signalPassFailure();
  }
};

struct WAMIConvertFunc final : impl::WAMIConvertFuncBase<WAMIConvertFunc> {
  using WAMIConvertFuncBase::WAMIConvertFuncBase;

  void runOnOperation() override {
    if (failed(convertDialects<func::FuncDialect, ub::UnreachableOp>(
            getOperation(), populateWAMIConvertFuncPatterns)))
      signalPassFailure();
  }
};

struct WAMIConvertScf final : impl::WAMIConvertScfBase<WAMIConvertScf> {
  using WAMIConvertScfBase::WAMIConvertScfBase;

  void runOnOperation() override {
    if (failed(convertDialects<scf::SCFDialect>(
            getOperation(), populateWAMIConvertScfPatterns,
            outermostScfOpsInReverse(getOperation()))))
      signalPassFailure();
  }
};

struct WAMIConvertMemref final
    : impl::WAMIConvertMemrefBase<WAMIConvertMemref> {
  using WAMIConvertMemrefBase::WAMIConvertMemrefBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    WAMIBaseAddressAnalysis baseAddressAnalysis(module);
    if (failed(convertDialects<memref::MemRefDialect>(
            module,
            [&](TypeConverter &typeConverter, RewritePatternSet &patterns) {
              populateWAMIConvertMemrefPatterns(typeConverter, patterns,
                                                baseAddressAnalysis);
            })))
      signalPassFailure();
  }
};

struct WAMIConvertAll final : impl::WAMIConvertAllBase<WAMIConvertAll> {
  using WAMIConvertAllBase::WAMIConvertAllBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    WAMIBaseAddressAnalysis baseAddressAnalysis(module);
    auto populateAllPatterns = [&](TypeConverter &typeConverter,
                                   RewritePatternSet &patterns) {
      populateWAMIConvertArithPatterns(typeConverter, patterns);
      populateWAMIConvertMathPatterns(typeConverter, patterns);
      populateWAMIConvertFuncPatterns(typeConverter, patterns);
      populateWAMIConvertScfPatterns(typeConverter, patterns);
      populateWAMIConvertMemrefPatterns(typeConverter, patterns,
                                        baseAddressAnalysis);
    };
    if (failed(
            convertDialects<arith::ArithDialect, math::MathDialect,
                            func::FuncDialect, scf::SCFDialect,
                            memref::MemRefDialect, ub::PoisonOp,
                            ub::UnreachableOp>(module, populateAllPatterns)) ||
        failed(reconcileAllUnrealizedCasts(module)))
      signalPassFailure();
  }
};

} // namespace

} // namespace mlir::wami

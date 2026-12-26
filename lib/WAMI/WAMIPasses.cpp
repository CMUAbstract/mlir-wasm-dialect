//===- WAMIPasses.cpp - WAMI dialect passes ---------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements passes for the WAMI dialect and conversion passes
// to the upstream WasmSSA dialect.
//
//===----------------------------------------------------------------------===//

#include "WAMI/WAMIPasses.h"
#include "ConversionPatterns/WAMIConvertArith.h"
#include "ConversionPatterns/WAMIConvertFunc.h"
#include "ConversionPatterns/WAMIConvertMath.h"
#include "ConversionPatterns/WAMIConvertMemref.h"
#include "ConversionPatterns/WAMIConvertScf.h"
#include "WAMI/WAMIDialect.h"
#include "WAMI/WAMIOps.h"
#include "WAMITypeConverter.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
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

/// Converts every op of \p SourceDialects in \p module with the patterns added
/// by \p populatePatterns. All other source and target dialects stay legal, so
/// that their ops (which may be cloned or created by patterns) are accepted by
/// the conversion framework.
template <typename... SourceDialects>
static LogicalResult convertDialects(ModuleOp module,
                                     PopulatePatternsFn populatePatterns) {
  MLIRContext *context = module.getContext();
  WAMITypeConverter typeConverter(context);

  ConversionTarget target(*context);
  target.addLegalDialect<wasmssa::WasmSSADialect, WAMIDialect,
                         arith::ArithDialect, math::MathDialect,
                         func::FuncDialect, scf::SCFDialect,
                         memref::MemRefDialect>();
  target.addLegalOp<UnrealizedConversionCastOp>();
  target.addIllegalDialect<SourceDialects...>();

  RewritePatternSet patterns(context);
  populatePatterns(typeConverter, patterns);
  return applyPartialConversion(module, target, std::move(patterns));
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

class WAMIConvertArith : public impl::WAMIConvertArithBase<WAMIConvertArith> {
public:
  using impl::WAMIConvertArithBase<WAMIConvertArith>::WAMIConvertArithBase;

  void runOnOperation() final {
    if (failed(convertDialects<arith::ArithDialect>(
            getOperation(), populateWAMIConvertArithPatterns)))
      signalPassFailure();
  }
};

class WAMIConvertMath : public impl::WAMIConvertMathBase<WAMIConvertMath> {
public:
  using impl::WAMIConvertMathBase<WAMIConvertMath>::WAMIConvertMathBase;

  void runOnOperation() final {
    if (failed(convertDialects<math::MathDialect>(
            getOperation(), populateWAMIConvertMathPatterns)))
      signalPassFailure();
  }
};

class WAMIConvertFunc : public impl::WAMIConvertFuncBase<WAMIConvertFunc> {
public:
  using impl::WAMIConvertFuncBase<WAMIConvertFunc>::WAMIConvertFuncBase;

  void runOnOperation() final {
    if (failed(convertDialects<func::FuncDialect>(
            getOperation(), populateWAMIConvertFuncPatterns)))
      signalPassFailure();
  }
};

class WAMIConvertScf : public impl::WAMIConvertScfBase<WAMIConvertScf> {
public:
  using impl::WAMIConvertScfBase<WAMIConvertScf>::WAMIConvertScfBase;

  void runOnOperation() final {
    if (failed(convertDialects<scf::SCFDialect>(
            getOperation(), populateWAMIConvertScfPatterns)))
      signalPassFailure();
  }
};

class WAMIConvertMemref
    : public impl::WAMIConvertMemrefBase<WAMIConvertMemref> {
public:
  using impl::WAMIConvertMemrefBase<WAMIConvertMemref>::WAMIConvertMemrefBase;

  void runOnOperation() final {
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

class WAMIConvertAll : public impl::WAMIConvertAllBase<WAMIConvertAll> {
public:
  using impl::WAMIConvertAllBase<WAMIConvertAll>::WAMIConvertAllBase;

  void runOnOperation() final {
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
    if (failed(convertDialects<arith::ArithDialect, math::MathDialect,
                               func::FuncDialect, scf::SCFDialect,
                               memref::MemRefDialect>(module,
                                                      populateAllPatterns)) ||
        failed(reconcileAllUnrealizedCasts(module)))
      signalPassFailure();
  }
};

} // namespace

} // namespace mlir::wami

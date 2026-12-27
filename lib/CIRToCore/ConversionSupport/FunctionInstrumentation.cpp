//===- FunctionInstrumentation.cpp - Profiling hooks ------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "FunctionInstrumentation.h"
#include "../Diagnostics.h"
#include "LibraryCalls.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

namespace mlir::cirtocore {

/// Whether `hook` is called without arguments. The other hooks receive the
/// instrumented function and its return address.
static bool takesNoArguments(StringRef hook) {
  return hook == "__cyg_profile_func_enter_bare" || hook == "__mcount" ||
         hook == "mcount";
}

static LogicalResult rejectReturnAddress(Location loc, StringRef hook) {
  return unsupported(loc, "instrumentation with @" + hook +
                              ", which receives the return address, which wasm "
                              "code cannot observe");
}

/// Clang implements these options for targets whose code is patched in place.
static LogicalResult rejectPatchableEntry(cir::FuncOp function) {
  for (StringRef name : {cir::CIRDialect::getFEntryCallAttrName(),
                         cir::CIRDialect::getMNopMCountAttrName(),
                         cir::CIRDialect::getMRecordMCountAttrName()})
    if (function->hasAttr(name))
      return unsupported(function.getLoc(),
                         "function attribute '" + name + "'");
  return success();
}

/// Every exit hook receives the return address.
static LogicalResult rejectExitHooks(cir::FuncOp function) {
  for (StringRef name :
       {cir::CIRDialect::getInstrumentFunctionExitAttrName(),
        cir::CIRDialect::getInstrumentFunctionExitInlinedAttrName()})
    if (auto hook = function->getAttrOfType<StringAttr>(name))
      return rejectReturnAddress(function.getLoc(), hook);
  return success();
}

static SmallVector<StringAttr, 2> getEntryHooks(cir::FuncOp function) {
  SmallVector<StringAttr, 2> hooks;
  for (StringRef name :
       {cir::CIRDialect::getInstrumentFunctionEntryAttrName(),
        cir::CIRDialect::getInstrumentFunctionEntryInlinedAttrName()})
    if (auto hook = function->getAttrOfType<StringAttr>(name))
      hooks.push_back(hook);
  return hooks;
}

/// An inline definition stands for the real one, which reports its calls.
static bool isInstrumented(cir::FuncOp function) {
  return function.getLinkage() !=
         cir::GlobalLinkageKind::AvailableExternallyLinkage;
}

LogicalResult verifyInstrumentation(cir::FuncOp function) {
  if (!isInstrumented(function))
    return success();
  if (failed(rejectPatchableEntry(function)) ||
      failed(rejectExitHooks(function)))
    return failure();
  for (StringAttr hook : getEntryHooks(function))
    if (!takesNoArguments(hook))
      return rejectReturnAddress(function.getLoc(), hook);
  return success();
}

LogicalResult callEntryHooks(ConversionContext &context, OpBuilder &builder,
                             cir::FuncOp function) {
  if (!isInstrumented(function))
    return success();
  auto voidType = cir::VoidType::get(builder.getContext());
  for (StringAttr hook : getEntryHooks(function))
    if (failed(callLibraryFunction(context, builder, function.getLoc(),
                                   {hook.str(), {}, voidType}, {})))
      return failure();
  return success();
}

} // namespace mlir::cirtocore

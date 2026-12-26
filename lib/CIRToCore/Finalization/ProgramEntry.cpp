//===- ProgramEntry.cpp - Entry point expected by wasi-libc -----*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ProgramEntry.h"
#include "../ConversionSupport/ConversionUtils.h"
#include "../Diagnostics.h"
#include "WAMI/WAMIOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace mlir::cirtocore {

static bool isSupportedMain(FunctionType type) {
  constexpr unsigned maxParameterCount = 3;
  auto isI32 = [](Type type) { return type.isInteger(32); };
  return type.getNumInputs() <= maxParameterCount &&
         llvm::all_of(type.getInputs(), isI32) &&
         llvm::all_of(type.getResults(), isI32);
}

static Value loadEnvironment(OpBuilder &builder, Location loc,
                             ModuleOp module) {
  constexpr StringLiteral environmentName = "environ";
  if (!module.lookupSymbol(environmentName)) {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToEnd(module.getBody());
    declareExternalData(builder, loc, environmentName, /*isWeak=*/false,
                        /*isConstant=*/false);
  }
  Value address = wami::SymbolAddressOp::create(builder, loc, environmentName);
  return wami::LoadOp::create(builder, loc, builder.getI32Type(), address);
}

LogicalResult createProgramEntry(ModuleOp module) {
  auto main = module.lookupSymbol<func::FuncOp>("main");
  if (!main || main.isDeclaration())
    return success();
  Location loc = main.getLoc();
  FunctionType mainType = main.getFunctionType();
  if (!isSupportedMain(mainType))
    return unsupported(loc, "signature of main");

  bool takesArguments = mainType.getNumInputs() != 0;
  OpBuilder builder = OpBuilder::atBlockEnd(module.getBody());
  Type i32 = builder.getI32Type();
  SmallVector<Type> entryInputs(takesArguments ? 2 : 0, i32);
  auto entry = func::FuncOp::create(
      builder, loc, takesArguments ? "__main_argc_argv" : "__main_void",
      builder.getFunctionType(entryInputs, i32));
  builder.setInsertionPointToStart(entry.addEntryBlock());

  SmallVector<Value> arguments = llvm::to_vector(
      ValueRange(entry.getArguments().take_front(mainType.getNumInputs())));
  if (arguments.size() < mainType.getNumInputs())
    arguments.push_back(loadEnvironment(builder, loc, module));
  auto call = func::CallOp::create(builder, loc, main, arguments);
  Value status = call.getNumResults() == 0
                     ? createIntegerConstant(builder, loc, i32, 0)
                     : call.getResult(0);
  func::ReturnOp::create(builder, loc, status);
  return success();
}

} // namespace mlir::cirtocore

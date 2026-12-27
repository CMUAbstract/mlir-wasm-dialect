//===- LibraryCalls.cpp - Calls of C library functions ----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "LibraryCalls.h"
#include "../Diagnostics.h"
#include "MemoryAccess.h"
#include "PassedValues.h"

namespace mlir::cirtocore {

static LogicalResult rejectNameClash(Location loc, StringRef name) {
  return unsupported(loc, "call of library function @" + name +
                              ", whose name the module uses differently");
}

/// Makes sure that the converted module has a symbol for `function` with the
/// wasm-level type `type`; returns its name.
static FailureOr<std::string>
getOrDeclareFunction(ConversionContext &context, OpBuilder &builder,
                     Location loc, const LibraryFunction &function,
                     FunctionType type) {
  StringRef name = function.name;
  if (context.lookupGlobalType(name))
    return rejectNameClash(loc, name);
  if (const FunctionSymbol *source = context.lookupFunction(name)) {
    FailureOr<LoweredSignature> signature =
        context.lowerSignature(*source, loc);
    if (failed(signature))
      return failure();
    if (signature->coreType != type)
      return rejectNameClash(loc, name);
    return source->coreName;
  }

  ModuleOp module = context.getModule();
  if (auto declared = module.lookupSymbol<func::FuncOp>(name)) {
    assert(declared.getFunctionType() == type &&
           "library function declared with two signatures");
    return name.str();
  }
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(module.getBody());
  func::FuncOp::create(builder, loc, name, type).setPrivate();
  return name.str();
}

FailureOr<Value> callLibraryFunction(ConversionContext &context,
                                     OpBuilder &builder, Location loc,
                                     const LibraryFunction &function,
                                     ArrayRef<Value> arguments) {
  FailureOr<LoweredSignature> signature = context.getABI().lowerSignature(
      cir::FuncType::get(function.parameterTypes, function.resultType),
      /*attributes=*/{}, loc);
  if (failed(signature))
    return failure();
  FailureOr<std::string> callee = getOrDeclareFunction(
      context, builder, loc, function, signature->coreType);
  if (failed(callee))
    return failure();

  const ValuePassing &result = signature->result;
  SmallVector<Value> coreArguments;
  if (signature->returnsThroughPointer())
    coreArguments.push_back(
        createTemporary(context, builder, loc, result.sourceType));
  for (auto [passing, argument] :
       llvm::zip_equal(signature->parameters, arguments)) {
    assert((passing.kind == PassingKind::Direct ||
            passing.kind == PassingKind::Extend) &&
           "library functions take scalars");
    FailureOr<SmallVector<Value>> passed =
        createPassedValues(context, builder, loc, passing, argument);
    if (failed(passed))
      return failure();
    llvm::append_range(coreArguments, *passed);
  }
  auto call = func::CallOp::create(
      builder, loc, *callee, signature->coreType.getResults(), coreArguments);
  if (signature->returnsThroughPointer())
    return loadValue(context, builder, loc, result.sourceType,
                     coreArguments.front());
  if (isa<cir::VoidType>(function.resultType))
    return Value();
  return createReceivedValue(context, builder, loc, result, call.getResults());
}

std::string getMathFunctionName(StringRef doubleName, Type type) {
  if (isa<cir::SingleType>(type))
    return (doubleName + "f").str();
  if (isa<cir::DoubleType>(type))
    return doubleName.str();
  assert((isa<cir::LongDoubleType, cir::FP128Type>(type)) &&
         "libm has no variant for this type");
  return (doubleName + "l").str();
}

} // namespace mlir::cirtocore

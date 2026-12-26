//===- FortifiedCalls.cpp - Calls of fortified C functions ------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "FortifiedCalls.h"
#include "../ConversionSupport/ConversionUtils.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/SymbolTable.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

namespace mlir::cirtocore {

namespace {

/// Where a fortified function takes the arguments its check depends on.
struct FortifiedFunction {
  StringLiteral name;
  StringLiteral plainName;
  unsigned objectSizeIndex;
  std::optional<unsigned> writtenSizeIndex = std::nullopt;
  /// The string whose bytes are the bytes written.
  std::optional<unsigned> writtenStringIndex = std::nullopt;
  /// A flag that asks for further checks unless it is zero.
  std::optional<unsigned> flagIndex = std::nullopt;

  bool isDropped(unsigned index) const {
    return index == objectSizeIndex || index == flagIndex;
  }
};

} // namespace

static const FortifiedFunction fortifiedFunctions[] = {
    {"__memcpy_chk", "memcpy", 3, 2},
    {"__memmove_chk", "memmove", 3, 2},
    {"__memset_chk", "memset", 3, 2},
    {"__mempcpy_chk", "mempcpy", 3, 2},
    {"__memccpy_chk", "memccpy", 4, 3},
    {"__strcpy_chk", "strcpy", 2, std::nullopt, 1},
    {"__stpcpy_chk", "stpcpy", 2, std::nullopt, 1},
    {"__strncpy_chk", "strncpy", 3, 2},
    {"__stpncpy_chk", "stpncpy", 3, 2},
    {"__strcat_chk", "strcat", 2},
    {"__strncat_chk", "strncat", 3},
    {"__strlcpy_chk", "strlcpy", 3},
    {"__strlcat_chk", "strlcat", 3},
    {"__sprintf_chk", "sprintf", 2, std::nullopt, std::nullopt, 1},
    {"__vsprintf_chk", "vsprintf", 2, std::nullopt, std::nullopt, 1},
    {"__snprintf_chk", "snprintf", 3, 1, std::nullopt, 2},
    {"__vsnprintf_chk", "vsnprintf", 3, 1, std::nullopt, 2},
};

static const FortifiedFunction *findFortifiedFunction(StringRef name) {
  const auto *function = llvm::find_if(fortifiedFunctions,
                                       [&](const FortifiedFunction &candidate) {
                                         return candidate.name == name;
                                       });
  return function == std::end(fortifiedFunctions) ? nullptr : function;
}

static Value skipCasts(Value value, cir::CastKind kind) {
  auto cast = value.getDefiningOp<cir::CastOp>();
  while (cast && cast.getKind() == kind) {
    value = cast.getSrc();
    cast = value.getDefiningOp<cir::CastOp>();
  }
  return value;
}

/// Returns the value of an integer constant, which may have been converted to
/// other integer types.
static std::optional<APInt> evaluateInteger(Value value) {
  if (std::optional<APInt> constant = getConstantInteger(value))
    return constant;
  auto conversion = value.getDefiningOp<cir::CastOp>();
  if (!conversion || conversion.getKind() != cir::CastKind::integral)
    return std::nullopt;
  auto sourceType = dyn_cast<cir::IntType>(conversion.getSrc().getType());
  auto type = dyn_cast<cir::IntType>(conversion.getType());
  std::optional<APInt> source = evaluateInteger(conversion.getSrc());
  if (!source || !sourceType || !type)
    return std::nullopt;
  return sourceType.isSigned() ? source->sextOrTrunc(type.getWidth())
                               : source->zextOrTrunc(type.getWidth());
}

/// Whether `value` is the largest `size_t`, which stands for an object of
/// unknown size.
static bool isUnknownSize(Value value) {
  if (auto query = skipCasts(value, cir::CastKind::integral)
                       .getDefiningOp<cir::ObjSizeOp>())
    return !query.getMin();
  std::optional<APInt> size = evaluateInteger(value);
  return size && size->isAllOnes();
}

/// Size of the constant string at `address` including its terminator.
static std::optional<uint64_t> getConstantStringSize(ModuleOp module,
                                                     Value address) {
  Value object = skipCasts(address, cir::CastKind::bitcast);
  object = skipCasts(object, cir::CastKind::array_to_ptrdecay);
  auto symbol = object.getDefiningOp<cir::GetGlobalOp>();
  if (!symbol)
    return std::nullopt;
  auto global = module.lookupSymbol<cir::GlobalOp>(symbol.getName());
  if (!global || !global.getConstant() || !global.getInitialValue())
    return std::nullopt;
  auto array = dyn_cast<cir::ConstArrayAttr>(*global.getInitialValue());
  auto bytes = array ? dyn_cast<StringAttr>(array.getElts()) : StringAttr();
  if (!bytes)
    return std::nullopt;
  size_t length = std::min(bytes.getValue().find('\0'), bytes.size());
  auto arrayType = cast<cir::ArrayType>(array.getType());
  if (length >= arrayType.getSize())
    return std::nullopt;
  return length + 1;
}

/// Number of bytes a call writes at most, if it is known.
static std::optional<uint64_t> getWrittenSize(ModuleOp module,
                                              const FortifiedFunction &function,
                                              OperandRange arguments) {
  if (function.writtenStringIndex)
    return getConstantStringSize(module,
                                 arguments[*function.writtenStringIndex]);
  if (!function.writtenSizeIndex)
    return std::nullopt;
  std::optional<APInt> size =
      evaluateInteger(arguments[*function.writtenSizeIndex]);
  return size ? std::optional(size->getLimitedValue()) : std::nullopt;
}

static bool isCheckRedundant(ModuleOp module, const FortifiedFunction &function,
                             OperandRange arguments) {
  if (function.flagIndex) {
    std::optional<APInt> flag = evaluateInteger(arguments[*function.flagIndex]);
    if (!flag || !flag->isZero())
      return false;
  }
  Value objectSize = arguments[function.objectSizeIndex];
  if (isUnknownSize(objectSize))
    return true;
  std::optional<uint64_t> writtenSize =
      getWrittenSize(module, function, arguments);
  std::optional<APInt> availableSize = evaluateInteger(objectSize);
  return writtenSize && availableSize && availableSize->uge(*writtenSize);
}

static cir::FuncType getPlainType(const FortifiedFunction &function,
                                  cir::FuncType type) {
  SmallVector<Type> parameters;
  for (auto [index, parameter] : llvm::enumerate(type.getInputs()))
    if (!function.isDropped(index))
      parameters.push_back(parameter);
  return cir::FuncType::get(parameters, type.getReturnType(), type.isVarArg());
}

static void callPlainFunction(cir::CallOp call,
                              const FortifiedFunction &function,
                              cir::FuncOp fortified) {
  auto module = call->getParentOfType<ModuleOp>();
  if (!module.lookupSymbol(function.plainName)) {
    OpBuilder builder(fortified);
    cir::FuncOp plain = cast<cir::FuncOp>(builder.clone(*fortified));
    plain.setSymName(function.plainName);
    plain.setFunctionType(getPlainType(function, fortified.getFunctionType()));
    plain.removeArgAttrsAttr();
  }
  SmallVector<Value> arguments;
  for (auto [index, argument] : llvm::enumerate(call.getArgOperands()))
    if (!function.isDropped(index))
      arguments.push_back(argument);
  OpBuilder builder(call);
  auto plainCall = cir::CallOp::create(
      builder, call.getLoc(),
      FlatSymbolRefAttr::get(call.getContext(), function.plainName),
      call.getNumResults() ? call.getResult().getType() : Type(), arguments);
  call->replaceAllUsesWith(plainCall);
  call.erase();
}

void simplifyFortifiedCalls(ModuleOp module) {
  module.walk([&](cir::CallOp call) {
    if (call.isIndirect())
      return;
    const FortifiedFunction *function =
        findFortifiedFunction(*call.getCallee());
    if (!function || call.getArgOperands().size() <= function->objectSizeIndex)
      return;
    auto fortified = module.lookupSymbol<cir::FuncOp>(function->name);
    if (!fortified || !fortified.isDeclaration() ||
        fortified.getFunctionType().getNumInputs() <=
            function->objectSizeIndex ||
        !isCheckRedundant(module, *function, call.getArgOperands()))
      return;
    callPlainFunction(call, *function, fortified);
  });
}

} // namespace mlir::cirtocore

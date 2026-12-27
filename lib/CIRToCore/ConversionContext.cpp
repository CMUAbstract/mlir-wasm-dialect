//===- ConversionContext.cpp - State of one ClangIR conversion --*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ConversionContext.h"
#include "Diagnostics.h"

#include "llvm/ADT/StringSet.h"

namespace mlir::cirtocore {

static constexpr StringLiteral linkerRetainedListName = "llvm.used";

/// wasi-libc's startup code calls `__main_void`. Clang's mangler already
/// renames the two-parameter `main`; the parameterless one is left to the
/// backend.
static bool isParameterlessMain(StringRef name, cir::FuncType type) {
  return name == "main" && type.getInputs().empty() && !type.isVarArg() &&
         isa<cir::IntType>(type.getReturnType());
}

ConversionContext::ConversionContext(ModuleOp module)
    : module(module), layout(module), abi(typeConverter, layout) {
  for (Operation &op : *module.getBody()) {
    if (auto function = dyn_cast<cir::FuncOp>(op))
      recordFunction(function);
    else if (auto global = dyn_cast<cir::GlobalOp>(op))
      recordGlobal(global);
  }
  inferUnprototypedDeclarations();
  inferUnprototypedAliases();
  if (auto list = module.lookupSymbol<cir::GlobalOp>(linkerRetainedListName))
    recordRetainedSymbols(list);
}

void ConversionContext::recordGlobal(cir::GlobalOp global) {
  StringRef name = global.getSymName();
  globalTypes[name] = global.getSymType();
  if (std::optional<StringRef> aliasee = global.getAliasee())
    aliasees[name] = *aliasee;
}

void ConversionContext::recordRetainedSymbol(StringRef name) {
  while (retainedSymbols.insert(name).second && aliasees.contains(name))
    name = aliasees.lookup(name);
}

void ConversionContext::recordRetainedSymbols(cir::GlobalOp list) {
  auto symbols = cast<cir::ConstArrayAttr>(*list.getInitialValue());
  for (Attribute symbol : cast<ArrayAttr>(symbols.getElts()))
    recordRetainedSymbol(
        cast<cir::GlobalViewAttr>(symbol).getSymbol().getValue());
}

void ConversionContext::recordFunction(cir::FuncOp function) {
  StringRef name = function.getSymName();
  cir::FuncType type = function.getFunctionType();
  FunctionSymbol &symbol = functions[name];
  symbol.type = type;
  symbol.attributes = {function.getArgAttrsAttr(), function.getResAttrsAttr()};
  symbol.isDefinition = !function.isDeclaration();
  symbol.coreName =
      isParameterlessMain(name, type) ? "__main_void" : name.str();
  sourceNamesByCoreName[symbol.coreName] = name.str();

  if (std::optional<StringRef> aliasee = function.getAliasee())
    aliasees[name] = *aliasee;
  if (std::optional<uint32_t> priority = function.getGlobalCtorPriority())
    constructors.push_back({symbol.coreName, *priority});
  if (std::optional<uint32_t> priority = function.getGlobalDtorPriority())
    destructors.push_back({symbol.coreName, *priority});
}

static bool isUnprototypedDeclaration(cir::FuncOp function) {
  return function.getNoProto() && function.isDeclaration() &&
         function.getFunctionType().isVarArg();
}

/// Returns the name of the function `call` names in the source, although
/// ClangIR may call it through a cast of its address; empty if there is none.
static StringRef getNamedCallee(cir::CallOp call) {
  if (!call.isIndirect())
    return *call.getCallee();
  Value callee = call.getIndirectCall();
  while (auto cast = callee.getDefiningOp<cir::CastOp>())
    callee = cast.getSrc();
  auto address = callee.getDefiningOp<cir::GetGlobalOp>();
  return address ? address.getName() : StringRef();
}

static cir::FuncType getCallSiteType(cir::CallOp call, Type resultType) {
  return cir::FuncType::get(llvm::to_vector(call.getArgOperands().getTypes()),
                            resultType);
}

void ConversionContext::inferUnprototypedDeclarations() {
  llvm::StringSet<> pending;
  for (auto function : module.getOps<cir::FuncOp>()) {
    if (!isUnprototypedDeclaration(function))
      continue;
    pending.insert(function.getSymName());
    cir::FuncType &type = functions[function.getSymName()].type;
    type = cir::FuncType::get({}, type.getReturnType());
  }
  module.walk([&](cir::CallOp call) {
    StringRef name = getNamedCallee(call);
    if (!pending.erase(name))
      return;
    FunctionSymbol &symbol = functions[name];
    symbol.type = getCallSiteType(call, symbol.type.getReturnType());
    symbol.attributes.parameters = call.getArgAttrsAttr();
  });
}

void ConversionContext::inferUnprototypedAliases() {
  for (auto function : module.getOps<cir::FuncOp>()) {
    if (!function.getNoProto() || !function.getAliasee())
      continue;
    StringRef name = function.getSymName();
    StringRef target = findAliasTarget(name).value_or(name);
    if (const FunctionSymbol *aliasee = lookupFunction(target)) {
      functions[name].type = aliasee->type;
      functions[name].attributes = aliasee->attributes;
    }
  }
}

const FunctionSymbol *
ConversionContext::lookupFunction(StringRef sourceName) const {
  auto found = functions.find(sourceName);
  return found == functions.end() ? nullptr : &found->second;
}

const FunctionSymbol *
ConversionContext::lookupFunctionByCoreName(StringRef coreName) const {
  auto found = sourceNamesByCoreName.find(coreName);
  return found == sourceNamesByCoreName.end() ? nullptr
                                              : lookupFunction(found->second);
}

FailureOr<LoweredSignature>
ConversionContext::lowerSignature(const FunctionSymbol &function,
                                  Location loc) const {
  return abi.lowerSignature(function.type, function.attributes, loc);
}

Type ConversionContext::lookupGlobalType(StringRef sourceName) const {
  return globalTypes.lookup(sourceName);
}

std::optional<StringRef>
ConversionContext::findAliasTarget(StringRef sourceName) const {
  llvm::StringSet<> visited;
  StringRef name = sourceName;
  for (auto alias = aliasees.find(name); alias != aliasees.end();
       alias = aliasees.find(name)) {
    if (!visited.insert(name).second)
      return std::nullopt;
    name = alias->second;
  }
  return name;
}

FailureOr<StringRef> ConversionContext::resolveAlias(StringRef sourceName,
                                                     Location loc) const {
  if (std::optional<StringRef> target = findAliasTarget(sourceName))
    return *target;
  return unsupported(loc, "cyclic alias @" + sourceName);
}

FailureOr<Type> ConversionContext::convertType(Type type, Location loc) const {
  if (Type converted = typeConverter.convertType(type))
    return converted;
  return unsupported(loc, "type " + describe(type));
}

void ConversionContext::setSignature(func::FuncOp function,
                                     LoweredSignature signature) {
  signatures[function.getOperation()] = std::move(signature);
}

const LoweredSignature &
ConversionContext::getSignature(func::FuncOp function) const {
  auto found = signatures.find(function.getOperation());
  assert(found != signatures.end() && "function without a recorded signature");
  return found->second;
}

std::string ConversionContext::createConstantName() {
  std::string name;
  do
    name = ("__wami_constant_" + Twine(constantCount++)).str();
  while (functions.count(name) || globalTypes.count(name));
  return name;
}

} // namespace mlir::cirtocore

//===- StaticInitialization.cpp - Constructors, destructors -----*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "StaticInitialization.h"
#include "../ConversionSupport/ConversionUtils.h"
#include "../Diagnostics.h"
#include "WAMI/WAMIDialect.h"
#include "WAMI/WAMIOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/UB/IR/UBOps.h"

#include <map>

namespace mlir::cirtocore {

static constexpr StringLiteral registerExitFunctionName = "__cxa_atexit";
static constexpr StringLiteral dsoHandleName = "__dso_handle";

namespace {

class StaticInitializationLowering {
public:
  explicit StaticInitializationLowering(ConversionContext &context)
      : context(context), symbols(context.getModule()),
        builder(context.getModule().getContext()) {}

  LogicalResult run();

private:
  LogicalResult lowerConstructor(const LifetimeFunction &constructor);
  LogicalResult registerDestructors(uint32_t priority,
                                    ArrayRef<func::FuncOp> destructors);
  FailureOr<func::FuncOp> lookupCallback(const LifetimeFunction &callback);
  func::FuncOp createFunction(StringRef name, TypeRange inputs, Location loc);
  func::FuncOp createExitCallback(ArrayRef<func::FuncOp> destructors);
  LogicalResult declareExitRegistration(Location loc);
  void setInitPriority(func::FuncOp function, uint32_t priority);

  ConversionContext &context;
  SymbolTable symbols;
  OpBuilder builder;
};

} // namespace

FailureOr<func::FuncOp>
StaticInitializationLowering::lookupCallback(const LifetimeFunction &callback) {
  auto function = symbols.lookup<func::FuncOp>(callback.coreName);
  if (function.getNumArguments() != 0)
    return unsupported(function.getLoc(), "constructor or destructor @" +
                                              callback.coreName +
                                              " with parameters");
  return function;
}

/// Leaves the builder at the start of the body of the new function.
func::FuncOp StaticInitializationLowering::createFunction(StringRef name,
                                                          TypeRange inputs,
                                                          Location loc) {
  builder.setInsertionPointToEnd(context.getModule().getBody());
  auto function = func::FuncOp::create(builder, loc, name,
                                       builder.getFunctionType(inputs, {}));
  function.setPrivate();
  symbols.insert(function);
  builder.setInsertionPointToStart(function.addEntryBlock());
  return function;
}

void StaticInitializationLowering::setInitPriority(func::FuncOp function,
                                                   uint32_t priority) {
  function->setAttr(wami::WAMIDialect::getInitPriorityAttrName(),
                    builder.getI32IntegerAttr(priority));
}

LogicalResult StaticInitializationLowering::lowerConstructor(
    const LifetimeFunction &constructor) {
  FailureOr<func::FuncOp> function = lookupCallback(constructor);
  if (failed(function))
    return failure();
  func::FuncOp initializer = *function;
  if (initializer.getNumResults() != 0) {
    Location loc = initializer.getLoc();
    initializer = createFunction("__wami_call_constructor", {}, loc);
    func::CallOp::create(builder, loc, *function);
    func::ReturnOp::create(builder, loc);
  }
  setInitPriority(initializer, constructor.priority);
  return success();
}

func::FuncOp StaticInitializationLowering::createExitCallback(
    ArrayRef<func::FuncOp> destructors) {
  func::FuncOp firstDestructor = destructors.front();
  Location loc = firstDestructor.getLoc();
  func::FuncOp callback =
      createFunction("__wami_call_destructors", {builder.getI32Type()}, loc);
  for (func::FuncOp destructor : llvm::reverse(destructors))
    func::CallOp::create(builder, loc, destructor);
  func::ReturnOp::create(builder, loc);
  return callback;
}

LogicalResult
StaticInitializationLowering::declareExitRegistration(Location loc) {
  builder.setInsertionPointToEnd(context.getModule().getBody());
  Type i32 = builder.getI32Type();
  auto registrationType = builder.getFunctionType({i32, i32, i32}, {i32});
  if (Operation *existing = symbols.lookup(registerExitFunctionName)) {
    auto function = dyn_cast<func::FuncOp>(existing);
    if (!function || function.getFunctionType() != registrationType)
      return unsupported(existing->getLoc(),
                         "redefinition of @" + registerExitFunctionName);
  } else {
    auto declaration = func::FuncOp::create(
        builder, loc, registerExitFunctionName, registrationType);
    declaration.setPrivate();
    symbols.insert(declaration);
  }

  if (Operation *existing = symbols.lookup(dsoHandleName)) {
    if (isa<wami::GlobalOp>(existing))
      return success();
    return unsupported(existing->getLoc(), "redefinition of @" + dsoHandleName);
  }
  symbols.insert(declareExternalData(builder, loc, dsoHandleName,
                                     /*isWeak=*/true, /*isConstant=*/true));
  return success();
}

LogicalResult StaticInitializationLowering::registerDestructors(
    uint32_t priority, ArrayRef<func::FuncOp> destructors) {
  func::FuncOp firstDestructor = destructors.front();
  Location loc = firstDestructor.getLoc();
  if (failed(declareExitRegistration(loc)))
    return failure();
  func::FuncOp callback = createExitCallback(destructors);

  func::FuncOp initializer =
      createFunction("__wami_register_destructors", {}, loc);
  setInitPriority(initializer, priority);
  Value callbackAddress =
      wami::FuncAddressOp::create(builder, loc, callback.getSymName());
  Value argument = createAddressConstant(builder, loc, 0);
  Value dsoHandle = wami::SymbolAddressOp::create(builder, loc, dsoHandleName);
  Value status =
      func::CallOp::create(builder, loc, registerExitFunctionName,
                           TypeRange{builder.getI32Type()},
                           ValueRange{callbackAddress, argument, dsoHandle})
          .getResult(0);
  Value isRegistered = arith::CmpIOp::create(
      builder, loc, arith::CmpIPredicate::eq, status,
      createIntegerConstant(builder, loc, status.getType(), 0));

  Block *registered = initializer.addBlock();
  Block *failed = initializer.addBlock();
  cf::CondBranchOp::create(builder, loc, isRegistered, registered, failed);
  builder.setInsertionPointToEnd(registered);
  func::ReturnOp::create(builder, loc);
  builder.setInsertionPointToEnd(failed);
  wami::TrapOp::create(builder, loc);
  ub::UnreachableOp::create(builder, loc);
  return success();
}

LogicalResult StaticInitializationLowering::run() {
  for (const LifetimeFunction &constructor : context.getConstructors())
    if (failed(lowerConstructor(constructor)))
      return failure();

  std::map<uint32_t, SmallVector<func::FuncOp>> destructorsByPriority;
  for (const LifetimeFunction &destructor : context.getDestructors()) {
    FailureOr<func::FuncOp> function = lookupCallback(destructor);
    if (failed(function))
      return failure();
    destructorsByPriority[destructor.priority].push_back(*function);
  }
  for (const auto &[priority, destructors] : destructorsByPriority)
    if (failed(registerDestructors(priority, destructors)))
      return failure();
  return success();
}

LogicalResult lowerStaticInitialization(ConversionContext &context) {
  return StaticInitializationLowering(context).run();
}

} // namespace mlir::cirtocore

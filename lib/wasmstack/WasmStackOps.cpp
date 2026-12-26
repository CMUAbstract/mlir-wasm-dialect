//===- WasmStackOps.cpp - WasmStack dialect operations ----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "wasmstack/WasmStackOps.h"
#include "wasmstack/WasmStackDialect.h"
#include "wasmstack/WasmStackTypes.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/SymbolTable.h"

using namespace mlir;
using namespace mlir::wasmstack;

#include "wasmstack/WasmStackInterfaces.cpp.inc"

#define GET_OP_CLASSES
#include "wasmstack/WasmStackOps.cpp.inc"

//===----------------------------------------------------------------------===//
// FuncOp
//===----------------------------------------------------------------------===//

ParseResult FuncOp::parse(OpAsmParser &parser, OperationState &result) {
  // Parse: @name : (argTypes) -> (resultTypes) [export("name")] { body }
  StringAttr nameAttr;
  if (parser.parseSymbolName(nameAttr, SymbolTable::getSymbolAttrName(),
                             result.attributes))
    return failure();

  FunctionType fnType;
  if (parser.parseColonType(fnType))
    return failure();

  result.addAttribute(FuncOp::getFuncTypeAttrName(result.name),
                      TypeAttr::get(fnType));

  if (succeeded(parser.parseOptionalKeyword("export"))) {
    StringAttr exportName;
    if (parser.parseLParen() || parser.parseAttribute(exportName) ||
        parser.parseRParen())
      return failure();
    result.addAttribute(getExportNameAttrName(result.name), exportName);
  }

  if (parser.parseOptionalAttrDictWithKeyword(result.attributes))
    return failure();

  auto *body = result.addRegion();
  if (parser.parseRegion(*body))
    return failure();
  if (body->empty())
    body->emplaceBlock();

  return success();
}

void FuncOp::print(OpAsmPrinter &p) {
  p << ' ';
  p.printSymbolName(getSymName());
  p << " : " << getFuncType();

  if (auto exportName = getExportNameAttr())
    p << " export(" << exportName << ")";

  p.printOptionalAttrDictWithKeyword(
      (*this)->getAttrs(),
      {getFuncTypeAttrName(), getSymNameAttrName(), getExportNameAttrName()});

  p << ' ';
  p.printRegion(getBody(), /*printEntryBlockArgs=*/false,
                /*printBlockTerminators=*/true);
}

//===----------------------------------------------------------------------===//
// GlobalOp
//===----------------------------------------------------------------------===//

static bool isWasmValueOrRefType(Type type) {
  return type.isSignlessInteger(32) || type.isSignlessInteger(64) ||
         isa<Float32Type, Float64Type, FuncRefType, ContRefType,
             ContRefNonNullType, ExternRefType>(type);
}

LogicalResult GlobalOp::verify() {
  if (!isWasmValueOrRefType(getType()))
    return emitOpError("global type must be a valid WebAssembly type "
                       "(i32, i64, f32, f64, or reference type), but got ")
           << getType();
  return success();
}

//===----------------------------------------------------------------------===//
// RefNullOp
//===----------------------------------------------------------------------===//

LogicalResult RefNullOp::verify() {
  if (!isa<FuncRefType, ContRefType, ExternRefType>(getType()))
    return emitOpError("ref.null expects nullable reference type, got ")
           << getType();
  return success();
}

//===----------------------------------------------------------------------===//
// TypeContOp
//===----------------------------------------------------------------------===//

LogicalResult TypeContOp::verify() {
  if (!SymbolTable::lookupNearestSymbolFrom<TypeFuncOp>(*this,
                                                        getFuncTypeAttr()))
    return emitOpError("unknown wasmstack.type.func symbol ")
           << getFuncTypeAttr();
  return success();
}

//===----------------------------------------------------------------------===//
// BrOp and BrIfOp
//===----------------------------------------------------------------------===//

/// The label `op` defines as a branch target, if any.
static std::optional<StringRef> getDefinedLabel(Operation *op) {
  if (auto block = dyn_cast<BlockOp>(op))
    return block.getLabel();
  if (auto loop = dyn_cast<LoopOp>(op))
    return loop.getLabel();
  if (auto ifOp = dyn_cast<IfOp>(op))
    return ifOp.getLabel();
  return std::nullopt;
}

static LogicalResult verifyBranchTarget(Operation *op, StringRef targetName) {
  for (Operation *ancestor = op->getParentOp();
       ancestor && !isa<FuncOp>(ancestor); ancestor = ancestor->getParentOp())
    if (getDefinedLabel(ancestor) == targetName)
      return success();

  return op->emitOpError("branch target '")
         << targetName << "' not found in enclosing block/loop/if";
}

LogicalResult BrOp::verify() {
  return verifyBranchTarget(getOperation(), getTargetAttr().getValue());
}

LogicalResult BrIfOp::verify() {
  return verifyBranchTarget(getOperation(), getTargetAttr().getValue());
}

//===----------------------------------------------------------------------===//
// Resume-Like Operations
//===----------------------------------------------------------------------===//

static constexpr StringLiteral contTypeAttrName = "cont_type";
static constexpr StringLiteral handlersAttrName = "handlers";

static ParseResult parseResumeLike(OpAsmParser &parser,
                                   OperationState &result) {
  FlatSymbolRefAttr contType;
  if (parser.parseAttribute(contType))
    return failure();
  result.addAttribute(contTypeAttrName, contType);

  // Parse optional handlers: (tag -> label_or_switch, ...)
  SmallVector<Attribute> handlers;
  if (succeeded(parser.parseOptionalLParen())) {
    do {
      FlatSymbolRefAttr tag;
      if (parser.parseAttribute(tag) || parser.parseArrow())
        return failure();

      if (succeeded(parser.parseOptionalKeyword("switch"))) {
        handlers.push_back(OnSwitchHandlerAttr::get(parser.getContext(), tag));
        continue;
      }

      FlatSymbolRefAttr label;
      if (parser.parseAttribute(label))
        return failure();

      handlers.push_back(
          OnLabelHandlerAttr::get(parser.getContext(), tag, label));
    } while (succeeded(parser.parseOptionalComma()));

    if (parser.parseRParen())
      return failure();
  }
  result.addAttribute(handlersAttrName,
                      ArrayAttr::get(parser.getContext(), handlers));
  return parser.parseOptionalAttrDict(result.attributes);
}

static void printResumeLike(OpAsmPrinter &p, Operation *op,
                            FlatSymbolRefAttr contType, ArrayAttr handlers) {
  p << ' ';
  p.printSymbolName(contType.getValue());

  if (!handlers.empty()) {
    p << " (";
    llvm::interleaveComma(handlers, p, [&](Attribute handler) {
      if (auto onLabel = dyn_cast<OnLabelHandlerAttr>(handler)) {
        p.printSymbolName(onLabel.getTag().getValue());
        p << " -> ";
        p.printSymbolName(onLabel.getLabel().getValue());
        return;
      }
      if (auto onSwitch = dyn_cast<OnSwitchHandlerAttr>(handler)) {
        p.printSymbolName(onSwitch.getTag().getValue());
        p << " -> switch";
        return;
      }

      p.printAttribute(handler);
    });
    p << ")";
  }

  p.printOptionalAttrDict(op->getAttrs(), {contTypeAttrName, handlersAttrName});
}

static LogicalResult verifyResumeHandlers(Operation *op, ArrayAttr handlers) {
  if (!llvm::all_of(handlers, [](Attribute handler) {
        return isa<OnLabelHandlerAttr, OnSwitchHandlerAttr>(handler);
      }))
    return op->emitOpError(
        "handlers must contain #wasmstack.on_label or #wasmstack.on_switch "
        "attributes");
  return success();
}

ParseResult ResumeOp::parse(OpAsmParser &parser, OperationState &result) {
  return parseResumeLike(parser, result);
}

void ResumeOp::print(OpAsmPrinter &p) {
  printResumeLike(p, *this, getContTypeAttr(), getHandlers());
}

LogicalResult ResumeOp::verify() {
  return verifyResumeHandlers(*this, getHandlers());
}

ParseResult ResumeThrowOp::parse(OpAsmParser &parser, OperationState &result) {
  return parseResumeLike(parser, result);
}

void ResumeThrowOp::print(OpAsmPrinter &p) {
  printResumeLike(p, *this, getContTypeAttr(), getHandlers());
}

LogicalResult ResumeThrowOp::verify() {
  return verifyResumeHandlers(*this, getHandlers());
}

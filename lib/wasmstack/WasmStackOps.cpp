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

static void parseOptionalUnitKeyword(OpAsmParser &parser,
                                     OperationState &result, StringRef keyword,
                                     StringAttr attrName) {
  if (succeeded(parser.parseOptionalKeyword(keyword)))
    result.addAttribute(attrName, parser.getBuilder().getUnitAttr());
}

ParseResult FuncOp::parse(OpAsmParser &parser, OperationState &result) {
  // Parse: @name : (argTypes) -> (resultTypes) [local] [weak] [retain]
  //        [export("name")] [init_priority(N)] { body }
  StringAttr nameAttr;
  if (parser.parseSymbolName(nameAttr, SymbolTable::getSymbolAttrName(),
                             result.attributes))
    return failure();

  FunctionType fnType;
  if (parser.parseColonType(fnType))
    return failure();

  result.addAttribute(FuncOp::getFuncTypeAttrName(result.name),
                      TypeAttr::get(fnType));

  parseOptionalUnitKeyword(parser, result, "local",
                           getLocalAttrName(result.name));
  parseOptionalUnitKeyword(parser, result, "weak",
                           getWeakAttrName(result.name));
  parseOptionalUnitKeyword(parser, result, "retain",
                           getRetainAttrName(result.name));

  if (succeeded(parser.parseOptionalKeyword("export"))) {
    StringAttr exportName;
    if (parser.parseLParen() || parser.parseAttribute(exportName) ||
        parser.parseRParen())
      return failure();
    result.addAttribute(getExportNameAttrName(result.name), exportName);
  }

  if (succeeded(parser.parseOptionalKeyword("init_priority"))) {
    int32_t priority;
    if (parser.parseLParen() || parser.parseInteger(priority) ||
        parser.parseRParen())
      return failure();
    result.addAttribute(getInitPriorityAttrName(result.name),
                        parser.getBuilder().getI32IntegerAttr(priority));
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

  if (getLocal())
    p << " local";
  if (getWeak())
    p << " weak";
  if (getRetain())
    p << " retain";
  if (auto exportName = getExportNameAttr())
    p << " export(" << exportName << ")";
  if (IntegerAttr priority = getInitPriorityAttr())
    p << " init_priority(" << priority.getInt() << ")";

  p.printOptionalAttrDictWithKeyword(
      (*this)->getAttrs(),
      {getFuncTypeAttrName(), getSymNameAttrName(), getExportNameAttrName(),
       getLocalAttrName(), getWeakAttrName(), getRetainAttrName(),
       getInitPriorityAttrName()});

  p << ' ';
  p.printRegion(getBody(), /*printEntryBlockArgs=*/false,
                /*printBlockTerminators=*/true);
}

LogicalResult FuncOp::verify() {
  if (getLocal() && getWeak())
    return emitOpError("cannot be both local and weak");
  if (getLocal() && getExportName())
    return emitOpError("a local function cannot be exported");

  if (IntegerAttr priority = getInitPriorityAttr()) {
    if (getFuncType().getNumInputs() != 0 || getFuncType().getNumResults() != 0)
      return emitOpError("an init function must have type () -> ()");
    if (priority.getInt() < 0)
      return emitOpError("init_priority must not be negative");
  }
  return success();
}

static bool isWasmNumberType(Type type) {
  return type.isSignlessInteger(32) || type.isSignlessInteger(64) ||
         isa<Float32Type, Float64Type>(type);
}

static bool isWasmValueOrRefType(Type type) {
  return isWasmNumberType(type) ||
         isa<FuncRefType, ContRefType, ContRefNonNullType, ExternRefType>(type);
}

LogicalResult GlobalImportOp::verify() {
  if (!isWasmNumberType(getType()))
    return emitOpError("imported global type must be i32, i64, f32 or f64, "
                       "but got ")
           << getType();
  return success();
}

LogicalResult GlobalOp::verify() {
  if (!isWasmValueOrRefType(getType()))
    return emitOpError("global type must be a valid WebAssembly type "
                       "(i32, i64, f32, f64, or reference type), but got ")
           << getType();
  return success();
}

LogicalResult DataOp::verify() {
  if (getSizeInBytes() < getData().size())
    return emitOpError("size is smaller than the data");

  FlatSymbolRefAttr base = getBaseGlobalAttr();
  if (!base)
    return success();
  auto global = SymbolTable::lookupNearestSymbolFrom<GlobalOp>(*this, base);
  if (!global || !global.getType().isInteger(32) || global.getIsMutable() ||
      global.getExportName())
    return emitOpError("base ")
           << base << " must be an immutable i32 global that is not exported";
  auto init = global.getInit().getOps<I32ConstOp>();
  if (!llvm::hasSingleElement(global.getInit().getOps()) || init.empty() ||
      (*init.begin()).getValue() != getOffset())
    return emitOpError("base ")
           << base << " must be initialized to the offset of the segment";
  return success();
}

LogicalResult RefNullOp::verify() {
  if (!isa<FuncRefType, ContRefType, ExternRefType>(getType()))
    return emitOpError("ref.null expects nullable reference type, got ")
           << getType();
  return success();
}

LogicalResult TypeContOp::verify() {
  if (!SymbolTable::lookupNearestSymbolFrom<TypeFuncOp>(*this,
                                                        getFuncTypeAttr()))
    return emitOpError("unknown wasmstack.type.func symbol ")
           << getFuncTypeAttr();
  return success();
}

/// The label `op` defines as a branch target, if any.
static std::optional<StringRef> getDefinedLabel(Operation *op) {
  if (auto block = dyn_cast<BlockOp>(op))
    return block.getLabel();
  if (auto loop = dyn_cast<LoopOp>(op))
    return loop.getLabel();
  if (auto ifOp = dyn_cast<IfOp>(op))
    return ifOp.getLabel();
  if (auto tryOp = dyn_cast<TryOp>(op))
    return tryOp.getLabel();
  return std::nullopt;
}

static LogicalResult verifyBranchTarget(Operation *op, StringRef targetName) {
  for (Operation *ancestor = op->getParentOp();
       ancestor && !isa<FuncOp>(ancestor); ancestor = ancestor->getParentOp())
    if (getDefinedLabel(ancestor) == targetName)
      return success();

  return op->emitOpError("branch target '")
         << targetName << "' not found in enclosing block/loop/if/try";
}

static constexpr StringLiteral contTypeAttrName = "cont_type";
static constexpr StringLiteral handlersAttrName = "handlers";

ParseResult ResumeOp::parse(OpAsmParser &parser, OperationState &result) {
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

void ResumeOp::print(OpAsmPrinter &p) {
  ArrayAttr handlers = getHandlers();
  p << ' ';
  p.printSymbolName(getContType());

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

  p.printOptionalAttrDict((*this)->getAttrs(),
                          {contTypeAttrName, handlersAttrName});
}

LogicalResult ResumeOp::verify() {
  if (!llvm::all_of(getHandlers(), [](Attribute handler) {
        return isa<OnLabelHandlerAttr, OnSwitchHandlerAttr>(handler);
      }))
    return emitOpError(
        "handlers must contain #wasmstack.on_label or #wasmstack.on_switch "
        "attributes");
  return success();
}

// Included last: the generated definitions of br/br_if call the static helpers
// above.
#define GET_OP_CLASSES
#include "wasmstack/WasmStackOps.cpp.inc"

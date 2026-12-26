//===- ConversionUtils.cpp - Shared conversion helpers ----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ConversionUtils.h"
#include "../CIRToCoreTypeConverter.h"
#include "../Diagnostics.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

namespace mlir::cirtocore {

Value createIntegerConstant(OpBuilder &builder, Location loc, Type type,
                            uint64_t value) {
  unsigned width = cast<IntegerType>(type).getWidth();
  return arith::ConstantOp::create(
      builder, loc, type,
      builder.getIntegerAttr(type, APInt(width, value, /*isSigned=*/false,
                                         /*implicitTrunc=*/true)));
}

Value createAddressConstant(OpBuilder &builder, Location loc, uint64_t value) {
  return createIntegerConstant(
      builder, loc,
      CIRToCoreTypeConverter::getAddressType(builder.getContext()), value);
}

Value resizeInteger(OpBuilder &builder, Location loc, Value value,
                    unsigned width, bool signExtend) {
  unsigned currentWidth = cast<IntegerType>(value.getType()).getWidth();
  Type type = builder.getIntegerType(width);
  if (currentWidth == width)
    return value;
  if (currentWidth > width)
    return arith::TruncIOp::create(builder, loc, type, value);
  if (signExtend)
    return arith::ExtSIOp::create(builder, loc, type, value);
  return arith::ExtUIOp::create(builder, loc, type, value);
}

Value offsetAddress(OpBuilder &builder, Location loc, Value base,
                    uint64_t offset) {
  if (offset == 0)
    return base;
  return arith::AddIOp::create(builder, loc, base,
                               createAddressConstant(builder, loc, offset));
}

bool isSignedInteger(Type type) {
  auto integer = dyn_cast<cir::IntType>(type);
  return integer && integer.isSigned();
}

bool containsNoCode(StringRef text) {
  while (!(text = text.ltrim()).empty()) {
    if (text.starts_with("#") || text.starts_with("//")) {
      text = text.drop_until([](char c) { return c == '\n' || c == '\r'; });
    } else if (text.consume_front("/*")) {
      size_t end = text.find("*/");
      if (end == StringRef::npos)
        return false;
      text = text.drop_front(end + 2);
    } else {
      return false;
    }
  }
  return true;
}

std::optional<APInt> getConstantInteger(Value value) {
  auto constant = value.getDefiningOp<cir::ConstantOp>();
  if (!constant)
    return std::nullopt;
  auto integer = dyn_cast<cir::IntAttr>(constant.getValue());
  return integer ? std::optional(integer.getValue()) : std::nullopt;
}

FailureOr<SymbolBinding> convertLinkage(cir::GlobalLinkageKind linkage,
                                        Location loc) {
  switch (linkage) {
  case cir::GlobalLinkageKind::ExternalLinkage:
    return SymbolBinding::Global;
  case cir::GlobalLinkageKind::InternalLinkage:
  case cir::GlobalLinkageKind::PrivateLinkage:
    return SymbolBinding::Local;
  case cir::GlobalLinkageKind::LinkOnceAnyLinkage:
  case cir::GlobalLinkageKind::LinkOnceODRLinkage:
  case cir::GlobalLinkageKind::WeakAnyLinkage:
  case cir::GlobalLinkageKind::WeakODRLinkage:
  case cir::GlobalLinkageKind::ExternalWeakLinkage:
  case cir::GlobalLinkageKind::CommonLinkage:
    return SymbolBinding::Weak;
  case cir::GlobalLinkageKind::AvailableExternallyLinkage:
  case cir::GlobalLinkageKind::AppendingLinkage:
    break;
  }
  return unsupported(loc, "linkage '" +
                              cir::stringifyGlobalLinkageKind(linkage) + "'");
}

wami::GlobalOp declareExternalData(OpBuilder &builder, Location loc,
                                   StringRef name, bool isWeak,
                                   bool isConstant) {
  return wami::GlobalOp::create(
      builder, loc, name, builder.getStringAttr("private"), isWeak, isConstant,
      /*retain=*/false, /*external=*/true, /*size=*/IntegerAttr(),
      /*alignment=*/IntegerAttr(), /*section=*/StringAttr(),
      /*initializer=*/StringAttr(), /*relocations=*/ArrayAttr(),
      /*aliasee=*/FlatSymbolRefAttr());
}

} // namespace mlir::cirtocore

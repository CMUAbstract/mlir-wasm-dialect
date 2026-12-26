//===- OverflowChecks.cpp - Overflow checks of wide integers ----*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "OverflowChecks.h"
#include "../CIRToCoreTypeConverter.h"
#include "../ConversionSupport/ConversionUtils.h"

#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/TypeSwitch.h"

namespace mlir::cirtocore {

/// Returns the integer that `value` was widened from without a change of its
/// value, or null.
static Value getWidenedInteger(Value value) {
  auto conversion = value.getDefiningOp<cir::CastOp>();
  if (!conversion || conversion.getKind() != cir::CastKind::integral)
    return Value();
  auto from = dyn_cast<cir::IntType>(conversion.getSrc().getType());
  auto to = cast<cir::IntType>(conversion.getType());
  bool preservesValue = from && from.getWidth() < to.getWidth() &&
                        (from.isUnsigned() || to.isSigned());
  return preservesValue ? conversion.getSrc() : Value();
}

/// Width of the narrowest signed type that is known to hold `value`, whose
/// type is signed.
static unsigned getSignedWidth(Value value) {
  if (std::optional<APInt> constant = getConstantInteger(value))
    return constant->getSignificantBits();
  if (Value source = getWidenedInteger(value)) {
    auto type = cast<cir::IntType>(source.getType());
    return type.getWidth() + type.isUnsigned();
  }
  return cast<cir::IntType>(value.getType()).getWidth();
}

static Value narrow(OpBuilder &builder, Location loc, Value value,
                    cir::IntType type) {
  if (std::optional<APInt> constant = getConstantInteger(value))
    return cir::ConstantOp::create(
        builder, loc,
        cir::IntAttr::get(type, constant->sextOrTrunc(type.getWidth())));
  return cir::CastOp::create(builder, loc, type, cir::CastKind::integral,
                             getWidenedInteger(value));
}

template <typename OverflowOp> static void narrowOperandsOf(OverflowOp op) {
  auto type = cast<cir::IntType>(op.getLhs().getType());
  if (type.getWidth() <= maxIntegerWidth || !type.isSigned())
    return;
  unsigned width =
      std::max(getSignedWidth(op.getLhs()), getSignedWidth(op.getRhs()));
  if (width > maxIntegerWidth)
    return;

  OpBuilder builder(op);
  auto narrowType =
      cir::IntType::get(op.getContext(), width, /*is_signed=*/true);
  for (OpOperand &operand : op->getOpOperands()) {
    Value wide = operand.get();
    operand.set(narrow(builder, op.getLoc(), wide, narrowType));
    if (wide.use_empty())
      wide.getDefiningOp()->erase();
  }
}

namespace {

/// An integer of 256 bits in two's complement, of which all but the low 128
/// are equal: the sum, difference or product of two 128-bit integers.
struct WideInteger {
  Value low;
  /// All ones if the integer is negative, else zero.
  Value sign;
};

/// Computes the exact results of checked operations in 128-bit halves.
class WideArithmetic {
public:
  WideArithmetic(OpBuilder &builder, Location loc)
      : builder(builder), loc(loc),
        halfType(cir::IntType::get(builder.getContext(), maxIntegerWidth,
                                   /*is_signed=*/false)) {}

  /// Splits an operand of a checked operation, which clang may have widened to
  /// a type of more than 128 bits.
  WideInteger split(Value operand);

  template <typename OverflowOp> void expand(OverflowOp op);

private:
  /// The exact result of an operation whose magnitude may need more than 128
  /// bits, which `exceeds` tells.
  struct Result {
    WideInteger value;
    Value exceeds;
  };

  Result compute(cir::AddOverflowOp op, WideInteger lhs, WideInteger rhs);
  Result compute(cir::SubOverflowOp op, WideInteger lhs, WideInteger rhs);
  Result compute(cir::MulOverflowOp op, WideInteger lhs, WideInteger rhs);

  Value constant(const APInt &value) {
    return cir::ConstantOp::create(builder, loc,
                                   cir::IntAttr::get(halfType, value));
  }
  Value zero() { return constant(APInt::getZero(maxIntegerWidth)); }
  Value allOnes() { return constant(APInt::getAllOnes(maxIntegerWidth)); }
  Value add(Value lhs, Value rhs) {
    return cir::AddOp::create(builder, loc, lhs, rhs);
  }
  Value sub(Value lhs, Value rhs) {
    return cir::SubOp::create(builder, loc, lhs, rhs);
  }
  Value bitXor(Value lhs, Value rhs) {
    return cir::XorOp::create(builder, loc, lhs, rhs);
  }
  Value compare(cir::CmpOpKind kind, Value lhs, Value rhs) {
    return cir::CmpOp::create(builder, loc, kind, lhs, rhs);
  }
  Value either(Value lhs, Value rhs) {
    return cir::OrOp::create(builder, loc, lhs, rhs);
  }
  Value select(Value condition, Value whenTrue, Value whenFalse) {
    return cir::SelectOp::create(builder, loc, condition, whenTrue, whenFalse);
  }
  Value cast(cir::CastKind kind, Value value, Type type) {
    return value.getType() == type
               ? value
               : cir::CastOp::create(builder, loc, type, kind, value);
  }

  /// Extends an integer of at most 128 bits.
  WideInteger extend(Value value);
  /// Negates `value` if `sign` is all ones and keeps it if `sign` is zero.
  Value negateIf(Value sign, Value value) {
    return sub(bitXor(value, sign), sign);
  }
  /// Converts the low bits of `value` to the type `type`.
  Value wrap(Value value, Type type);

  OpBuilder &builder;
  Location loc;
  cir::IntType halfType;
};

} // namespace

WideInteger WideArithmetic::extend(Value value) {
  if (isa<cir::BoolType>(value.getType()))
    return {cast(cir::CastKind::bool_to_int, value, halfType), zero()};
  auto type = mlir::cast<cir::IntType>(value.getType());
  Value low = cast(cir::CastKind::integral, value, halfType);
  if (type.isUnsigned())
    return {low, zero()};
  Value typedZero = cir::ConstantOp::create(
      builder, loc, cir::IntAttr::get(type, APInt::getZero(type.getWidth())));
  Value isNegative = compare(cir::CmpOpKind::lt, value, typedZero);
  Value whenNegative = allOnes();
  Value otherwise = zero();
  return {low, select(isNegative, whenNegative, otherwise)};
}

WideInteger WideArithmetic::split(Value operand) {
  if (std::optional<APInt> integer = getConstantInteger(operand)) {
    bool isSigned = isSignedInteger(operand.getType());
    bool isNegative = isSigned && integer->isNegative();
    APInt low = isSigned ? integer->sextOrTrunc(maxIntegerWidth)
                         : integer->zextOrTrunc(maxIntegerWidth);
    return {constant(low), isNegative ? allOnes() : zero()};
  }
  auto conversion = operand.getDefiningOp<cir::CastOp>();
  if (conversion && conversion.getKind() == cir::CastKind::bool_to_int)
    return extend(conversion.getSrc());
  Value source = getWidenedInteger(operand);
  return extend(source ? source : operand);
}

WideArithmetic::Result WideArithmetic::compute(cir::AddOverflowOp op,
                                               WideInteger lhs,
                                               WideInteger rhs) {
  Value low = add(lhs.low, rhs.low);
  Value carries = compare(cir::CmpOpKind::lt, low, lhs.low);
  Value signs = add(lhs.sign, rhs.sign);
  Value carry = cast(cir::CastKind::bool_to_int, carries, halfType);
  return {{low, add(signs, carry)}, Value()};
}

WideArithmetic::Result WideArithmetic::compute(cir::SubOverflowOp op,
                                               WideInteger lhs,
                                               WideInteger rhs) {
  Value low = sub(lhs.low, rhs.low);
  Value borrows = compare(cir::CmpOpKind::lt, lhs.low, rhs.low);
  Value signs = sub(lhs.sign, rhs.sign);
  Value borrow = cast(cir::CastKind::bool_to_int, borrows, halfType);
  return {{low, sub(signs, borrow)}, Value()};
}

WideArithmetic::Result WideArithmetic::compute(cir::MulOverflowOp op,
                                               WideInteger lhs,
                                               WideInteger rhs) {
  Value lhsMagnitude = negateIf(lhs.sign, lhs.low);
  Value rhsMagnitude = negateIf(rhs.sign, rhs.low);
  auto magnitude = cir::MulOverflowOp::create(builder, loc, halfType,
                                              lhsMagnitude, rhsMagnitude);
  Value sign = bitXor(lhs.sign, rhs.sign);
  Value isZero = compare(cir::CmpOpKind::eq, magnitude.getResult(), zero());
  return {{negateIf(sign, magnitude.getResult()), select(isZero, zero(), sign)},
          magnitude.getOverflow()};
}

Value WideArithmetic::wrap(Value value, Type type) {
  if (!isa<cir::BoolType>(type))
    return cast(cir::CastKind::integral, value, type);
  Value one = constant(APInt(maxIntegerWidth, 1));
  Value lowestBit = cir::AndOp::create(builder, loc, value, one);
  return cast(cir::CastKind::int_to_bool, lowestBit, type);
}

/// The wrapped result is right iff converting it back gives the exact one.
template <typename OverflowOp> void WideArithmetic::expand(OverflowOp op) {
  WideInteger lhs = split(op.getLhs());
  WideInteger rhs = split(op.getRhs());
  Result exact = compute(op, lhs, rhs);
  Value result = wrap(exact.value.low, op.getResult().getType());
  WideInteger extended = extend(result);
  Value lowDiffers = compare(cir::CmpOpKind::ne, extended.low, exact.value.low);
  Value signDiffers =
      compare(cir::CmpOpKind::ne, extended.sign, exact.value.sign);
  Value overflow = either(lowDiffers, signDiffers);
  if (exact.exceeds)
    overflow = either(overflow, exact.exceeds);
  op.getResult().replaceAllUsesWith(result);
  op.getOverflow().replaceAllUsesWith(overflow);
}

static unsigned getExactWidth(cir::AddOverflowOp op, unsigned operandWidth) {
  return operandWidth + 1;
}
static unsigned getExactWidth(cir::SubOverflowOp op, unsigned operandWidth) {
  return operandWidth + 1;
}
static unsigned getExactWidth(cir::MulOverflowOp op, unsigned operandWidth) {
  return 2 * operandWidth;
}

/// Whether neither the exact result nor a type for all values of the operand
/// and the result type fits in 128 bits.
template <typename OverflowOp> static bool needsWiderIntegers(OverflowOp op) {
  auto operandType = cast<cir::IntType>(op.getLhs().getType());
  auto resultType = dyn_cast<cir::IntType>(op.getResult().getType());
  unsigned resultWidth = resultType ? resultType.getWidth() : 1;
  bool isResultSigned = resultType && resultType.isSigned();
  bool mixesSigns = operandType.isSigned() != isResultSigned;
  unsigned commonWidth = std::max(
      operandType.getWidth() + (mixesSigns && operandType.isUnsigned()),
      resultWidth + (mixesSigns && !isResultSigned));
  if (commonWidth <= maxIntegerWidth)
    return false;
  return operandType.getWidth() > maxIntegerWidth || operandType.isUnsigned() ||
         getExactWidth(op, operandType.getWidth()) > maxIntegerWidth;
}

template <typename OverflowOp> static void legalize(OverflowOp op) {
  narrowOperandsOf(op);
  if (!needsWiderIntegers(op))
    return;
  llvm::SmallSetVector<Operation *, 2> definitions;
  for (Value operand : {op.getLhs(), op.getRhs()})
    if (Operation *definition = operand.getDefiningOp())
      definitions.insert(definition);
  OpBuilder builder(op);
  WideArithmetic(builder, op.getLoc()).expand(op);
  op.erase();
  for (Operation *definition : definitions)
    if (isOpTriviallyDead(definition))
      definition->erase();
}

void legalizeOverflowChecks(ModuleOp module) {
  module.walk([](Operation *op) {
    llvm::TypeSwitch<Operation *>(op)
        .Case<cir::AddOverflowOp, cir::SubOverflowOp, cir::MulOverflowOp>(
            [](auto overflowOp) { legalize(overflowOp); });
  });
}

} // namespace mlir::cirtocore

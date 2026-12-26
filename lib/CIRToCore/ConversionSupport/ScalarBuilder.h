//===- ScalarBuilder.h - Integer expression builder -------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_CIRTOCORE_CONVERSIONSUPPORT_SCALARBUILDER_H
#define LIB_CIRTOCORE_CONVERSIONSUPPORT_SCALARBUILDER_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"

#include "llvm/Support/MathExtras.h"

namespace mlir::cirtocore {

class ScalarBuilder {
public:
  ScalarBuilder(OpBuilder &builder, Location loc)
      : builder(builder), loc(loc) {}

  static unsigned widthOf(Value value) {
    return cast<IntegerType>(value.getType()).getWidth();
  }

  Value constant(const APInt &value) {
    return arith::ConstantOp::create(
        builder, loc,
        builder.getIntegerAttr(builder.getIntegerType(value.getBitWidth()),
                               value));
  }
  /// A constant of the type of `like`.
  Value constantLike(Value like, uint64_t value) {
    return constant(APInt(widthOf(like), value));
  }
  Value allOnesLike(Value like) {
    return constant(APInt::getAllOnes(widthOf(like)));
  }

  Value add(Value lhs, Value rhs) { return create<arith::AddIOp>(lhs, rhs); }
  Value sub(Value lhs, Value rhs) { return create<arith::SubIOp>(lhs, rhs); }
  Value mul(Value lhs, Value rhs) { return create<arith::MulIOp>(lhs, rhs); }
  Value bitAnd(Value lhs, Value rhs) { return create<arith::AndIOp>(lhs, rhs); }
  Value bitOr(Value lhs, Value rhs) { return create<arith::OrIOp>(lhs, rhs); }
  Value bitXor(Value lhs, Value rhs) { return create<arith::XOrIOp>(lhs, rhs); }
  /// `value` modulo `divisor`, both unsigned.
  Value remainder(Value value, unsigned divisor) {
    if (llvm::isPowerOf2_32(divisor))
      return bitAnd(value, constantLike(value, divisor - 1));
    return create<arith::RemUIOp>(value, constantLike(value, divisor));
  }
  Value bitNot(Value value) { return bitXor(value, allOnesLike(value)); }

  /// Keeps the bits of `value` that are set in `mask`.
  Value mask(Value value, const APInt &mask) {
    return mask.isAllOnes() ? value : bitAnd(value, constant(mask));
  }

  Value shiftLeft(Value value, unsigned amount) {
    return amount == 0 ? value : shiftLeft(value, constantLike(value, amount));
  }
  Value shiftLeft(Value value, Value amount) {
    return create<arith::ShLIOp>(value, amount);
  }
  Value shiftRight(Value value, unsigned amount, bool isSigned) {
    return amount == 0
               ? value
               : shiftRight(value, constantLike(value, amount), isSigned);
  }
  Value shiftRight(Value value, Value amount, bool isSigned) {
    return isSigned ? create<arith::ShRSIOp>(value, amount)
                    : create<arith::ShRUIOp>(value, amount);
  }

  Value compare(arith::CmpIPredicate predicate, Value lhs, Value rhs) {
    return arith::CmpIOp::create(builder, loc, predicate, lhs, rhs);
  }
  Value equal(Value lhs, Value rhs) {
    return compare(arith::CmpIPredicate::eq, lhs, rhs);
  }
  Value notEqual(Value lhs, Value rhs) {
    return compare(arith::CmpIPredicate::ne, lhs, rhs);
  }
  Value unsignedLess(Value lhs, Value rhs) {
    return compare(arith::CmpIPredicate::ult, lhs, rhs);
  }
  Value isZero(Value value) { return equal(value, constantLike(value, 0)); }
  Value isNegative(Value value) {
    return compare(arith::CmpIPredicate::slt, value, constantLike(value, 0));
  }

  Value select(Value condition, Value trueValue, Value falseValue) {
    return arith::SelectOp::create(builder, loc, condition, trueValue,
                                   falseValue);
  }

private:
  template <typename OpT> Value create(Value lhs, Value rhs) {
    return OpT::create(builder, loc, lhs, rhs);
  }

  OpBuilder &builder;
  Location loc;
};

} // namespace mlir::cirtocore

#endif // LIB_CIRTOCORE_CONVERSIONSUPPORT_SCALARBUILDER_H

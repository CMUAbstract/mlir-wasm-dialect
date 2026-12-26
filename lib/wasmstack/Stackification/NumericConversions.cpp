//===- NumericConversions.cpp - Numeric conversion selection ----*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "NumericConversions.h"
#include "WAMI/WAMIOps.h"
#include "wasmstack/WasmStackOps.h"

#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"
#include "llvm/ADT/TypeSwitch.h"

namespace mlir::wasmstack {

using ConversionBuilder = void (*)(OpBuilder &, Location, Type, Type);

template <typename Op>
static void createConversion(OpBuilder &builder, Location loc, Type in,
                             Type out) {
  Op::create(builder, loc, in, out);
}

template <typename F32I32Op, typename F32I64Op, typename F64I32Op,
          typename F64I64Op>
static ConversionBuilder selectIntToFloat(Type in, Type out) {
  if (out.isF32() && in.isInteger(32))
    return createConversion<F32I32Op>;
  if (out.isF32() && in.isInteger(64))
    return createConversion<F32I64Op>;
  if (out.isF64() && in.isInteger(32))
    return createConversion<F64I32Op>;
  if (out.isF64() && in.isInteger(64))
    return createConversion<F64I64Op>;
  return nullptr;
}

template <typename I32F32Op, typename I32F64Op, typename I64F32Op,
          typename I64F64Op>
static ConversionBuilder selectFloatToInt(Type in, Type out) {
  if (out.isInteger(32) && in.isF32())
    return createConversion<I32F32Op>;
  if (out.isInteger(32) && in.isF64())
    return createConversion<I32F64Op>;
  if (out.isInteger(64) && in.isF32())
    return createConversion<I64F32Op>;
  if (out.isInteger(64) && in.isF64())
    return createConversion<I64F64Op>;
  return nullptr;
}

static ConversionBuilder selectReinterpretation(Type in, Type out) {
  if (in.isF32() && out.isInteger(32))
    return createConversion<I32ReinterpretF32Op>;
  if (in.isF64() && out.isInteger(64))
    return createConversion<I64ReinterpretF64Op>;
  if (in.isInteger(32) && out.isF32())
    return createConversion<F32ReinterpretI32Op>;
  if (in.isInteger(64) && out.isF64())
    return createConversion<F64ReinterpretI64Op>;
  return nullptr;
}

static ConversionBuilder selectConversion(Operation *op, Type in, Type out) {
  return llvm::TypeSwitch<Operation *, ConversionBuilder>(op)
      .Case<wasmssa::ConvertSOp>([&](auto) {
        return selectIntToFloat<F32ConvertI32SOp, F32ConvertI64SOp,
                                F64ConvertI32SOp, F64ConvertI64SOp>(in, out);
      })
      .Case<wasmssa::ConvertUOp>([&](auto) {
        return selectIntToFloat<F32ConvertI32UOp, F32ConvertI64UOp,
                                F64ConvertI32UOp, F64ConvertI64UOp>(in, out);
      })
      .Case<wasmssa::TruncSIOp>([&](auto) {
        return selectFloatToInt<I32TruncF32SOp, I32TruncF64SOp, I64TruncF32SOp,
                                I64TruncF64SOp>(in, out);
      })
      .Case<wasmssa::TruncUIOp>([&](auto) {
        return selectFloatToInt<I32TruncF32UOp, I32TruncF64UOp, I64TruncF32UOp,
                                I64TruncF64UOp>(in, out);
      })
      // wami.trunc_s and wami.trunc_u stand for arith.fptosi and arith.fptoui,
      // which have undefined behavior for out-of-range values, so saturating
      // truncation is a valid and safer lowering than trapping.
      .Case<wasmssa::TruncSatSIOp, wami::TruncSOp>([&](auto) {
        return selectFloatToInt<I32TruncSatF32SOp, I32TruncSatF64SOp,
                                I64TruncSatF32SOp, I64TruncSatF64SOp>(in, out);
      })
      .Case<wasmssa::TruncSatUIOp, wami::TruncUOp>([&](auto) {
        return selectFloatToInt<I32TruncSatF32UOp, I32TruncSatF64UOp,
                                I64TruncSatF32UOp, I64TruncSatF64UOp>(in, out);
      })
      .Case<wasmssa::ReinterpretOp>(
          [&](auto) { return selectReinterpretation(in, out); })
      .Default([](Operation *) { return nullptr; });
}

LogicalResult emitIntFloatInstruction(OpBuilder &builder, Operation *op) {
  Type in = op->getOperand(0).getType();
  Type out = op->getResult(0).getType();
  ConversionBuilder create = selectConversion(op, in, out);
  if (!create)
    return failure();
  create(builder, op->getLoc(), in, out);
  return success();
}

LogicalResult emitSignExtendInstruction(OpBuilder &builder, Location loc,
                                        Type type, uint64_t lowBits) {
  if (type.isInteger(32) && lowBits == 8)
    I32Extend8SOp::create(builder, loc);
  else if (type.isInteger(32) && lowBits == 16)
    I32Extend16SOp::create(builder, loc);
  else if (type.isInteger(64) && lowBits == 8)
    I64Extend8SOp::create(builder, loc);
  else if (type.isInteger(64) && lowBits == 16)
    I64Extend16SOp::create(builder, loc);
  else if (type.isInteger(64) && lowBits == 32)
    I64Extend32SOp::create(builder, loc);
  else
    return failure();
  return success();
}

} // namespace mlir::wasmstack

//===- WasmStackNumericOps.td - Numeric ops ----------------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef WASMSTACK_NUMERIC_OPS
#define WASMSTACK_NUMERIC_OPS

include "wasmstack/WasmStackOpBase.td"

def WasmStack_I32ConstOp
    : WasmStack_FixedEffectOp<"i32.const", [], [StackI32]> {
  let summary = "Push i32 constant";
  let arguments = (ins I32Attr:$value);
  let assemblyFormat = "$value attr-dict";
}

def WasmStack_I64ConstOp
    : WasmStack_FixedEffectOp<"i64.const", [], [StackI64]> {
  let summary = "Push i64 constant";
  let arguments = (ins I64Attr:$value);
  let assemblyFormat = "$value attr-dict";
}

def WasmStack_F32ConstOp
    : WasmStack_FixedEffectOp<"f32.const", [], [StackF32]> {
  let summary = "Push f32 constant";
  let arguments = (ins F32Attr:$value);
  let assemblyFormat = "$value attr-dict";
}

def WasmStack_F64ConstOp
    : WasmStack_FixedEffectOp<"f64.const", [], [StackF64]> {
  let summary = "Push f64 constant";
  let arguments = (ins F64Attr:$value);
  let assemblyFormat = "$value attr-dict";
}

def WasmStack_AddOp : WasmStack_BinaryOp<"add"> {
  let summary = "Add two values";
}

def WasmStack_SubOp : WasmStack_BinaryOp<"sub"> {
  let summary = "Subtract two values";
}

def WasmStack_MulOp : WasmStack_BinaryOp<"mul"> {
  let summary = "Multiply two values";
}

def WasmStack_DivSOp : WasmStack_BinaryOp<"div_s"> {
  let summary = "Signed division";
}

def WasmStack_DivUOp : WasmStack_BinaryOp<"div_u"> {
  let summary = "Unsigned division";
}

def WasmStack_RemSOp : WasmStack_BinaryOp<"rem_s"> {
  let summary = "Signed remainder";
}

def WasmStack_RemUOp : WasmStack_BinaryOp<"rem_u"> {
  let summary = "Unsigned remainder";
}

def WasmStack_AndOp : WasmStack_BinaryOp<"and"> {
  let summary = "Bitwise AND";
}

def WasmStack_OrOp : WasmStack_BinaryOp<"or"> {
  let summary = "Bitwise OR";
}

def WasmStack_XorOp : WasmStack_BinaryOp<"xor"> {
  let summary = "Bitwise XOR";
}

def WasmStack_ShlOp : WasmStack_BinaryOp<"shl"> {
  let summary = "Shift left";
}

def WasmStack_ShrSOp : WasmStack_BinaryOp<"shr_s"> {
  let summary = "Signed shift right";
}

def WasmStack_ShrUOp : WasmStack_BinaryOp<"shr_u"> {
  let summary = "Unsigned shift right";
}

def WasmStack_RotlOp : WasmStack_BinaryOp<"rotl"> {
  let summary = "Rotate left";
}

def WasmStack_RotrOp : WasmStack_BinaryOp<"rotr"> {
  let summary = "Rotate right";
}

def WasmStack_ClzOp : WasmStack_UnaryOp<"clz"> {
  let summary = "Count leading zeros";
}

def WasmStack_CtzOp : WasmStack_UnaryOp<"ctz"> {
  let summary = "Count trailing zeros";
}

def WasmStack_PopcntOp : WasmStack_UnaryOp<"popcnt"> {
  let summary = "Population count (number of 1 bits)";
}

def WasmStack_FAbsOp : WasmStack_UnaryOp<"abs"> {
  let summary = "Absolute value (float)";
}

def WasmStack_FNegOp : WasmStack_UnaryOp<"neg"> {
  let summary = "Negate (float)";
}

def WasmStack_FCeilOp : WasmStack_UnaryOp<"ceil"> {
  let summary = "Ceiling (float)";
}

def WasmStack_FFloorOp : WasmStack_UnaryOp<"floor"> {
  let summary = "Floor (float)";
}

def WasmStack_FTruncOp : WasmStack_UnaryOp<"trunc"> {
  let summary = "Truncate towards zero (float)";
}

def WasmStack_FNearestOp : WasmStack_UnaryOp<"nearest"> {
  let summary = "Round to nearest even (float)";
}

def WasmStack_FSqrtOp : WasmStack_UnaryOp<"sqrt"> {
  let summary = "Square root (float)";
}

def WasmStack_FDivOp : WasmStack_BinaryOp<"div"> {
  let summary = "Float division";
}

def WasmStack_FMinOp : WasmStack_BinaryOp<"min"> {
  let summary = "Minimum (float)";
}

def WasmStack_FMaxOp : WasmStack_BinaryOp<"max"> {
  let summary = "Maximum (float)";
}

def WasmStack_FCopysignOp : WasmStack_BinaryOp<"copysign"> {
  let summary = "Copy sign (float)";
}

def WasmStack_EqzOp : WasmStack_TestOp<"eqz"> {
  let summary = "Equal to zero test";
}

def WasmStack_EqOp : WasmStack_CompareOp<"eq"> {
  let summary = "Equal comparison";
}

def WasmStack_NeOp : WasmStack_CompareOp<"ne"> {
  let summary = "Not equal comparison";
}

def WasmStack_LtSOp : WasmStack_CompareOp<"lt_s"> {
  let summary = "Signed less than";
}

def WasmStack_LtUOp : WasmStack_CompareOp<"lt_u"> {
  let summary = "Unsigned less than";
}

def WasmStack_GtSOp : WasmStack_CompareOp<"gt_s"> {
  let summary = "Signed greater than";
}

def WasmStack_GtUOp : WasmStack_CompareOp<"gt_u"> {
  let summary = "Unsigned greater than";
}

def WasmStack_LeSOp : WasmStack_CompareOp<"le_s"> {
  let summary = "Signed less than or equal";
}

def WasmStack_LeUOp : WasmStack_CompareOp<"le_u"> {
  let summary = "Unsigned less than or equal";
}

def WasmStack_GeSOp : WasmStack_CompareOp<"ge_s"> {
  let summary = "Signed greater than or equal";
}

def WasmStack_GeUOp : WasmStack_CompareOp<"ge_u"> {
  let summary = "Unsigned greater than or equal";
}

def WasmStack_FLtOp : WasmStack_CompareOp<"lt"> {
  let summary = "Float less than";
}

def WasmStack_FGtOp : WasmStack_CompareOp<"gt"> {
  let summary = "Float greater than";
}

def WasmStack_FLeOp : WasmStack_CompareOp<"le"> {
  let summary = "Float less than or equal";
}

def WasmStack_FGeOp : WasmStack_CompareOp<"ge"> {
  let summary = "Float greater than or equal";
}

class WasmStack_SignExtendOp<string mnemonic, string stackType>
    : WasmStack_FixedEffectOp<mnemonic, [stackType], [stackType]> {
  let assemblyFormat = "attr-dict";
}

def WasmStack_I32Extend8SOp
    : WasmStack_SignExtendOp<"i32.extend8_s", StackI32> {
  let summary = "Sign-extend the low 8 bits of an i32";
}

def WasmStack_I32Extend16SOp
    : WasmStack_SignExtendOp<"i32.extend16_s", StackI32> {
  let summary = "Sign-extend the low 16 bits of an i32";
}

def WasmStack_I64Extend8SOp
    : WasmStack_SignExtendOp<"i64.extend8_s", StackI64> {
  let summary = "Sign-extend the low 8 bits of an i64";
}

def WasmStack_I64Extend16SOp
    : WasmStack_SignExtendOp<"i64.extend16_s", StackI64> {
  let summary = "Sign-extend the low 16 bits of an i64";
}

def WasmStack_I64Extend32SOp
    : WasmStack_SignExtendOp<"i64.extend32_s", StackI64> {
  let summary = "Sign-extend the low 32 bits of an i64";
}

#endif // WASMSTACK_NUMERIC_OPS

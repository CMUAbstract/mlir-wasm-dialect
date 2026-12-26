//===- WasmStackConversionOps.td - Conversion ops ----------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef WASMSTACK_CONVERSION_OPS
#define WASMSTACK_CONVERSION_OPS

include "wasmstack/WasmStackOpBase.td"

//===----------------------------------------------------------------------===//
// Conversion Operations
//===----------------------------------------------------------------------===//

class WasmStack_ConversionOp<string mnemonic>
    : WasmStack_FixedEffectOp<mnemonic, ["getSrcType()"], ["getDstType()"]> {
  let arguments = (ins TypeAttr:$src_type, TypeAttr:$dst_type);
  let assemblyFormat = "`:` $src_type `->` $dst_type attr-dict";
}

def WasmStack_I32WrapI64Op : WasmStack_ConversionOp<"i32.wrap_i64"> {
  let summary = "Wrap i64 to i32";
}

def WasmStack_I64ExtendI32SOp : WasmStack_ConversionOp<"i64.extend_i32_s"> {
  let summary = "Sign-extend i32 to i64";
}

def WasmStack_I64ExtendI32UOp : WasmStack_ConversionOp<"i64.extend_i32_u"> {
  let summary = "Zero-extend i32 to i64";
}

def WasmStack_I32TruncF32SOp : WasmStack_ConversionOp<"i32.trunc_f32_s"> {
  let summary = "Truncate f32 to signed i32";
}

def WasmStack_I32TruncF32UOp : WasmStack_ConversionOp<"i32.trunc_f32_u"> {
  let summary = "Truncate f32 to unsigned i32";
}

def WasmStack_I32TruncF64SOp : WasmStack_ConversionOp<"i32.trunc_f64_s"> {
  let summary = "Truncate f64 to signed i32";
}

def WasmStack_I32TruncF64UOp : WasmStack_ConversionOp<"i32.trunc_f64_u"> {
  let summary = "Truncate f64 to unsigned i32";
}

def WasmStack_I64TruncF32SOp : WasmStack_ConversionOp<"i64.trunc_f32_s"> {
  let summary = "Truncate f32 to signed i64";
}

def WasmStack_I64TruncF32UOp : WasmStack_ConversionOp<"i64.trunc_f32_u"> {
  let summary = "Truncate f32 to unsigned i64";
}

def WasmStack_I64TruncF64SOp : WasmStack_ConversionOp<"i64.trunc_f64_s"> {
  let summary = "Truncate f64 to signed i64";
}

def WasmStack_I64TruncF64UOp : WasmStack_ConversionOp<"i64.trunc_f64_u"> {
  let summary = "Truncate f64 to unsigned i64";
}

// Saturating (non-trapping) truncation ops
def WasmStack_I32TruncSatF32SOp : WasmStack_ConversionOp<"i32.trunc_sat_f32_s"> {
  let summary = "Saturating truncate f32 to signed i32";
}

def WasmStack_I32TruncSatF32UOp : WasmStack_ConversionOp<"i32.trunc_sat_f32_u"> {
  let summary = "Saturating truncate f32 to unsigned i32";
}

def WasmStack_I32TruncSatF64SOp : WasmStack_ConversionOp<"i32.trunc_sat_f64_s"> {
  let summary = "Saturating truncate f64 to signed i32";
}

def WasmStack_I32TruncSatF64UOp : WasmStack_ConversionOp<"i32.trunc_sat_f64_u"> {
  let summary = "Saturating truncate f64 to unsigned i32";
}

def WasmStack_I64TruncSatF32SOp : WasmStack_ConversionOp<"i64.trunc_sat_f32_s"> {
  let summary = "Saturating truncate f32 to signed i64";
}

def WasmStack_I64TruncSatF32UOp : WasmStack_ConversionOp<"i64.trunc_sat_f32_u"> {
  let summary = "Saturating truncate f32 to unsigned i64";
}

def WasmStack_I64TruncSatF64SOp : WasmStack_ConversionOp<"i64.trunc_sat_f64_s"> {
  let summary = "Saturating truncate f64 to signed i64";
}

def WasmStack_I64TruncSatF64UOp : WasmStack_ConversionOp<"i64.trunc_sat_f64_u"> {
  let summary = "Saturating truncate f64 to unsigned i64";
}

def WasmStack_F32ConvertI32SOp : WasmStack_ConversionOp<"f32.convert_i32_s"> {
  let summary = "Convert signed i32 to f32";
}

def WasmStack_F32ConvertI32UOp : WasmStack_ConversionOp<"f32.convert_i32_u"> {
  let summary = "Convert unsigned i32 to f32";
}

def WasmStack_F32ConvertI64SOp : WasmStack_ConversionOp<"f32.convert_i64_s"> {
  let summary = "Convert signed i64 to f32";
}

def WasmStack_F32ConvertI64UOp : WasmStack_ConversionOp<"f32.convert_i64_u"> {
  let summary = "Convert unsigned i64 to f32";
}

def WasmStack_F64ConvertI32SOp : WasmStack_ConversionOp<"f64.convert_i32_s"> {
  let summary = "Convert signed i32 to f64";
}

def WasmStack_F64ConvertI32UOp : WasmStack_ConversionOp<"f64.convert_i32_u"> {
  let summary = "Convert unsigned i32 to f64";
}

def WasmStack_F64ConvertI64SOp : WasmStack_ConversionOp<"f64.convert_i64_s"> {
  let summary = "Convert signed i64 to f64";
}

def WasmStack_F64ConvertI64UOp : WasmStack_ConversionOp<"f64.convert_i64_u"> {
  let summary = "Convert unsigned i64 to f64";
}

def WasmStack_F32DemoteF64Op : WasmStack_ConversionOp<"f32.demote_f64"> {
  let summary = "Demote f64 to f32";
}

def WasmStack_F64PromoteF32Op : WasmStack_ConversionOp<"f64.promote_f32"> {
  let summary = "Promote f32 to f64";
}

def WasmStack_I32ReinterpretF32Op : WasmStack_ConversionOp<"i32.reinterpret_f32"> {
  let summary = "Reinterpret f32 bits as i32";
}

def WasmStack_I64ReinterpretF64Op : WasmStack_ConversionOp<"i64.reinterpret_f64"> {
  let summary = "Reinterpret f64 bits as i64";
}

def WasmStack_F32ReinterpretI32Op : WasmStack_ConversionOp<"f32.reinterpret_i32"> {
  let summary = "Reinterpret i32 bits as f32";
}

def WasmStack_F64ReinterpretI64Op : WasmStack_ConversionOp<"f64.reinterpret_i64"> {
  let summary = "Reinterpret i64 bits as f64";
}

#endif // WASMSTACK_CONVERSION_OPS

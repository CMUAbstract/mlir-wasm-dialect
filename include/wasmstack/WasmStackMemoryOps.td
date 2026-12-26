//===- WasmStackMemoryOps.td - Linear memory ops -----------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef WASMSTACK_MEMORY_OPS
#define WASMSTACK_MEMORY_OPS

include "wasmstack/WasmStackOpBase.td"

class WasmStack_LoadOp<string mnemonic>
    : WasmStack_FixedEffectOp<mnemonic, [StackI32], [StackT]> {
  let arguments = (ins
    I32Attr:$offset,
    I32Attr:$align,
    TypeAttr:$type
  );
  let assemblyFormat = "`offset` `=` $offset `align` `=` $align `:` $type attr-dict";
}

class WasmStack_StoreOp<string mnemonic>
    : WasmStack_FixedEffectOp<mnemonic, [StackI32, StackT], []> {
  let arguments = (ins
    I32Attr:$offset,
    I32Attr:$align,
    TypeAttr:$type
  );
  let assemblyFormat = "`offset` `=` $offset `align` `=` $align `:` $type attr-dict";
}

def WasmStack_I32LoadOp : WasmStack_LoadOp<"i32.load"> {
  let summary = "Load i32 from memory";
}

def WasmStack_I64LoadOp : WasmStack_LoadOp<"i64.load"> {
  let summary = "Load i64 from memory";
}

def WasmStack_F32LoadOp : WasmStack_LoadOp<"f32.load"> {
  let summary = "Load f32 from memory";
}

def WasmStack_F64LoadOp : WasmStack_LoadOp<"f64.load"> {
  let summary = "Load f64 from memory";
}

def WasmStack_I32Load8SOp : WasmStack_LoadOp<"i32.load8_s"> {
  let summary = "Load i8 and sign-extend to i32";
}

def WasmStack_I32Load8UOp : WasmStack_LoadOp<"i32.load8_u"> {
  let summary = "Load i8 and zero-extend to i32";
}

def WasmStack_I32Load16SOp : WasmStack_LoadOp<"i32.load16_s"> {
  let summary = "Load i16 and sign-extend to i32";
}

def WasmStack_I32Load16UOp : WasmStack_LoadOp<"i32.load16_u"> {
  let summary = "Load i16 and zero-extend to i32";
}

def WasmStack_I64Load8SOp : WasmStack_LoadOp<"i64.load8_s"> {
  let summary = "Load i8 and sign-extend to i64";
}

def WasmStack_I64Load8UOp : WasmStack_LoadOp<"i64.load8_u"> {
  let summary = "Load i8 and zero-extend to i64";
}

def WasmStack_I64Load16SOp : WasmStack_LoadOp<"i64.load16_s"> {
  let summary = "Load i16 and sign-extend to i64";
}

def WasmStack_I64Load16UOp : WasmStack_LoadOp<"i64.load16_u"> {
  let summary = "Load i16 and zero-extend to i64";
}

def WasmStack_I64Load32SOp : WasmStack_LoadOp<"i64.load32_s"> {
  let summary = "Load i32 and sign-extend to i64";
}

def WasmStack_I64Load32UOp : WasmStack_LoadOp<"i64.load32_u"> {
  let summary = "Load i32 and zero-extend to i64";
}

def WasmStack_I32StoreOp : WasmStack_StoreOp<"i32.store"> {
  let summary = "Store i32 to memory";
}

def WasmStack_I64StoreOp : WasmStack_StoreOp<"i64.store"> {
  let summary = "Store i64 to memory";
}

def WasmStack_F32StoreOp : WasmStack_StoreOp<"f32.store"> {
  let summary = "Store f32 to memory";
}

def WasmStack_F64StoreOp : WasmStack_StoreOp<"f64.store"> {
  let summary = "Store f64 to memory";
}

def WasmStack_I32Store8Op : WasmStack_StoreOp<"i32.store8"> {
  let summary = "Wrap i32 to i8 and store";
}

def WasmStack_I32Store16Op : WasmStack_StoreOp<"i32.store16"> {
  let summary = "Wrap i32 to i16 and store";
}

def WasmStack_I64Store8Op : WasmStack_StoreOp<"i64.store8"> {
  let summary = "Wrap i64 to i8 and store";
}

def WasmStack_I64Store16Op : WasmStack_StoreOp<"i64.store16"> {
  let summary = "Wrap i64 to i16 and store";
}

def WasmStack_I64Store32Op : WasmStack_StoreOp<"i64.store32"> {
  let summary = "Wrap i64 to i32 and store";
}

def WasmStack_MemorySizeOp
    : WasmStack_FixedEffectOp<"memory.size", [], [StackI32]> {
  let summary = "Get current memory size in pages";
  let assemblyFormat = "attr-dict";
}

def WasmStack_MemoryGrowOp
    : WasmStack_FixedEffectOp<"memory.grow", [StackI32], [StackI32]> {
  let summary = "Grow memory by specified pages";
  let description = [{
    Grows the memory by the specified number of pages (popped from stack).
    Returns the previous size in pages, or -1 on failure.
  }];
  let assemblyFormat = "attr-dict";
}

class WasmStack_BulkMemoryOp<string mnemonic>
    : WasmStack_FixedEffectOp<mnemonic, [StackI32, StackI32, StackI32], []> {
  let assemblyFormat = "attr-dict";
}

def WasmStack_MemoryCopyOp : WasmStack_BulkMemoryOp<"memory.copy"> {
  let summary = "Copy a possibly overlapping memory range";
  let description = [{
    Pops the byte count, the source address and the destination address.
  }];
}

def WasmStack_MemoryFillOp : WasmStack_BulkMemoryOp<"memory.fill"> {
  let summary = "Fill a memory range with a byte";
  let description = [{
    Pops the byte count, the fill value and the destination address.
  }];
}

#endif // WASMSTACK_MEMORY_OPS

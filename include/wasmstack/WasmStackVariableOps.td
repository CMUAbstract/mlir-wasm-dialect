//===- WasmStackVariableOps.td - Local and global ops ------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef WASMSTACK_VARIABLE_OPS
#define WASMSTACK_VARIABLE_OPS

include "wasmstack/WasmStackOpBase.td"

//===----------------------------------------------------------------------===//
// Local Variable Operations
//===----------------------------------------------------------------------===//

def WasmStack_LocalOp : WasmStack_Op<"local"> {
  let summary = "Local variable declaration";
  let description = [{
    Declares a local variable within a function. Local indices are assigned
    after function parameters.
  }];

  let arguments = (ins
    I32Attr:$index,
    TypeAttr:$type
  );

  let assemblyFormat = "$index `:` $type attr-dict";
}

def WasmStack_LocalGetOp : WasmStack_FixedEffectOp<"local.get", [], [StackT]> {
  let summary = "Get local variable value";
  let description = [{
    Pushes the value of the local variable at the given index onto the stack.
  }];

  let arguments = (ins I32Attr:$index, TypeAttr:$type);
  let assemblyFormat = "$index `:` $type attr-dict";
}

def WasmStack_LocalSetOp : WasmStack_FixedEffectOp<"local.set", [StackT], []> {
  let summary = "Set local variable value";
  let description = [{
    Pops a value from the stack and stores it in the local variable at the
    given index.
  }];

  let arguments = (ins I32Attr:$index, TypeAttr:$type);
  let assemblyFormat = "$index `:` $type attr-dict";
}

def WasmStack_LocalTeeOp
    : WasmStack_FixedEffectOp<"local.tee", [StackT], [StackT]> {
  let summary = "Set local and return value";
  let description = [{
    Pops a value, stores it in the local variable, and pushes it back.
    Equivalent to local.set + local.get but more efficient.
  }];

  let arguments = (ins I32Attr:$index, TypeAttr:$type);
  let assemblyFormat = "$index `:` $type attr-dict";
}

def WasmStack_GlobalGetOp
    : WasmStack_FixedEffectOp<"global.get", [], [StackT]> {
  let summary = "Get global variable value";
  let arguments = (ins FlatSymbolRefAttr:$global, TypeAttr:$type);
  let assemblyFormat = "$global `:` $type attr-dict";
}

def WasmStack_GlobalSetOp
    : WasmStack_FixedEffectOp<"global.set", [StackT], []> {
  let summary = "Set global variable value";
  let arguments = (ins FlatSymbolRefAttr:$global, TypeAttr:$type);
  let assemblyFormat = "$global `:` $type attr-dict";
}

#endif // WASMSTACK_VARIABLE_OPS

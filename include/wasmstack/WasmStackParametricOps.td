//===- WasmStackParametricOps.td - Drop and select ---------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef WASMSTACK_PARAMETRIC_OPS
#define WASMSTACK_PARAMETRIC_OPS

include "wasmstack/WasmStackOpBase.td"

//===----------------------------------------------------------------------===//
// Stack Manipulation Operations
//===----------------------------------------------------------------------===//

def WasmStack_DropOp : WasmStack_TypedOp<"drop", [StackT], []> {
  let summary = "Drop top value from stack";
}

def WasmStack_SelectOp
    : WasmStack_TypedOp<"select", [StackT, StackT, StackI32], [StackT]> {
  let summary = "Select one of two values based on condition";
  let description = [{
    Pops condition (i32), then two values of the same type.
    If condition is non-zero, pushes the first value; otherwise the second.
  }];
}

#endif // WASMSTACK_PARAMETRIC_OPS

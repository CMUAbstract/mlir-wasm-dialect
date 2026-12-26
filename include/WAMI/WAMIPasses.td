//===- WAMIPasses.td - WAMI dialect passes -------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines passes for the WAMI dialect and conversion passes
// to the upstream WasmSSA dialect.
//
//===----------------------------------------------------------------------===//

#ifndef WAMI_PASSES
#define WAMI_PASSES

include "mlir/Pass/PassBase.td"

def WAMIConvertArith : Pass<"wami-convert-arith", "ModuleOp"> {
  let summary = "Convert Arith dialect to WasmSSA dialect";
  let description = [{
    This pass converts operations from the MLIR Arith dialect to the
    upstream WasmSSA dialect. This is the first step in the WAMI
    compilation pipeline for targeting WebAssembly.

    `i1` values are held as 0 or 1 in an `i32`. `arith.remf` becomes a call to
    the C library function `fmod`/`fmodf`, and `ub.poison` becomes a zero
    constant.
  }];
  let dependentDialects = [
    "wasmssa::WasmSSADialect",
    "arith::ArithDialect",
    "func::FuncDialect",
    "wami::WAMIDialect"
  ];
}

def WAMIConvertMath : Pass<"wami-convert-math", "ModuleOp"> {
  let summary = "Convert Math dialect to WasmSSA dialect";
  let description = [{
    This pass converts operations from the MLIR Math dialect on `f32`/`f64`
    and `i32`/`i64` to the upstream WasmSSA dialect:
    - `sqrt`, `absf`, `ceil`, `floor`, `trunc`, `roundeven`, `copysign`,
      `ctlz`, `cttz`, `ctpop` map to the WebAssembly instruction of the same
      meaning.
    - `absi`, `isnan`, `isinf`, `isfinite` expand to a few instructions.

    Any other math operation is rejected. wami-lower-libm-math replaces those
    that the C library implements.
  }];
  let dependentDialects = [
    "wasmssa::WasmSSADialect",
    "wami::WAMIDialect",
    "math::MathDialect"
  ];
}

def WAMIConvertFunc : Pass<"wami-convert-func", "ModuleOp"> {
  let summary = "Convert Func dialect to WasmSSA dialect";
  let description = [{
    This pass converts operations from the MLIR Func dialect to the
    upstream WasmSSA dialect. It handles function definitions, calls,
    and returns. A function without a body becomes a function import that a
    linker resolves in a relocatable object. A function-terminating
    `ub.unreachable` becomes `wami.trap` followed by a return that is never
    executed.
  }];
  let dependentDialects = [
    "wasmssa::WasmSSADialect",
    "wami::WAMIDialect",
    "func::FuncDialect"
  ];
}

def WAMIConvertScf : Pass<"wami-convert-scf", "ModuleOp"> {
  let summary = "Convert SCF dialect to WasmSSA dialect";
  let description = [{
    This pass converts operations from the MLIR SCF (Structured Control Flow)
    dialect to the upstream WasmSSA dialect. It handles if, for, while
    and single-block execute_region using direct structured control flow
    mapping without a relooper algorithm. scf-index-switch-to-if has to lower
    index_switch before.
  }];
  let dependentDialects = [
    "wasmssa::WasmSSADialect",
    "arith::ArithDialect",
    "scf::SCFDialect"
  ];
}

def WAMIConvertMemref : Pass<"wami-convert-memref", "ModuleOp"> {
  let summary = "Convert MemRef dialect to WasmSSA/WAMI dialects";
  let description = [{
    This pass converts operations from the MLIR MemRef dialect to the
    upstream WasmSSA dialect and WAMI dialect. It handles:
    - Global memory declarations (memref.global -> wami.data + wasmssa.global)
    - Memory loads (memref.load -> wami.load)
    - Memory stores (memref.store -> wami.store)
    - Dynamic allocation (memref.alloc -> malloc call)
    - Deallocation (memref.dealloc -> free call)

    Memory addressing is computed explicitly using WebAssembly's linear
    memory model with 32-bit addresses starting at offset 1024.
  }];
  let dependentDialects = [
    "wasmssa::WasmSSADialect",
    "wami::WAMIDialect",
    "memref::MemRefDialect"
  ];
}

def WAMIConvertAll : Pass<"wami-convert-all", "ModuleOp"> {
  let summary = "Convert all supported dialects to WasmSSA/WAMI";
  let description = [{
    Unified pass that converts arith, math, func, scf, and memref dialects to
    WasmSSA and WAMI dialects in a single conversion. This handles cases
    where operations from different dialects are interleaved (e.g., scf.for
    with memref.load inside the loop body).

    Using separate passes can cause issues when operations depend on each
    other across dialect boundaries. This unified pass ensures all patterns
    are available during a single conversion, allowing MLIR's inside-out
    region traversal to convert operations in the correct order.
  }];
  let dependentDialects = [
    "wasmssa::WasmSSADialect",
    "wami::WAMIDialect",
    "arith::ArithDialect",
    "math::MathDialect",
    "func::FuncDialect",
    "scf::SCFDialect",
    "memref::MemRefDialect"
  ];
}

def WAMILowerFrame : Pass<"wami-lower-frame", "func::FuncOp"> {
  let summary = "Lower WAMI stack allocations to stack pointer arithmetic";
  let description = [{
    Gives every function that contains `wami.alloca` or `wami.dynamic_alloca`
    a stack frame on the linear-memory stack and rewrites both ops into
    arithmetic on the stack pointer, which is only accessed through
    `wami.stack_save` and `wami.stack_restore`. The pass runs on the IR that
    still uses `func`, `arith` and `scf` (or `cf`), before `wami-convert-*`.
    Functions without stack allocations are left untouched.

    The stack grows towards lower addresses and the stack pointer is 16-byte
    aligned at every call, as required by the WebAssembly C ABI.

    ```
    higher addresses
      caller stack pointer -> +--------------------------------+
                              | padding up to the frame size   |
                              | slot n-1                       |
                              | ...                            |
                              | slot 1                         |
      frame base           -> | slot 0                         |
                              +--------------------------------+
                              | dynamic allocations, newest    |
      stack pointer        -> | at the lowest address          |
    lower addresses           +--------------------------------+
    ```

    * All `wami.alloca` ops of a function, wherever they are nested, share one
      frame. Slots are laid out in the order the ops appear, each at the next
      offset from the frame base that satisfies its alignment. The frame size
      is rounded up to a multiple of 16.
    * Prologue, at the start of the entry block:
      `caller_sp = wami.stack_save`, `frame_base = caller_sp - frame_size`,
      `wami.stack_restore frame_base`. When a slot is aligned to more than 16
      bytes the frame size is rounded up to that alignment and the frame base
      is additionally rounded down to it.
    * Every `wami.alloca` becomes `frame_base + offset`.
    * `wami.dynamic_alloca %n` becomes
      `sp = wami.stack_save`, `address = sp - round_up(%n, 16)` (rounded down
      to the requested alignment when it exceeds 16),
      `wami.stack_restore address`.
    * `wami.stack_restore caller_sp` is inserted before every `func.return`,
      which releases the frame and all dynamic allocations. Paths that end in
      `ub.unreachable` never return and get no epilogue.

    Example:
    ```mlir
    func.func @f() -> i32 {
      %slot = wami.alloca size 4 align 4 : i32
      %value = wami.load %slot : i32
      return %value : i32
    }
    ```
    becomes
    ```mlir
    func.func @f() -> i32 {
      %caller_sp = wami.stack_save : i32
      %frame_size = arith.constant 16 : i32
      %frame_base = arith.subi %caller_sp, %frame_size : i32
      wami.stack_restore %frame_base
      %value = wami.load %frame_base : i32
      wami.stack_restore %caller_sp
      return %value : i32
    }
    ```
  }];
  let dependentDialects = [
    "arith::ArithDialect",
    "wami::WAMIDialect"
  ];
}

def WAMILowerLibmMath : Pass<"wami-lower-libm-math", "ModuleOp"> {
  let summary = "Lower math operations without an instruction to libm calls";
  let description = [{
    Replaces `fma`, `round`, `powf`, `atan2` and the exponential, logarithmic,
    trigonometric and hyperbolic functions of the math dialect on `f32` and
    `f64` by calls to the C library function of the same name (`fmaf`/`fma`,
    ...), which is declared when the module does not declare it yet. The
    result needs a C library at link time. The pass runs before
    `wami-convert-*`, which reject these operations.
  }];
  let dependentDialects = [
    "func::FuncDialect"
  ];
}

#endif // WAMI_PASSES

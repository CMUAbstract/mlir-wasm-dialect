//===- CoroPasses.td - Coro passes -------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines passes for the coroutine intrinsic ABI.
//
//===----------------------------------------------------------------------===//

#ifndef CORO_PASSES
#define CORO_PASSES

include "mlir/Pass/PassBase.td"

def CoroVerifyIntrinsics : Pass<"coro-verify-intrinsics", "ModuleOp"> {
  let summary = "Verify canonical coro.* intrinsic ABI usage";
  let description = [{
    Validates source-level coro intrinsic calls:
    - coro.spawn.<kind>
    - coro.resume.<kind>
    - coro.yield.<tag>
    - coro.is_done.<kind>
    - coro.cancel.<kind>

    It enforces naming conventions, basic signature shape, and consistency
    between spawn/resume calls and their corresponding implementation function
    symbol @coro.impl.<kind>.
  }];
  let dependentDialects = [
    "func::FuncDialect",
    "arith::ArithDialect"
  ];
}

def CoroNormalize : Pass<"coro-normalize", "ModuleOp"> {
  let summary = "Normalize canonical coro intrinsic declarations";
  let description = [{
    Lightweight normalization for the coro intrinsic ABI.
    This pass currently enforces declaration-only intrinsic symbols and
    canonical private visibility for declarations.
  }];
  let dependentDialects = [
    "func::FuncDialect"
  ];
}

def CoroToWAMI : Pass<"coro-to-wami", "ModuleOp"> {
  let summary = "Lower coro intrinsic calls to WAMI stack-switching ops";
  let description = [{
    Lowers wasmssa.call sites of coro.spawn/resume/yield/is_done/cancel to
    explicit WAMI continuation and suspension operations.

    The lowering uses stable i64 runtime handles and module-level mutable
    runtime slots (continuation + state), one per coro.spawn call site, so
    resume can continue from a paused continuation rather than rematerializing
    a fresh one.

    A call site that spawns again returns the same handle and replaces its
    previous coroutine, even a suspended one. Programs that keep several
    coroutines alive at once must spawn each of them from its own call site.

    Resuming a finished coroutine, one that returned or was canceled, traps.
    Resuming or canceling a running coroutine, one whose resume is in progress,
    traps, and is_done on it returns false.
    Resume, is_done and cancel trap if no spawn of the kind has returned the
    handle.
  }];
  let dependentDialects = [
    "wasmssa::WasmSSADialect",
    "wami::WAMIDialect"
  ];
}

def CoroToLLVM : Pass<"coro-to-llvm", "ModuleOp"> {
  let summary = "Lower coro intrinsics to LLVM coroutine runtime/helpers";
  let description = [{
    Expects LLVM dialect input (typically after convert-func/cf/scf/arith-to-LLVM)
    and lowers coro intrinsics to per-kind LLVM runtime helpers with:
    - opaque pointer handle encoded as i64
    - persistent per-instance runtime object state
    - coroutine suspend/resume via llvm.coro.* intrinsics
    - trap paths in resume, is_done and cancel for an invalid handle, one that
      is null or does not point to a runtime object of the kind

    Resuming a finished coroutine, one that returned or was canceled, traps.
    Resuming or canceling a running coroutine, one whose resume is in progress,
    traps, and is_done on it returns false.
  }];
  let dependentDialects = [
    "LLVM::LLVMDialect"
  ];
}

#endif // CORO_PASSES

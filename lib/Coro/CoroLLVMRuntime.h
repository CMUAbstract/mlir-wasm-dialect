//===- CoroLLVMRuntime.h - Coro runtime for LLVM coroutines -----*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the runtime support that coro-to-llvm emits next to the
// rewritten coroutine implementations: the runtime object every coroutine
// handle points to, and the helper functions that implement the intrinsics.
//
//===----------------------------------------------------------------------===//

#ifndef LIB_CORO_COROLLVMRUNTIME_H
#define LIB_CORO_COROLLVMRUNTIME_H

#include "CoroIntrinsics.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"

namespace mlir::coro {

struct CoroLLVMRuntimeDecls {
  LLVM::LLVMFuncOp mallocFn;
  LLVM::LLVMFuncOp freeFn;
  LLVM::LLVMFuncOp trapFn;
  LLVM::LLVMFuncOp coroSizeFn;
  LLVM::LLVMFuncOp coroResumeFn;
  LLVM::LLVMFuncOp coroDestroyFn;
};

/// Field indices of a coroutine's runtime object:
/// {magic: i64, done: i1, running: i1, frame: ptr, spawn args...,
/// resume args..., payloads...}. `running` is set while a resume is in
/// progress.
enum RuntimeField : unsigned {
  MagicField,
  DoneField,
  RunningField,
  FrameField,
  SpawnArgsBase
};

struct CoroLLVMKindInfo {
  StringRef kind;
  LLVM::LLVMFuncOp spawnDecl;
  LLVM::LLVMFuncOp resumeDecl;
  LLVM::LLVMFuncOp isDoneDecl;
  LLVM::LLVMFuncOp cancelDecl;
  LLVM::LLVMFuncOp yieldDecl;
  LLVM::LLVMFuncOp implFunc;

  SmallVector<Type> spawnArgTypes;
  SmallVector<Type> resumeArgTypes;
  SmallVector<Type> payloadTypes;
  Type implPayloadPackedType;
  Type yieldResumePackedType;

  LLVM::LLVMStructType runtimeType;
  unsigned resumeArgsBase = SpawnArgsBase;
  unsigned payloadsBase = SpawnArgsBase;
  uint64_t magic = 0;

  /// Returns the symbol of the helper implementing `coro.<op>.<kind>`.
  std::string getHelperSymbol(CoroIntrinsicOp op) const {
    return ("coro.rt.llvm." + getCoroIntrinsicOpName(op) + "." + kind).str();
  }
};

Value createLLVMConstI1(OpBuilder &b, Location loc, bool value);
Value createLLVMConstI32(OpBuilder &b, Location loc, int32_t value);
Value createLLVMNullPtr(OpBuilder &b, Location loc);

/// Accesses the fields of the runtime object of `info`'s kind behind `ptr`.
struct RuntimeObjectRef {
  Value ptr;
  const CoroLLVMKindInfo &info;

  Value createFieldPtr(OpBuilder &b, Location loc, unsigned field) const {
    return LLVM::GEPOp::create(
        b, loc, LLVM::LLVMPointerType::get(b.getContext()), info.runtimeType,
        ptr, ArrayRef<LLVM::GEPArg>{0, static_cast<int32_t>(field)});
  }

  Value load(OpBuilder &b, Location loc, unsigned field) const {
    return LLVM::LoadOp::create(b, loc, info.runtimeType.getBody()[field],
                                createFieldPtr(b, loc, field));
  }

  void store(OpBuilder &b, Location loc, unsigned field, Value value) const {
    LLVM::StoreOp::create(b, loc, value, createFieldPtr(b, loc, field));
  }

  SmallVector<Value> loadFields(OpBuilder &b, Location loc, unsigned base,
                                unsigned count) const {
    SmallVector<Value> values;
    for (unsigned field : llvm::seq(base, base + count))
      values.push_back(load(b, loc, field));
    return values;
  }

  void storeFields(OpBuilder &b, Location loc, unsigned base,
                   ValueRange values) const {
    for (auto [idx, value] : llvm::enumerate(values))
      store(b, loc, base + idx, value);
  }

  void storeDone(OpBuilder &b, Location loc, bool done) const {
    store(b, loc, DoneField, createLLVMConstI1(b, loc, done));
  }

  void storeRunning(OpBuilder &b, Location loc, bool running) const {
    store(b, loc, RunningField, createLLVMConstI1(b, loc, running));
  }

  void clearFrame(OpBuilder &b, Location loc) const {
    store(b, loc, FrameField, createLLVMNullPtr(b, loc));
  }
};

/// Returns the single LLVM type that carries `values` across a call: void, the
/// value type itself, or a literal struct.
Type getPackedLLVMTypeForValues(MLIRContext *ctx, ArrayRef<Type> values);
Value packLLVMValues(OpBuilder &b, Location loc, Type packedType,
                     ArrayRef<Value> values);
SmallVector<Value> unpackLLVMValues(OpBuilder &b, Location loc, Value packed,
                                    ArrayRef<Type> unpackedTypes);

/// Ensures the allocator, llvm.trap and llvm.coro.* functions the runtime
/// calls.
FailureOr<CoroLLVMRuntimeDecls>
ensureCoroLLVMRuntimeDecls(ModuleOp module, OpBuilder &moduleBuilder);

void appendTrapBlock(Block *trapBlock, const CoroLLVMRuntimeDecls &decls,
                     Location loc);

/// Ensures the `coro.rt.llvm.<intrinsic>.<kind>` helper of every intrinsic
/// declared for the kind and builds the bodies of those not yet defined.
LogicalResult buildKindHelpers(ModuleOp module, const CoroLLVMKindInfo &info,
                               const CoroLLVMRuntimeDecls &decls,
                               OpBuilder &moduleBuilder);

} // namespace mlir::coro

#endif // LIB_CORO_COROLLVMRUNTIME_H

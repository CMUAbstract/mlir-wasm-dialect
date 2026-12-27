//===- WasmStackPasses.cpp - WasmStack dialect passes -----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "wasmstack/WasmStackPasses.h"
#include "Stackification/LocalAllocator.h"
#include "Stackification/LoweringUtils.h"
#include "Stackification/StackificationPlan.h"
#include "Stackification/TreeWalker.h"
#include "Stackification/WasmStackEmitter.h"
#include "WAMI/WAMIOps.h"
#include "wasmstack/WasmStackDialect.h"
#include "wasmstack/WasmStackOps.h"

#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FormatVariadic.h"

#define DEBUG_TYPE "convert-to-wasmstack"

namespace mlir::wasmstack {

#define GEN_PASS_DEF_CONVERTTOWASMSTACK
#include "wasmstack/WasmStackPasses.h.inc"

/// Stackifies `funcOp` in place and records in `plan` which values need
/// locals.
static LogicalResult analyzeStackification(wasmssa::FuncOp funcOp,
                                           StackificationPlan &plan) {
  stackifyRegion(funcOp.getBody(), plan);

  // Block arguments arrive on the stack in a position that code motion does
  // not control, so all of them are conservatively stored in locals.
  funcOp->walk<WalkOrder::PreOrder>([&](Block *block) {
    for (BlockArgument arg : block->getArguments())
      plan.requireLocal(arg);
  });

  // The emitter pushes these operands with local.get in a fixed order
  // (args..., cont), whatever order their producers were emitted in.
  funcOp.walk([&](Operation *op) {
    if (isa<wami::ContBindOp, wami::ResumeOp>(op))
      for (Value operand : op->getOperands())
        plan.requireLocal(operand);
  });

  bool policyError = false;
  auto requireLocalBacked = [&](Operation *op, ValueRange values,
                                const Twine &what) {
    if (llvm::all_of(values, [&](Value v) { return plan.isLocal(v); }))
      return true;
    op->emitError(what + " must be local-backed after stackification analysis");
    policyError = true;
    return false;
  };
  funcOp.walk([&](wasmssa::BlockReturnOp blockReturnOp) {
    requireLocalBacked(blockReturnOp, blockReturnOp.getInputs(),
                       "block_return operand");
  });
  if (policyError)
    return failure();

  funcOp.walk([&](wasmssa::BranchIfOp branchIfOp) {
    if (requireLocalBacked(branchIfOp, branchIfOp.getCondition(),
                           "branch_if condition"))
      requireLocalBacked(branchIfOp, branchIfOp.getInputs(),
                         "branch_if operand");
  });
  return failure(policyError);
}

static LogicalResult lowerGlobalInitializer(wasmssa::GlobalOp srcGlobal,
                                            wasmstack::GlobalOp dstGlobal,
                                            OpBuilder &builder) {
  Region &srcInit = srcGlobal.getInitializer();
  if (srcInit.empty())
    return srcGlobal.emitError("expected non-empty initializer region");
  Region &dstInit = dstGlobal.getInit();
  if (dstInit.empty())
    dstInit.emplaceBlock();
  builder.setInsertionPointToEnd(&dstInit.front());

  bool sawReturn = false;
  for (Operation &op : srcInit.front()) {
    if (auto constOp = dyn_cast<wasmssa::ConstOp>(op)) {
      if (failed(emitWasmStackConst(builder, constOp.getLoc(),
                                    constOp.getValueAttr())))
        return constOp.emitError(
            "unsupported wasmssa.const type in global initializer");
    } else if (auto globalGetOp = dyn_cast<wasmssa::GlobalGetOp>(op)) {
      wasmstack::GlobalGetOp::create(
          builder, globalGetOp.getLoc(), globalGetOp.getGlobalAttr(),
          TypeAttr::get(toWasmStackType(globalGetOp.getResult().getType())));
    } else if (auto refNullOp = dyn_cast<wasmssa::RefNullOp>(op)) {
      wasmstack::RefNullOp::create(
          builder, refNullOp.getLoc(),
          TypeAttr::get(toWasmStackType(refNullOp.getResult().getType())));
    } else if (auto returnOp = dyn_cast<wasmssa::ReturnOp>(op)) {
      if (returnOp.getNumOperands() != 1)
        return returnOp.emitError(
            "wasmssa.global initializer return must have exactly one operand");
      sawReturn = true;
    } else {
      return op.emitError(
          "unsupported operation in wasmssa.global initializer for "
          "convert-to-wasmstack");
    }
  }

  if (!sawReturn)
    return srcGlobal.emitError(
        "wasmssa.global initializer must end with wasmssa.return");
  return success();
}

/// strength-reduce proves that loop bounds do not wrap by assuming that
/// allocations end at least one page below 2GiB.
static constexpr int32_t maxLinearMemoryPages = (1 << 15) - 1;

/// A default linear memory is emitted when data segments, memory accesses or
/// the malloc/free runtime imports are present.
static bool needsLinearMemory(ArrayRef<wasmssa::FuncImportOp> imports,
                              ArrayRef<wasmssa::FuncOp> funcs, bool hasData) {
  auto isAllocatorImport = [](wasmssa::FuncImportOp importOp) {
    StringRef symName = importOp.getSymName();
    return symName == "malloc" || symName == "free";
  };
  auto accessesMemory = [](wasmssa::FuncOp funcOp) {
    return funcOp
        ->walk([](Operation *op) {
          return isa<wami::LoadOp, wami::StoreOp>(op) ? WalkResult::interrupt()
                                                      : WalkResult::advance();
        })
        .wasInterrupted();
  };
  return hasData || llvm::any_of(imports, isAllocatorImport) ||
         llvm::any_of(funcs, accessesMemory);
}

namespace {
struct ConvertToWasmStack final
    : impl::ConvertToWasmStackBase<ConvertToWasmStack> {
  using ConvertToWasmStackBase::ConvertToWasmStackBase;

  void runOnOperation() override {
    if (failed(convertModule(getOperation())))
      signalPassFailure();
  }

private:
  LogicalResult convertModule(mlir::ModuleOp module);
  LogicalResult convertFunction(wasmssa::FuncOp funcOp, OpBuilder &builder);
};
} // namespace

LogicalResult ConvertToWasmStack::convertFunction(wasmssa::FuncOp funcOp,
                                                  OpBuilder &builder) {
  if (funcOp.getBody().empty())
    return funcOp.emitError("wasmssa.func without a body cannot be converted; "
                            "declare imports with wasmssa.import_func");
  StackificationPlan plan;
  if (failed(analyzeStackification(funcOp, plan)))
    return failure();
  LocalAllocator allocator(funcOp, plan.getLocalOrder(), plan.getTeeOrder());

  unsigned numParams = allocator.getNumParams();
  unsigned numLocals = allocator.getNumLocals();
  auto stats = [&] {
    return llvm::formatv("values-needing-locals={0}, values-needing-tee={1}, "
                         "introduced-locals={2} (params={3}, total-locals={4})",
                         plan.getLocalOrder().size(), plan.getTeeOrder().size(),
                         numLocals - numParams, numParams, numLocals)
        .str();
  };
  LLVM_DEBUG(llvm::dbgs() << "convert-to-wasmstack: @" << funcOp.getSymName()
                          << " " << stats() << "\n");
  if (emitStats)
    funcOp.emitRemark() << "stackification stats: " << stats();

  OpBuilder::InsertionGuard guard(builder);
  if (failed(emitWasmStackFunction(builder, allocator, plan, funcOp)))
    return failure();
  funcOp.erase();
  return success();
}

LogicalResult ConvertToWasmStack::convertModule(mlir::ModuleOp module) {
  MLIRContext *ctx = module.getContext();
  LLVM_DEBUG(
      llvm::dbgs() << "convert-to-wasmstack: running on module operation\n");

  if (!module.getOps<wasmstack::ModuleOp>().empty())
    return module.emitError("convert-to-wasmstack expects input without "
                            "existing wasmstack.module");

  auto imports = llvm::to_vector(module.getOps<wasmssa::FuncImportOp>());
  auto funcs = llvm::to_vector(module.getOps<wasmssa::FuncOp>());
  auto globals = llvm::to_vector(module.getOps<wasmssa::GlobalOp>());
  auto dataSegments = llvm::to_vector(module.getOps<wami::DataOp>());
  auto typeFuncs = llvm::to_vector(module.getOps<wami::TypeFuncOp>());
  auto typeConts = llvm::to_vector(module.getOps<wami::TypeContOp>());
  auto tags = llvm::to_vector(module.getOps<wami::TagOp>());
  if (imports.empty() && funcs.empty() && globals.empty() &&
      dataSegments.empty() && typeFuncs.empty() && typeConts.empty() &&
      tags.empty())
    return success();

  OpBuilder builder(ctx);
  builder.setInsertionPointToEnd(module.getBody());
  auto wasmModule = wasmstack::ModuleOp::create(builder, module.getLoc(),
                                                /*sym_name=*/StringAttr());
  if (wasmModule.getBody().empty())
    wasmModule.getBody().emplaceBlock();
  builder.setInsertionPointToEnd(&wasmModule.getBody().front());

  wasmstack::MemoryOp memory;
  if (needsLinearMemory(imports, funcs, !dataSegments.empty())) {
    std::string memorySym = "__linear_memory";
    for (unsigned suffix = 1;
         SymbolTable::lookupSymbolIn(module, StringAttr::get(ctx, memorySym));
         ++suffix)
      memorySym = ("__linear_memory_" + Twine(suffix)).str();

    memory = wasmstack::MemoryOp::create(
        builder, module.getLoc(), builder.getStringAttr(memorySym),
        builder.getI32IntegerAttr(1),
        builder.getI32IntegerAttr(maxLinearMemoryPages),
        builder.getStringAttr("memory"));
  }

  for (wasmssa::FuncImportOp importOp : imports) {
    wasmstack::FuncImportOp::create(
        builder, importOp.getLoc(), importOp.getSymNameAttr(),
        importOp.getModuleNameAttr(), importOp.getImportNameAttr(),
        TypeAttr::get(importOp.getType()));
    importOp.erase();
  }

  for (wami::TypeFuncOp typeFunc : typeFuncs) {
    wasmstack::TypeFuncOp::create(builder, typeFunc.getLoc(),
                                  typeFunc.getSymNameAttr(),
                                  TypeAttr::get(typeFunc.getType()));
    typeFunc.erase();
  }

  for (wami::TypeContOp typeCont : typeConts) {
    wasmstack::TypeContOp::create(builder, typeCont.getLoc(),
                                  typeCont.getSymNameAttr(),
                                  typeCont.getFuncTypeAttr());
    typeCont.erase();
  }

  for (wami::TagOp tag : tags) {
    wasmstack::TagOp::create(builder, tag.getLoc(), tag.getSymNameAttr(),
                             TypeAttr::get(tag.getType()),
                             tag.getExportNameAttr());
    tag.erase();
  }

  for (wasmssa::GlobalOp globalOp : globals) {
    StringAttr exportName;
    if (globalOp.getExported())
      exportName = builder.getStringAttr(globalOp.getSymName());

    OpBuilder::InsertionGuard guard(builder);
    auto newGlobal = wasmstack::GlobalOp::create(
        builder, globalOp.getLoc(), globalOp.getSymName(),
        toWasmStackType(globalOp.getType()), globalOp.getIsMutable(),
        exportName);
    if (failed(lowerGlobalInitializer(globalOp, newGlobal, builder)))
      return failure();
    globalOp.erase();
  }

  for (wasmssa::FuncOp funcOp : funcs)
    if (failed(convertFunction(funcOp, builder)))
      return failure();

  assert((dataSegments.empty() || memory) &&
         "data segments imply a linear memory");
  for (wami::DataOp dataOp : dataSegments) {
    auto denseData = dyn_cast<DenseElementsAttr>(dataOp.getValue());
    if (!denseData)
      return dataOp.emitError("wami.data requires dense elements for "
                              "conversion to wasmstack.data");

    ArrayRef<char> rawData = denseData.getRawData();
    IntegerAttr size;
    SmallVector<char> repeatedSplat;
    if (denseData.isSplat() &&
        llvm::all_of(rawData, [](char byte) { return byte == 0; })) {
      size = builder.getI32IntegerAttr(denseData.getNumElements() *
                                       rawData.size());
      rawData = {};
    } else if (denseData.isSplat()) {
      for (int64_t copies = denseData.getNumElements(); copies > 0; --copies)
        llvm::append_range(repeatedSplat, rawData);
      rawData = repeatedSplat;
    }
    auto segment = wasmstack::DataOp::create(
        builder, dataOp.getLoc(), FlatSymbolRefAttr::get(memory),
        builder.getI32IntegerAttr(dataOp.getOffset()),
        builder.getStringAttr(StringRef(rawData.data(), rawData.size())), size,
        dataOp.getBaseGlobalAttr());
    constexpr uint64_t pageSize = 65536;
    uint64_t end = uint64_t(segment.getOffset()) + segment.getSizeInBytes();
    memory.setMinPages(std::max<uint64_t>(memory.getMinPages(),
                                          llvm::divideCeil(end, pageSize)));
    dataOp.erase();
  }
  return success();
}

} // namespace mlir::wasmstack

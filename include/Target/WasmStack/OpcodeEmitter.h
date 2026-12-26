//===- OpcodeEmitter.h - WasmStack op to binary opcode emitter --*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef TARGET_WASMSTACK_OPCODEEMITTER_H
#define TARGET_WASMSTACK_OPCODEEMITTER_H

#include "Target/WasmStack/BinaryWriter.h"
#include "Target/WasmStack/IndexSpace.h"
#include "Target/WasmStack/RelocationTracker.h"
#include "mlir/IR/BuiltinAttributes.h"
#include <optional>

namespace mlir::wasmstack {

/// Translates WasmStack operations into binary WebAssembly opcodes.
/// Manages a label stack for resolving symbolic branch targets to depth
/// indices.
class OpcodeEmitter {
public:
  /// With a `tracker`, indices that the linker must patch are emitted as
  /// fixed-width relocation slots, recorded at their offset in `writer`.
  OpcodeEmitter(BinaryWriter &writer, const IndexSpace &indexSpace,
                RelocationTracker *tracker = nullptr)
      : writer(writer), indexSpace(indexSpace), tracker(tracker) {}

  /// Emits the operations of `block` followed by `end`, i.e. a function body
  /// or a constant expression.
  LogicalResult emitExpression(Block &block);

private:
  struct ScopedLabel {
    OpcodeEmitter &emitter;
    ScopedLabel(OpcodeEmitter &emitter, llvm::StringRef label)
        : emitter(emitter) {
      emitter.labelStack.push_back(label);
    }
    ~ScopedLabel() { emitter.labelStack.pop_back(); }
  };

  std::optional<uint32_t> resolveLabelDepth(llvm::StringRef label) const;

  LogicalResult emitOps(Block &block);
  LogicalResult emitOperation(Operation *op);

  /// Each handler encodes the ops of one category. It returns false when
  /// `op` is not of its category, and also after diagnosing an op that it
  /// cannot encode.
  bool tryEmitConstOp(Operation *op);
  bool tryEmitGlobalOp(Operation *op);
  bool tryEmitTypedNumericOp(Operation *op);
  bool tryEmitFixedOpcodeOp(Operation *op);
  bool tryEmitControlFlowOp(Operation *op);
  bool tryEmitCallOp(Operation *op);
  bool tryEmitStackSwitchingOp(Operation *op);

  /// These return false after diagnosing a failure on `op`.
  bool emitBlockHeader(Operation *op, uint8_t opcode, ArrayAttr paramTypes,
                       ArrayAttr resultTypes);
  bool emitBlockType(Operation *op, ArrayAttr paramTypes,
                     ArrayAttr resultTypes);
  bool emitBranchDepth(Operation *op, llvm::StringRef target,
                       llvm::StringRef targetKind);
  bool emitFunctionIndexOp(Operation *op, uint8_t opcode, llvm::StringRef func);
  bool emitContTypeIndex(Operation *op, FlatSymbolRefAttr contType,
                         llvm::StringRef qualifier = "");
  bool emitTagIndex(Operation *op, FlatSymbolRefAttr tag);
  bool emitHandlerTable(Operation *op, ArrayAttr handlers);

  void emitSymbolIndex(wasm::RelocType type, uint32_t index,
                       llvm::StringRef symbol);
  void emitTypeIndex(uint32_t typeIdx, bool isSigned);

  BinaryWriter &writer;
  const IndexSpace &indexSpace;
  RelocationTracker *tracker;

  /// Labels of the enclosing blocks and loops, innermost last.
  llvm::SmallVector<llvm::StringRef> labelStack;
};

} // namespace mlir::wasmstack

#endif // TARGET_WASMSTACK_OPCODEEMITTER_H

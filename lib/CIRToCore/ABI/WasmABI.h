//===- WasmABI.h - wasm32 C ABI lowering ------------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_CIRTOCORE_ABI_WASMABI_H
#define LIB_CIRTOCORE_ABI_WASMABI_H

#include "CIRLayout.h"

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/Transforms/DialectConversion.h"

#include "clang/CIR/Dialect/IR/CIRTypes.h"

namespace mlir::cirtocore {

enum class PassingKind {
  /// The converted value itself is the wasm-level value.
  Direct,
  /// A narrow integer travels widened; the sender extends it.
  Extend,
  /// The value lives in memory and its address is passed; the sender owns a
  /// fresh copy.
  Indirect,
  /// A result written through a pointer the caller passes as first parameter.
  SRet,
  /// A record in memory is passed as the only scalar it consists of.
  Unwrap,
  /// A vector in memory, or a record that consists of one, is passed as one
  /// wasm-level value per lane.
  Lanes,
  /// Nothing crosses the boundary.
  Ignore,
};

struct ValuePassing {
  PassingKind kind = PassingKind::Ignore;
  Type sourceType;
  /// Type of the wasm-level value or, for Lanes, of each of them; null for SRet
  /// and Ignore.
  Type abiType;
  bool signExtend = false;
  /// Type of the access that covers the whole record; null unless Unwrap.
  Type memoryType = {};
  /// The vector whose lanes are passed; null unless Lanes.
  cir::VectorType vectorType = {};

  /// Number of wasm-level values that cross the boundary.
  unsigned valueCount() const;
};

/// The attributes ClangIR gives the parameters and results of a function or of
/// a call, as arrays of dictionaries; null if there are none.
struct SignatureAttributes {
  ArrayAttr parameters;
  ArrayAttr results;
};

struct LoweredSignature {
  ValuePassing result;
  SmallVector<ValuePassing> parameters;
  bool isVariadic = false;
  FunctionType coreType;

  bool returnsThroughPointer() const {
    return result.kind == PassingKind::SRet;
  }
  /// Position of the first fixed parameter among the core parameters.
  unsigned firstParameterIndex() const { return returnsThroughPointer(); }
};

/// The wasm32 C ABI ("basic C ABI" of the WebAssembly tool conventions).
class WasmABI {
public:
  WasmABI(const TypeConverter &typeConverter, CIRLayout &layout)
      : typeConverter(typeConverter), layout(layout) {}

  FailureOr<ValuePassing> classifyArgument(Type type, bool isAtomic,
                                           Location loc) const;
  FailureOr<ValuePassing> classifyResult(Type type, bool isAtomic,
                                         Location loc) const;
  /// Classifies an argument that travels in the buffer of a variadic call; its
  /// wasm-level value is what the buffer holds.
  FailureOr<ValuePassing> classifyVariadicArgument(Type type,
                                                   Location loc) const;

  FailureOr<LoweredSignature>
  lowerSignature(cir::FuncType type, const SignatureAttributes &attributes,
                 Location loc) const;

private:
  FailureOr<ValuePassing> classifyScalar(Type type, Location loc) const;
  FailureOr<ValuePassing> classifyValue(Type type, Location loc) const;
  /// Classifies the object of type `sourceType` as if its type were
  /// `viewedType`; the two differ for transparent unions only.
  FailureOr<ValuePassing> classifyObject(Type sourceType, Type viewedType,
                                         Location loc) const;
  FailureOr<ValuePassing> classifyUnwrapped(Type sourceType, Type element,
                                            Location loc) const;
  FailureOr<ValuePassing> classifyLanes(Type sourceType, cir::VectorType vector,
                                        Location loc) const;

  const TypeConverter &typeConverter;
  CIRLayout &layout;
};

} // namespace mlir::cirtocore

#endif // LIB_CIRTOCORE_ABI_WASMABI_H

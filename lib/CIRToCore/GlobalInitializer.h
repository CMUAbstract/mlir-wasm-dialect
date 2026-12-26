//===- GlobalInitializer.h - Constant initializer bytes ---------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_CIRTOCORE_GLOBALINITIALIZER_H
#define LIB_CIRTOCORE_GLOBALINITIALIZER_H

#include "ConversionContext.h"

#include "clang/CIR/Dialect/IR/CIRAttrs.h"

namespace mlir::cirtocore {

/// Address of a symbol of the converted module plus a byte displacement.
struct SymbolAddress {
  std::string symbol;
  bool isFunction = false;
  int64_t offset = 0;
};

/// Resolves the element path of a `#cir.global_view` to a byte offset.
FailureOr<SymbolAddress> resolveGlobalView(ConversionContext &context,
                                           cir::GlobalViewAttr view,
                                           Location loc);
FailureOr<SymbolAddress> resolveGlobalOffset(ConversionContext &context,
                                             cir::GlobalOffsetAttr globalOffset,
                                             Location loc);

struct InitializerRelocation {
  uint64_t offset = 0;
  SymbolAddress target;
};

struct SerializedInitializer {
  std::string bytes;
  SmallVector<InitializerRelocation> relocations;

  /// Whether the object can live in zero-initialized memory.
  bool isZero() const;
};

/// Lays out `value` as it is stored in memory. The result is at least
/// `sizeof(objectType)` bytes long and longer when `value` initializes a
/// flexible array member.
FailureOr<SerializedInitializer>
serializeInitializer(ConversionContext &context, Attribute value,
                     Type objectType, Location loc);

/// Linkage-level properties of a data object definition.
struct GlobalProperties {
  std::string name;
  uint64_t alignment = 1;
  std::string section;
  bool isPrivate = false;
  bool isWeak = false;
  bool isConstant = false;
  bool isRetained = false;
};

/// Creates the wami.global that defines an object with the given contents at
/// the insertion point of `builder`.
void createGlobalDefinition(OpBuilder &builder, Location loc,
                            const GlobalProperties &properties,
                            const SerializedInitializer &initializer);

} // namespace mlir::cirtocore

#endif // LIB_CIRTOCORE_GLOBALINITIALIZER_H

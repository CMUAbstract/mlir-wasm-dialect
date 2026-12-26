//===- WAMIConvertMemref.h - MemRef to WasmSSA/WAMI patterns ----*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares conversion patterns from MemRef dialect to the upstream
// WasmSSA dialect and WAMI dialect for memory operations.
//
//===----------------------------------------------------------------------===//

#ifndef LIB_WAMI_CONVERSIONPATTERNS_WAMICONVERTMEMREF_H
#define LIB_WAMI_CONVERSIONPATTERNS_WAMICONVERTMEMREF_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/StringMap.h"

namespace mlir::wami {

/// Assigns consecutive linear-memory addresses to the memref.global ops of a
/// module.
class WAMIBaseAddressAnalysis {
public:
  explicit WAMIBaseAddressAnalysis(ModuleOp moduleOp);

  /// Returns the address assigned to the memref.global named \p globalName.
  uint32_t getBaseAddress(StringRef globalName) const {
    return baseAddresses.lookup(globalName);
  }

private:
  llvm::StringMap<uint32_t> baseAddresses;
};

/// Populates conversion patterns from MemRef dialect to WasmSSA/WAMI dialects.
void populateWAMIConvertMemrefPatterns(
    TypeConverter &typeConverter, RewritePatternSet &patterns,
    const WAMIBaseAddressAnalysis &baseAddressAnalysis);

} // namespace mlir::wami

#endif // LIB_WAMI_CONVERSIONPATTERNS_WAMICONVERTMEMREF_H

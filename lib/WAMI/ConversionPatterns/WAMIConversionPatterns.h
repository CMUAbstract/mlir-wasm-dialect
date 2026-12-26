//===- WAMIConversionPatterns.h - Pattern entry points ----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_WAMI_CONVERSIONPATTERNS_WAMICONVERSIONPATTERNS_H
#define LIB_WAMI_CONVERSIONPATTERNS_WAMICONVERSIONPATTERNS_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/StringMap.h"

namespace mlir::wami {

/// Assigns consecutive linear-memory addresses to the memref.global ops of a
/// module.
class WAMIBaseAddressAnalysis {
public:
  explicit WAMIBaseAddressAnalysis(ModuleOp moduleOp);

  uint32_t getBaseAddress(StringRef globalName) const {
    assert(baseAddresses.contains(globalName) && "global was not analyzed");
    return baseAddresses.lookup(globalName);
  }

private:
  llvm::StringMap<uint32_t> baseAddresses;
};

void populateWAMIConvertArithPatterns(TypeConverter &typeConverter,
                                      RewritePatternSet &patterns);
void populateWAMIConvertFuncPatterns(TypeConverter &typeConverter,
                                     RewritePatternSet &patterns);
void populateWAMIConvertMathPatterns(TypeConverter &typeConverter,
                                     RewritePatternSet &patterns);
void populateWAMIConvertScfPatterns(TypeConverter &typeConverter,
                                    RewritePatternSet &patterns);
void populateWAMIConvertMemrefPatterns(
    TypeConverter &typeConverter, RewritePatternSet &patterns,
    const WAMIBaseAddressAnalysis &baseAddressAnalysis);

} // namespace mlir::wami

#endif // LIB_WAMI_CONVERSIONPATTERNS_WAMICONVERSIONPATTERNS_H

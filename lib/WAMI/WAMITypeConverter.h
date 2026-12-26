//===- WAMITypeConverter.h - WAMI type converter ----------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the type converter for converting MLIR types to
// WebAssembly-compatible types used by the WasmSSA dialect.
//
//===----------------------------------------------------------------------===//

#ifndef LIB_WAMI_WAMITYPECONVERTER_H
#define LIB_WAMI_WAMITYPECONVERTER_H

#include "mlir/Transforms/DialectConversion.h"

namespace mlir::wami {

/// Type converter for converting MLIR types to WasmSSA-compatible types.
/// WebAssembly only supports i32, i64, f32, f64 as numeric types.
class WAMITypeConverter : public TypeConverter {
public:
  explicit WAMITypeConverter(MLIRContext *ctx);
};

} // namespace mlir::wami

#endif // LIB_WAMI_WAMITYPECONVERTER_H

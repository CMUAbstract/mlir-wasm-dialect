//===- StaticInitialization.h - Constructors, destructors -------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_CIRTOCORE_FINALIZATION_STATICINITIALIZATION_H
#define LIB_CIRTOCORE_FINALIZATION_STATICINITIALIZATION_H

#include "../ConversionContext.h"

namespace mlir::cirtocore {

/// Lowers `__attribute__((constructor))` and `__attribute__((destructor))`
/// functions after their conversion. Constructors get `wasm.init_priority`.
/// Destructors have no representation in wasm object files, so a constructor of
/// the same priority registers them with `__cxa_atexit`.
LogicalResult lowerStaticInitialization(ConversionContext &context);

} // namespace mlir::cirtocore

#endif // LIB_CIRTOCORE_FINALIZATION_STATICINITIALIZATION_H

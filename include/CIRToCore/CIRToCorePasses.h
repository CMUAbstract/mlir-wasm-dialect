//===- CIRToCorePasses.h - ClangIR frontend passes --------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CIRTOCORE_CIRTOCOREPASSES_H
#define CIRTOCORE_CIRTOCOREPASSES_H

#include "mlir/Pass/Pass.h"

namespace mlir::cirtocore {

#define GEN_PASS_DECL
#include "CIRToCore/CIRToCorePasses.h.inc"

#define GEN_PASS_REGISTRATION
#include "CIRToCore/CIRToCorePasses.h.inc"

} // namespace mlir::cirtocore

#endif // CIRTOCORE_CIRTOCOREPASSES_H

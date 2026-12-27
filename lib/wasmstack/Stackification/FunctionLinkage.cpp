//===- FunctionLinkage.cpp - Link-time binding of functions -----*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "FunctionLinkage.h"
#include "WAMI/WAMIDialect.h"

#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"

namespace mlir::wasmstack {

static FailureOr<IntegerAttr> parseInitPriority(Operation *funcOp,
                                                Attribute attr) {
  auto priority = dyn_cast<IntegerAttr>(attr);
  if (!priority || priority.getValue().isNegative() ||
      !priority.getValue().isIntN(31))
    return funcOp->emitError(wami::WAMIDialect::getInitPriorityAttrName())
           << " must be a non-negative 32-bit integer, but got " << attr;
  return Builder(funcOp->getContext())
      .getI32IntegerAttr(priority.getValue().getZExtValue());
}

/// Returns null unless `funcOp` is exported. An `exported` function goes by the
/// name of its symbol unless it has a separate export name.
static FailureOr<StringAttr> findExportName(Operation *funcOp) {
  auto definition = dyn_cast<wasmssa::FuncOp>(funcOp);
  if (!definition)
    return StringAttr();
  Attribute name = funcOp->getAttr(wami::WAMIDialect::getExportNameAttrName());
  if (!name)
    return definition.getExported() ? definition.getSymNameAttr()
                                    : StringAttr();
  if (auto exportName = dyn_cast<StringAttr>(name))
    return exportName;
  return funcOp->emitError(wami::WAMIDialect::getExportNameAttrName())
         << " must be a string, but got " << name;
}

FailureOr<FunctionLinkage> FunctionLinkage::get(Operation *funcOp) {
  FunctionLinkage linkage;
  linkage.isRetained = funcOp->hasAttr(wami::WAMIDialect::getRetainAttrName());

  FailureOr<StringAttr> exportName = findExportName(funcOp);
  if (failed(exportName))
    return failure();
  linkage.exportName = *exportName;

  if (auto visibility = funcOp->getAttrOfType<StringAttr>("sym_visibility"))
    linkage.isLocal = visibility.getValue() == "private" && !linkage.exportName;

  if (Attribute binding =
          funcOp->getAttr(wami::WAMIDialect::getBindingAttrName())) {
    auto name = dyn_cast<StringAttr>(binding);
    if (!name || (name.getValue() != "weak" && name.getValue() != "local"))
      return funcOp->emitError(wami::WAMIDialect::getBindingAttrName())
             << R"( must be "weak" or "local", but got )" << binding;
    linkage.isWeak = name.getValue() == "weak";
    linkage.isLocal |= name.getValue() == "local";
  }

  if (Attribute priority =
          funcOp->getAttr(wami::WAMIDialect::getInitPriorityAttrName())) {
    FailureOr<IntegerAttr> initPriority = parseInitPriority(funcOp, priority);
    if (failed(initPriority))
      return failure();
    linkage.initPriority = *initPriority;
  }

  if (linkage.isLocal && linkage.isWeak)
    return funcOp->emitError("a private function cannot have weak binding");
  return linkage;
}

} // namespace mlir::wasmstack

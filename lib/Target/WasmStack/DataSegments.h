//===- DataSegments.h - Layout of the data section --------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_TARGET_WASMSTACK_DATASEGMENTS_H
#define LIB_TARGET_WASMSTACK_DATASEGMENTS_H

#include "wasmstack/WasmStackOps.h"
#include "llvm/ADT/SmallVector.h"
#include <string>

namespace mlir::wasmstack {

struct PlacedDataObject {
  DataObjectOp object;
  uint32_t offset; // within the segment
};

/// An entry of the data section with its linking metadata. It holds either one
/// `wasmstack.data` or the linker-placed objects of one name.
struct DataSegment {
  std::string name;
  uint32_t p2align = 0;
  uint32_t flags = 0;
  uint32_t address = 0;
  uint32_t size = 0;
  DataOp fixedData;
  SmallVector<PlacedDataObject, 1> objects;

  uint64_t getEndAddress() const { return uint64_t(address) + size; }
};

/// Collects the data segments of `module` in the order of the data section.
/// Segments of linker-placed objects get distinct aligned addresses, so that
/// the object file is valid by itself; the linker ignores them.
SmallVector<DataSegment> collectDataSegments(ModuleOp module);

} // namespace mlir::wasmstack

#endif // LIB_TARGET_WASMSTACK_DATASEGMENTS_H

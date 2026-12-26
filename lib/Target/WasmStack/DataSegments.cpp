//===- DataSegments.cpp - Layout of the data section ----------------------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "DataSegments.h"
#include "WasmBinaryConstants.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
using namespace mlir::wasmstack;
namespace wc = mlir::wasmstack::wasm;

/// The linker zero-fills every segment named `.bss*` regardless of its bytes,
/// so a nonzero object must not get such a name even if its section asks for
/// it.
static std::string getSegmentName(DataObjectOp object) {
  bool isZero = object.isZeroInitialized();
  if (std::optional<StringRef> section = object.getSection())
    if (isZero || !section->starts_with(".bss"))
      return section->str();
  StringRef prefix = isZero                 ? ".bss."
                     : object.getConstant() ? ".rodata."
                                            : ".data.";
  return (prefix + object.getSymName()).str();
}

static void placeObject(DataObjectOp object, DataSegment &segment) {
  uint64_t alignment = object.getAlignment();
  uint32_t offset = llvm::alignTo(segment.size, alignment);
  segment.objects.push_back({object, offset});
  segment.size = offset + object.getSize();
  segment.p2align = std::max(segment.p2align, llvm::Log2_64(alignment));
  if (object.getRetain())
    segment.flags |= wc::WASM_SEGMENT_FLAG_RETAIN;
}

static void assignAddresses(MutableArrayRef<DataSegment> segments) {
  uint64_t nextFreeAddress = 0;
  for (DataSegment &segment : segments) {
    if (!segment.fixedData)
      segment.address =
          llvm::alignTo(nextFreeAddress, uint64_t(1) << segment.p2align);
    nextFreeAddress = std::max(nextFreeAddress, segment.getEndAddress());
  }
}

static DataSegment createFixedDataSegment(DataOp data, size_t segmentIndex) {
  DataSegment segment;
  // Linkers do not store the contents of .bss segments.
  StringRef prefix = data.getData().empty() ? ".bss." : ".data.";
  segment.name = (prefix + Twine(segmentIndex)).str();
  // The offset meets the alignment that the source asked for. Offset 0 meets
  // any, so use the largest natural alignment of a memory access there.
  uint32_t offset = data.getOffset();
  segment.p2align = offset == 0 ? 4 : llvm::countr_zero(offset);
  segment.address = offset;
  segment.size = data.getSizeInBytes();
  segment.fixedData = data;
  return segment;
}

SmallVector<DataSegment>
wasmstack::collectDataSegments(wasmstack::ModuleOp module) {
  SmallVector<DataSegment> segments;
  llvm::StringMap<size_t> segmentOfName;
  for (Operation &op : module.getBody().front()) {
    if (auto data = dyn_cast<DataOp>(op)) {
      segments.push_back(createFixedDataSegment(data, segments.size()));
    } else if (auto object = dyn_cast<DataObjectOp>(op)) {
      std::string name = getSegmentName(object);
      auto [entry, isNew] = segmentOfName.try_emplace(name, segments.size());
      if (isNew)
        segments.emplace_back().name = std::move(name);
      placeObject(object, segments[entry->second]);
    }
  }
  assignAddresses(segments);
  return segments;
}

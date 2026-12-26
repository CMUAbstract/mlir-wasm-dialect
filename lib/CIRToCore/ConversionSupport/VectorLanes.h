//===- VectorLanes.h - Lanes of vectors in memory ---------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_CIRTOCORE_CONVERSIONSUPPORT_VECTORLANES_H
#define LIB_CIRTOCORE_CONVERSIONSUPPORT_VECTORLANES_H

#include "../ConversionContext.h"

namespace mlir::cirtocore {

/// How the lanes of a vector lie in memory. Clang gives every lane of a `bool`
/// vector one bit and rounds the vector up to whole bytes.
struct LaneLayout {
  Type elementType;
  uint64_t count = 0;
  /// Bytes per lane; zero if the lanes are bits.
  uint64_t size = 0;

  bool isBitPacked() const { return size == 0; }
};

/// Whether values of `elementType` fill the bytes they are stored in.
bool occupiesWholeBytes(Type elementType);

FailureOr<LaneLayout> getLaneLayout(ConversionContext &context, Type type,
                                    Location loc);

/// Where one lane of a vector is.
struct Lane {
  Type type;
  Value address;
  /// Position in the byte at `address` as an i8; null unless bit-packed.
  Value bit;
};

Lane createLane(OpBuilder &builder, Location loc, const LaneLayout &lanes,
                Value vector, uint64_t index);

/// An index out of range is undefined in C, but it must not reach memory
/// outside of the vector, so it selects some lane.
Lane createDynamicLane(OpBuilder &builder, Location loc,
                       const LaneLayout &lanes, Value vector, Value index);

FailureOr<Value> loadLane(ConversionContext &context, OpBuilder &builder,
                          Location loc, const Lane &lane);
LogicalResult storeLane(ConversionContext &context, OpBuilder &builder,
                        Location loc, const Lane &lane, Value value);

/// Reserves memory for a vector whose lanes are yet to be stored.
Value createVectorTemporary(ConversionContext &context, OpBuilder &builder,
                            Location loc, Type type, const LaneLayout &lanes);

} // namespace mlir::cirtocore

#endif // LIB_CIRTOCORE_CONVERSIONSUPPORT_VECTORLANES_H

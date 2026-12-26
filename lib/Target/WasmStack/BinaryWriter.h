//===- BinaryWriter.h - Low-level binary encoding ---------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_TARGET_WASMSTACK_BINARYWRITER_H
#define LIB_TARGET_WASMSTACK_BINARYWRITER_H

#include "mlir/Support/LLVM.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/bit.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/LEB128.h"
#include "llvm/Support/raw_ostream.h"
#include <cassert>
#include <type_traits>

namespace mlir::wasmstack {

class BinaryWriter {
public:
  void writeByte(uint8_t byte) { buffer.push_back(byte); }

  template <typename EnumT,
            std::enable_if_t<
                std::is_enum_v<EnumT> &&
                    std::is_same_v<std::underlying_type_t<EnumT>, uint8_t>,
                int> = 0>
  void writeByte(EnumT value) {
    writeByte(static_cast<uint8_t>(value));
  }

  void writeBytes(const uint8_t *data, size_t size) {
    buffer.append(data, data + size);
  }

  void writeULEB128(uint64_t value) {
    uint8_t encoded[10];
    writeBytes(encoded, llvm::encodeULEB128(value, encoded));
  }

  void writeSLEB128(int64_t value) {
    uint8_t encoded[10];
    writeBytes(encoded, llvm::encodeSLEB128(value, encoded));
  }

  /// Relocation slots are padded to five bytes so that the linker can patch
  /// any 32-bit value in place.
  void writeFixedULEB128(uint32_t value) {
    uint8_t encoded[5];
    writeBytes(encoded, llvm::encodeULEB128(value, encoded, /*PadTo=*/5));
  }

  void writeFixedSLEB128(int32_t value) {
    assert(value >= 0 && "padding does not sign-extend");
    writeFixedULEB128(static_cast<uint32_t>(value));
  }

  /// IEEE 754, little-endian.
  void writeF32(float value) {
    writeLittleEndian(llvm::bit_cast<uint32_t>(value));
  }

  void writeF64(double value) {
    writeLittleEndian(llvm::bit_cast<uint64_t>(value));
  }

  /// Writes a length-prefixed byte string: a name or the bytes of a data
  /// segment.
  void writeString(StringRef str) {
    writeULEB128(str.size());
    writeRawString(str);
  }

  void writeRawString(StringRef str) {
    writeBytes(reinterpret_cast<const uint8_t *>(str.data()), str.size());
  }

  void writeZeros(size_t count) { buffer.append(count, 0); }

  void append(const BinaryWriter &other) {
    writeBytes(other.buffer.data(), other.buffer.size());
  }

  size_t size() const { return buffer.size(); }

  void flush(raw_ostream &os) const {
    os.write(reinterpret_cast<const char *>(buffer.data()), buffer.size());
  }

private:
  template <typename T> void writeLittleEndian(T value) {
    uint8_t bytes[sizeof(T)];
    llvm::support::endian::write<T>(bytes, value, llvm::endianness::little);
    writeBytes(bytes, sizeof(bytes));
  }

  SmallVector<uint8_t, 1024> buffer;
};

} // namespace mlir::wasmstack

#endif // LIB_TARGET_WASMSTACK_BINARYWRITER_H

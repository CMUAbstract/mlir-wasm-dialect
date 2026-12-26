//===- WasmBinaryConstants.h - WebAssembly binary format --------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_TARGET_WASMSTACK_WASMBINARYCONSTANTS_H
#define LIB_TARGET_WASMSTACK_WASMBINARYCONSTANTS_H

#include <cstdint>

namespace mlir::wasmstack::wasm {

constexpr uint8_t wasmMagic[] = {0x00, 0x61, 0x73, 0x6D}; // "\0asm"
constexpr uint8_t wasmVersion[] = {0x01, 0x00, 0x00, 0x00};

enum class SectionId : uint8_t {
  Custom = 0,
  Type = 1,
  Import = 2,
  Function = 3,
  Table = 4,
  Memory = 5,
  Global = 6,
  Export = 7,
  Start = 8,
  Element = 9,
  Code = 10,
  Data = 11,
  DataCount = 12,
  Tag = 13,
};

enum class ValType : uint8_t {
  I32 = 0x7F,
  I64 = 0x7E,
  F32 = 0x7D,
  F64 = 0x7C,
  FuncRef = 0x70,
  ExternRef = 0x6F,
  ContRef = 0x68,
};

// Composite reference type constructors.
namespace RefType {
enum : uint8_t {
  RefNull = 0x63,
  Ref = 0x64,
};
} // namespace RefType

enum : uint8_t { BlockTypeVoid = 0x40 };

// Type constructors
enum : uint8_t { FuncTypeTag = 0x60, ContTypeTag = 0x5D };

enum : uint8_t { TagAttributeException = 0x00 };

// The only element segment form emitted: declarative, with an element kind
// and a vector of function indices.
enum : uint8_t { ElemSegmentDeclarativeFuncIndices = 0x03 };
enum : uint8_t { ElemKindFuncRef = 0x00 };

enum : uint8_t { DataSegmentActiveMemory0 = 0x00 };

enum : uint8_t { DefaultMemoryIndex = 0x00, DefaultTableIndex = 0x00 };

// Prefix of an entry in the "target_features" section
enum : uint8_t { FeatureUsed = '+' };

// Handler kinds in the handler table of resume instructions
namespace HandlerKind {
enum : uint8_t {
  OnLabel = 0x00,
  OnSwitch = 0x01,
};
} // namespace HandlerKind

enum class ExportKind : uint8_t {
  Func = 0x00,
  Table = 0x01,
  Memory = 0x02,
  Global = 0x03,
  Tag = 0x04,
};

enum class ImportKind : uint8_t {
  Func = 0x00,
  Table = 0x01,
  Memory = 0x02,
  Global = 0x03,
  Tag = 0x04,
};

enum class Mutability : uint8_t {
  Const = 0x00,
  Var = 0x01,
};

enum class LimitKind : uint8_t {
  Min = 0x00,
  MinMax = 0x01,
};

namespace Opcode {
enum : uint8_t {
  // Control flow
  Unreachable = 0x00,
  Nop = 0x01,
  Block = 0x02,
  Loop = 0x03,
  If = 0x04,
  Else = 0x05,
  End = 0x0B,
  Br = 0x0C,
  BrIf = 0x0D,
  BrTable = 0x0E,
  Return = 0x0F,
  Call = 0x10,
  CallIndirect = 0x11,

  // Parametric
  Drop = 0x1A,
  Select = 0x1B,
  SelectTyped = 0x1C,

  // Variable access
  LocalGet = 0x20,
  LocalSet = 0x21,
  LocalTee = 0x22,
  GlobalGet = 0x23,
  GlobalSet = 0x24,

  // Memory - loads
  I32Load = 0x28,
  I64Load = 0x29,
  F32Load = 0x2A,
  F64Load = 0x2B,
  I32Load8S = 0x2C,
  I32Load8U = 0x2D,
  I32Load16S = 0x2E,
  I32Load16U = 0x2F,
  I64Load8S = 0x30,
  I64Load8U = 0x31,
  I64Load16S = 0x32,
  I64Load16U = 0x33,
  I64Load32S = 0x34,
  I64Load32U = 0x35,

  // Memory - stores
  I32Store = 0x36,
  I64Store = 0x37,
  F32Store = 0x38,
  F64Store = 0x39,
  I32Store8 = 0x3A,
  I32Store16 = 0x3B,
  I64Store8 = 0x3C,
  I64Store16 = 0x3D,
  I64Store32 = 0x3E,

  // Memory size/grow
  MemorySize = 0x3F,
  MemoryGrow = 0x40,

  // Constants
  I32Const = 0x41,
  I64Const = 0x42,
  F32Const = 0x43,
  F64Const = 0x44,

  // i32 comparison
  I32Eqz = 0x45,
  I32Eq = 0x46,
  I32Ne = 0x47,
  I32LtS = 0x48,
  I32LtU = 0x49,
  I32GtS = 0x4A,
  I32GtU = 0x4B,
  I32LeS = 0x4C,
  I32LeU = 0x4D,
  I32GeS = 0x4E,
  I32GeU = 0x4F,

  // i64 comparison
  I64Eqz = 0x50,
  I64Eq = 0x51,
  I64Ne = 0x52,
  I64LtS = 0x53,
  I64LtU = 0x54,
  I64GtS = 0x55,
  I64GtU = 0x56,
  I64LeS = 0x57,
  I64LeU = 0x58,
  I64GeS = 0x59,
  I64GeU = 0x5A,

  // f32 comparison
  F32Eq = 0x5B,
  F32Ne = 0x5C,
  F32Lt = 0x5D,
  F32Gt = 0x5E,
  F32Le = 0x5F,
  F32Ge = 0x60,

  // f64 comparison
  F64Eq = 0x61,
  F64Ne = 0x62,
  F64Lt = 0x63,
  F64Gt = 0x64,
  F64Le = 0x65,
  F64Ge = 0x66,

  // i32 arithmetic
  I32Clz = 0x67,
  I32Ctz = 0x68,
  I32Popcnt = 0x69,
  I32Add = 0x6A,
  I32Sub = 0x6B,
  I32Mul = 0x6C,
  I32DivS = 0x6D,
  I32DivU = 0x6E,
  I32RemS = 0x6F,
  I32RemU = 0x70,
  I32And = 0x71,
  I32Or = 0x72,
  I32Xor = 0x73,
  I32Shl = 0x74,
  I32ShrS = 0x75,
  I32ShrU = 0x76,
  I32Rotl = 0x77,
  I32Rotr = 0x78,

  // i64 arithmetic
  I64Clz = 0x79,
  I64Ctz = 0x7A,
  I64Popcnt = 0x7B,
  I64Add = 0x7C,
  I64Sub = 0x7D,
  I64Mul = 0x7E,
  I64DivS = 0x7F,
  I64DivU = 0x80,
  I64RemS = 0x81,
  I64RemU = 0x82,
  I64And = 0x83,
  I64Or = 0x84,
  I64Xor = 0x85,
  I64Shl = 0x86,
  I64ShrS = 0x87,
  I64ShrU = 0x88,
  I64Rotl = 0x89,
  I64Rotr = 0x8A,

  // f32 arithmetic
  F32Abs = 0x8B,
  F32Neg = 0x8C,
  F32Ceil = 0x8D,
  F32Floor = 0x8E,
  F32Trunc = 0x8F,
  F32Nearest = 0x90,
  F32Sqrt = 0x91,
  F32Add = 0x92,
  F32Sub = 0x93,
  F32Mul = 0x94,
  F32Div = 0x95,
  F32Min = 0x96,
  F32Max = 0x97,
  F32Copysign = 0x98,

  // f64 arithmetic
  F64Abs = 0x99,
  F64Neg = 0x9A,
  F64Ceil = 0x9B,
  F64Floor = 0x9C,
  F64Trunc = 0x9D,
  F64Nearest = 0x9E,
  F64Sqrt = 0x9F,
  F64Add = 0xA0,
  F64Sub = 0xA1,
  F64Mul = 0xA2,
  F64Div = 0xA3,
  F64Min = 0xA4,
  F64Max = 0xA5,
  F64Copysign = 0xA6,

  // Conversions
  I32WrapI64 = 0xA7,
  I32TruncF32S = 0xA8,
  I32TruncF32U = 0xA9,
  I32TruncF64S = 0xAA,
  I32TruncF64U = 0xAB,
  I64ExtendI32S = 0xAC,
  I64ExtendI32U = 0xAD,
  I64TruncF32S = 0xAE,
  I64TruncF32U = 0xAF,
  I64TruncF64S = 0xB0,
  I64TruncF64U = 0xB1,
  F32ConvertI32S = 0xB2,
  F32ConvertI32U = 0xB3,
  F32ConvertI64S = 0xB4,
  F32ConvertI64U = 0xB5,
  F32DemoteF64 = 0xB6,
  F64ConvertI32S = 0xB7,
  F64ConvertI32U = 0xB8,
  F64ConvertI64S = 0xB9,
  F64ConvertI64U = 0xBA,
  F64PromoteF32 = 0xBB,
  I32ReinterpretF32 = 0xBC,
  I64ReinterpretF64 = 0xBD,
  F32ReinterpretI32 = 0xBE,
  F64ReinterpretI64 = 0xBF,

  // Reference types
  RefNull = 0xD0,
  RefFunc = 0xD2,

  // Saturating truncation (0xFC prefix)
  MiscPrefix = 0xFC,
  I32TruncSatF32S = 0x00,
  I32TruncSatF32U = 0x01,
  I32TruncSatF64S = 0x02,
  I32TruncSatF64U = 0x03,
  I64TruncSatF32S = 0x04,
  I64TruncSatF32U = 0x05,
  I64TruncSatF64S = 0x06,
  I64TruncSatF64U = 0x07,

  // Stack switching / typed continuations
  ContNew = 0xE0,
  ContBind = 0xE1,
  Suspend = 0xE2,
  Resume = 0xE3,
  ResumeThrow = 0xE4,
  ResumeThrowRef = 0xE5,
  Switch = 0xE6,
};
} // namespace Opcode

// Relocation types (used in "reloc.*" custom sections)
enum class RelocType : uint8_t {
  R_WASM_FUNCTION_INDEX_LEB = 0,
  R_WASM_TABLE_INDEX_SLEB = 1,
  R_WASM_MEMORY_ADDR_SLEB = 4,
  R_WASM_MEMORY_ADDR_I32 = 5,
  R_WASM_TYPE_INDEX_LEB = 6,
  R_WASM_GLOBAL_INDEX_LEB = 7,
};

// Symbol table kinds (in linking section WASM_SYMBOL_TABLE subsection)
enum class SymtabKind : uint8_t {
  Function = 0,
  Data = 1,
  Global = 2,
  Section = 3,
  Tag = 4,
  Table = 5,
};

enum : uint32_t {
  WASM_SYMBOL_UNDEFINED = 0x10,
  WASM_SYMBOL_BINDING_LOCAL = 0x02,
  WASM_SYMBOL_VISIBILITY_HIDDEN = 0x04,
  WASM_SYMBOL_EXPORTED = 0x20,
  WASM_SYMBOL_EXPLICIT_NAME = 0x40,
};

enum class LinkingSubsection : uint8_t {
  WASM_SEGMENT_INFO = 5,
  WASM_INIT_FUNCS = 6,
  WASM_COMDAT_INFO = 7,
  WASM_SYMBOL_TABLE = 8,
};

constexpr uint32_t wasmMetadataVersion = 2;

} // namespace mlir::wasmstack::wasm

#endif // LIB_TARGET_WASMSTACK_WASMBINARYCONSTANTS_H

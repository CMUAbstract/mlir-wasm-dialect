//===- GlobalInitializer.cpp - Constant initializer bytes -------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "GlobalInitializer.h"
#include "ConversionSupport/ConversionUtils.h"
#include "Diagnostics.h"
#include "WAMI/WAMIAttrs.h"
#include "WAMI/WAMIOps.h"

#include "llvm/ADT/STLExtras.h"

namespace mlir::cirtocore {

static FailureOr<SymbolAddress>
resolveSymbol(ConversionContext &context, StringRef sourceName, Location loc) {
  if (const FunctionSymbol *function = context.lookupFunction(sourceName))
    return SymbolAddress{function->coreName, /*isFunction=*/true, 0};
  if (context.lookupGlobalType(sourceName))
    return SymbolAddress{sourceName.str(), /*isFunction=*/false, 0};
  return unsupported(loc, "reference to undeclared symbol @" + sourceName);
}

/// Follows one index of a global view into `type` and advances `offset`.
/// Record indices count members, array indices count elements, and a scalar is
/// viewed as an array of itself.
static FailureOr<Type> stepInto(CIRLayout &layout, Type type, int64_t index,
                                int64_t &offset, Location loc) {
  if (auto record = dyn_cast<cir::RecordType>(type)) {
    if (index < 0 || static_cast<size_t>(index) >= record.getNumElements())
      return unsupported(loc, "global view index outside " + describe(type));
    offset += layout.memberOffset(record, index);
    return record.getElementType(index);
  }
  if (auto array = dyn_cast<cir::ArrayType>(type)) {
    Type element = array.getElementType();
    offset += index * static_cast<int64_t>(layout.sizeOf(element));
    return element;
  }
  if (isa<cir::IntType, cir::PointerType>(type)) {
    offset += index * static_cast<int64_t>(layout.sizeOf(type));
    return type;
  }
  return unsupported(loc, "global view index into " + describe(type));
}

FailureOr<SymbolAddress> resolveGlobalView(ConversionContext &context,
                                           cir::GlobalViewAttr view,
                                           Location loc) {
  StringRef sourceName = view.getSymbol().getValue();
  FailureOr<SymbolAddress> address = resolveSymbol(context, sourceName, loc);
  if (failed(address))
    return failure();
  ArrayAttr indices = view.getIndices();
  if (!indices || indices.empty())
    return address;
  if (address->isFunction)
    return unsupported(loc,
                       "global view with indices into function @" + sourceName);
  Type type = context.lookupGlobalType(sourceName);
  for (Attribute index : indices) {
    FailureOr<Type> element =
        stepInto(context.getLayout(), type, cast<IntegerAttr>(index).getInt(),
                 address->offset, loc);
    if (failed(element))
      return failure();
    type = *element;
  }
  return address;
}

FailureOr<SymbolAddress> resolveGlobalOffset(ConversionContext &context,
                                             cir::GlobalOffsetAttr globalOffset,
                                             Location loc) {
  FailureOr<SymbolAddress> address =
      resolveSymbol(context, globalOffset.getSymbol().getValue(), loc);
  if (failed(address))
    return failure();
  if (address->isFunction && globalOffset.getOffset() != 0)
    return unsupported(loc, "offset from a function address");
  address->offset = globalOffset.getOffset();
  return address;
}

bool SerializedInitializer::isZero() const {
  return relocations.empty() &&
         llvm::all_of(bytes, [](char byte) { return byte == 0; });
}

static constexpr uint64_t relocationSlotSize = 4;

namespace {

class InitializerSerializer {
public:
  InitializerSerializer(ConversionContext &context, Location loc)
      : context(context), layout(context.getLayout()), loc(loc) {}

  LogicalResult write(Attribute value, uint64_t offset);
  SerializedInitializer finish(uint64_t minimumSize);

private:
  void growTo(uint64_t size);
  void writeInteger(const APInt &value, uint64_t offset);
  void writeZeros(Type type, uint64_t offset);
  LogicalResult writeInt(cir::IntAttr value, uint64_t offset);
  LogicalResult writeFloat(cir::FPAttr value, uint64_t offset);
  LogicalResult writePointer(cir::ConstPtrAttr value, uint64_t offset);
  LogicalResult writeArray(cir::ConstArrayAttr value, uint64_t offset);
  LogicalResult writeRecord(cir::ConstRecordAttr value, uint64_t offset);
  LogicalResult writeComplex(cir::ConstComplexAttr value, uint64_t offset);
  LogicalResult writeVector(cir::ConstVectorAttr value, uint64_t offset);
  LogicalResult writeBits(ArrayAttr bits, uint64_t offset);
  LogicalResult writeElements(ArrayAttr elements, Type elementType,
                              uint64_t offset);
  LogicalResult writeAddress(FailureOr<SymbolAddress> target, Type slotType,
                             uint64_t offset);

  ConversionContext &context;
  CIRLayout &layout;
  Location loc;
  SerializedInitializer result;
};

} // namespace

void InitializerSerializer::growTo(uint64_t size) {
  if (result.bytes.size() < size)
    result.bytes.resize(size, '\0');
}

void InitializerSerializer::writeInteger(const APInt &value, uint64_t offset) {
  uint64_t byteCount = value.getBitWidth() / 8;
  growTo(offset + byteCount);
  for (uint64_t index = 0; index < byteCount; ++index)
    result.bytes[offset + index] =
        static_cast<char>(value.extractBitsAsZExtValue(8, index * 8));
}

void InitializerSerializer::writeZeros(Type type, uint64_t offset) {
  growTo(offset + layout.sizeOf(type));
}

LogicalResult InitializerSerializer::writeInt(cir::IntAttr value,
                                              uint64_t offset) {
  Type type = value.getType();
  unsigned storedBits = layout.accessSizeOf(type) * 8;
  APInt stored = isSignedInteger(type) ? value.getValue().sext(storedBits)
                                       : value.getValue().zext(storedBits);
  writeInteger(stored, offset);
  return success();
}

LogicalResult InitializerSerializer::writeFloat(cir::FPAttr value,
                                                uint64_t offset) {
  writeInteger(value.getValue().bitcastToAPInt(), offset);
  return success();
}

LogicalResult InitializerSerializer::writePointer(cir::ConstPtrAttr value,
                                                  uint64_t offset) {
  unsigned pointerBits = layout.sizeOf(value.getType()) * 8;
  writeInteger(value.getValue().getValue().zextOrTrunc(pointerBits), offset);
  return success();
}

LogicalResult InitializerSerializer::writeElements(ArrayAttr elements,
                                                   Type elementType,
                                                   uint64_t offset) {
  uint64_t elementSize = layout.sizeOf(elementType);
  for (auto [index, element] : llvm::enumerate(elements))
    if (failed(write(element, offset + index * elementSize)))
      return failure();
  return success();
}

LogicalResult InitializerSerializer::writeArray(cir::ConstArrayAttr value,
                                                uint64_t offset) {
  auto arrayType = cast<cir::ArrayType>(value.getType());
  writeZeros(arrayType, offset);
  if (auto text = dyn_cast<StringAttr>(value.getElts())) {
    StringRef characters = text.getValue();
    growTo(offset + characters.size());
    llvm::copy(characters, result.bytes.begin() + offset);
    return success();
  }
  return writeElements(cast<ArrayAttr>(value.getElts()),
                       arrayType.getElementType(), offset);
}

LogicalResult InitializerSerializer::writeRecord(cir::ConstRecordAttr value,
                                                 uint64_t offset) {
  auto record = cast<cir::RecordType>(value.getType());
  writeZeros(record, offset);
  ArrayAttr initializers = value.getMembers();
  if (record.isUnion()) {
    if (initializers.size() != 1)
      return unsupported(loc, "union initializer " + describe(value));
    return write(initializers[0], offset);
  }
  unsigned nextInitializer = 0;
  for (unsigned member = 0; member < record.getNumElements(); ++member) {
    if (!cir::memberOwnsBytes(record.getElementType(member)))
      continue;
    if (nextInitializer == initializers.size())
      break;
    if (failed(write(initializers[nextInitializer++],
                     offset + layout.memberOffset(record, member))))
      return failure();
  }
  if (nextInitializer != initializers.size())
    return unsupported(loc,
                       "record initializer with more values than members " +
                           describe(value));
  return success();
}

LogicalResult InitializerSerializer::writeComplex(cir::ConstComplexAttr value,
                                                  uint64_t offset) {
  Type elementType = cast<cir::ComplexType>(value.getType()).getElementType();
  if (failed(write(value.getReal(), offset)))
    return failure();
  return write(value.getImag(), offset + layout.sizeOf(elementType));
}

LogicalResult InitializerSerializer::writeVector(cir::ConstVectorAttr value,
                                                 uint64_t offset) {
  auto vectorType = cast<cir::VectorType>(value.getType());
  Type elementType = vectorType.getElementType();
  writeZeros(vectorType, offset);
  if (isa<cir::BoolType>(elementType))
    return writeBits(value.getElts(), offset);
  return writeElements(value.getElts(), elementType, offset);
}

LogicalResult InitializerSerializer::writeBits(ArrayAttr bits,
                                               uint64_t offset) {
  for (auto [index, bit] : llvm::enumerate(bits)) {
    auto boolean = dyn_cast<cir::BoolAttr>(bit);
    if (!boolean)
      return unsupported(loc, "initializer " + describe(bit) + " of one bit");
    if (boolean.getValue())
      result.bytes[offset + index / 8] |= 1 << (index % 8);
  }
  return success();
}

LogicalResult
InitializerSerializer::writeAddress(FailureOr<SymbolAddress> target,
                                    Type slotType, uint64_t offset) {
  if (failed(target))
    return failure();
  uint64_t slotSize = layout.sizeOf(slotType);
  if (slotSize < relocationSlotSize)
    return unsupported(loc, "symbol address stored in " + describe(slotType));
  growTo(offset + slotSize);
  result.relocations.push_back({offset, *target});
  return success();
}

LogicalResult InitializerSerializer::write(Attribute value, uint64_t offset) {
  if (auto integer = dyn_cast<cir::IntAttr>(value))
    return writeInt(integer, offset);
  if (auto boolean = dyn_cast<cir::BoolAttr>(value)) {
    writeInteger(APInt(8, boolean.getValue()), offset);
    return success();
  }
  if (auto floating = dyn_cast<cir::FPAttr>(value))
    return writeFloat(floating, offset);
  if (auto pointer = dyn_cast<cir::ConstPtrAttr>(value))
    return writePointer(pointer, offset);
  if (auto array = dyn_cast<cir::ConstArrayAttr>(value))
    return writeArray(array, offset);
  if (auto record = dyn_cast<cir::ConstRecordAttr>(value))
    return writeRecord(record, offset);
  if (auto complex = dyn_cast<cir::ConstComplexAttr>(value))
    return writeComplex(complex, offset);
  if (auto vector = dyn_cast<cir::ConstVectorAttr>(value))
    return writeVector(vector, offset);
  if (auto view = dyn_cast<cir::GlobalViewAttr>(value))
    return writeAddress(resolveGlobalView(context, view, loc), view.getType(),
                        offset);
  if (auto globalOffset = dyn_cast<cir::GlobalOffsetAttr>(value))
    return writeAddress(resolveGlobalOffset(context, globalOffset, loc),
                        globalOffset.getType(), offset);
  if (isa<cir::ZeroAttr, cir::UndefAttr, cir::PoisonAttr>(value)) {
    writeZeros(cast<TypedAttr>(value).getType(), offset);
    return success();
  }
  return unsupported(loc, "constant initializer " + describe(value));
}

SerializedInitializer InitializerSerializer::finish(uint64_t minimumSize) {
  growTo(minimumSize);
  llvm::sort(result.relocations, [](const InitializerRelocation &lhs,
                                    const InitializerRelocation &rhs) {
    return lhs.offset < rhs.offset;
  });
  return std::move(result);
}

FailureOr<SerializedInitializer>
serializeInitializer(ConversionContext &context, Attribute value,
                     Type objectType, Location loc) {
  InitializerSerializer serializer(context, loc);
  if (failed(serializer.write(value, 0)))
    return failure();
  return serializer.finish(context.getLayout().sizeOf(objectType));
}

static ArrayAttr createRelocations(OpBuilder &builder,
                                   const SerializedInitializer &initializer) {
  SmallVector<Attribute> relocations;
  for (const InitializerRelocation &relocation : initializer.relocations) {
    const SymbolAddress &target = relocation.target;
    relocations.push_back(wami::RelocationAttr::get(
        builder.getContext(), relocation.offset,
        target.isFunction ? wami::RelocationKind::Function
                          : wami::RelocationKind::Data,
        FlatSymbolRefAttr::get(builder.getContext(), target.symbol),
        target.offset));
  }
  return builder.getArrayAttr(relocations);
}

void createGlobalDefinition(OpBuilder &builder, Location loc,
                            const GlobalProperties &properties,
                            const SerializedInitializer &initializer) {
  bool isZero = initializer.isZero();
  wami::GlobalOp::create(
      builder, loc, properties.name,
      properties.isPrivate ? builder.getStringAttr("private") : StringAttr(),
      properties.isWeak, properties.isConstant, properties.isRetained,
      /*external=*/false, builder.getI64IntegerAttr(initializer.bytes.size()),
      builder.getI64IntegerAttr(properties.alignment),
      properties.section.empty() ? StringAttr()
                                 : builder.getStringAttr(properties.section),
      isZero ? StringAttr() : builder.getStringAttr(initializer.bytes),
      initializer.relocations.empty() ? ArrayAttr()
                                      : createRelocations(builder, initializer),
      /*aliasee=*/FlatSymbolRefAttr());
}

} // namespace mlir::cirtocore

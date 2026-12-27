//===- WasmABI.cpp - wasm32 C ABI lowering ----------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the wasm32 C ABI classification of the values in
// function signatures, as clang implements it for targets without SIMD support.
//
//===----------------------------------------------------------------------===//

#include "WasmABI.h"
#include "../CIRToCoreTypeConverter.h"
#include "../Diagnostics.h"
#include "RecordABI.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

namespace mlir::cirtocore {

/// Functions with more parameters cannot be instantiated by any JavaScript
/// engine: this is a limit of the WebAssembly JavaScript interface.
static constexpr unsigned maxWasmParameterCount = 1000;

unsigned ValuePassing::valueCount() const {
  if (!abiType)
    return 0;
  return kind == PassingKind::Lanes ? vectorType.getFixedSize() : 1;
}

static unsigned getCarrierWidth(unsigned width) {
  if (width <= 32)
    return 32;
  if (width <= 64)
    return 64;
  return maxIntegerWidth;
}

FailureOr<ValuePassing> WasmABI::classifyScalar(Type type, Location loc) const {
  MLIRContext *context = type.getContext();
  if (isa<cir::BoolType>(type))
    return ValuePassing{PassingKind::Extend, type,
                        IntegerType::get(context, 32), false};
  if (auto integer = dyn_cast<cir::IntType>(type)) {
    if (integer.getWidth() > maxIntegerWidth)
      return unsupported(loc, "integer type " + describe(type) +
                                  " in a function signature");
    unsigned carrierWidth = getCarrierWidth(integer.getWidth());
    PassingKind kind = carrierWidth == integer.getWidth() ? PassingKind::Direct
                                                          : PassingKind::Extend;
    return ValuePassing{kind, type, IntegerType::get(context, carrierWidth),
                        integer.isSigned()};
  }
  Type converted = typeConverter.convertType(type);
  if (!converted)
    return unsupported(loc,
                       "type " + describe(type) + " in a function signature");
  return ValuePassing{PassingKind::Direct, type, converted, false};
}

/// Returns the type of the access that covers a scalar of `size` bytes, the
/// size of an integer or floating-point wami access.
static Type getMemoryType(Type abiType, uint64_t size) {
  if (isa<IntegerType>(abiType))
    return IntegerType::get(abiType.getContext(), size * 8);
  return abiType;
}

FailureOr<ValuePassing>
WasmABI::classifyUnwrapped(Type sourceType, Type element, Location loc) const {
  FailureOr<ValuePassing> passing = classifyScalar(element, loc);
  if (failed(passing))
    return failure();
  passing->kind = PassingKind::Unwrap;
  passing->sourceType = sourceType;
  passing->memoryType = getMemoryType(passing->abiType, layout.sizeOf(element));
  return passing;
}

/// LLVM splits a vector argument into its lanes if the target has no vector
/// registers.
FailureOr<ValuePassing> WasmABI::classifyLanes(Type sourceType,
                                               cir::VectorType vector,
                                               Location loc) const {
  if (vector.isScalable())
    return unsupported(loc, "scalable vector " + describe(vector) +
                                " in a function signature");
  FailureOr<ValuePassing> lane = classifyScalar(vector.getElementType(), loc);
  if (failed(lane))
    return failure();
  ValuePassing passing{PassingKind::Lanes, sourceType, lane->abiType,
                       lane->signExtend};
  passing.vectorType = vector;
  return passing;
}

static ValuePassing classifyIndirect(Type type) {
  Type addressType = CIRToCoreTypeConverter::getAddressType(type.getContext());
  return ValuePassing{PassingKind::Indirect, type, addressType, false};
}

FailureOr<ValuePassing>
WasmABI::classifyObject(Type sourceType, Type viewedType, Location loc) const {
  if (auto vector = dyn_cast<cir::VectorType>(viewedType))
    return classifyLanes(sourceType, vector, loc);
  if (!isAggregateType(viewedType))
    return classifyUnwrapped(sourceType, viewedType, loc);
  if (auto record = dyn_cast<cir::RecordType>(viewedType)) {
    // C allows incomplete types only in signatures of functions that the module
    // neither defines nor calls, so nothing depends on their classification.
    if (record.isIncomplete() || isEmptyRecord(record))
      return ValuePassing{PassingKind::Ignore, sourceType, Type(), false};
    if (Type element = getSingleElement(record, layout)) {
      if (auto vector = dyn_cast<cir::VectorType>(element))
        return classifyLanes(sourceType, vector, loc);
      return classifyUnwrapped(sourceType, element, loc);
    }
  }
  return classifyIndirect(sourceType);
}

/// ClangIR gives an `_Atomic` record the type of its value. Clang never looks
/// into one to classify it.
static bool isAtomicRecord(Type type, bool isAtomic) {
  return isAtomic && isa<cir::RecordType>(type);
}

FailureOr<ValuePassing> WasmABI::classifyArgument(Type type, bool isAtomic,
                                                  Location loc) const {
  if (isAtomicRecord(type, isAtomic))
    return classifyIndirect(type);
  auto record = dyn_cast<cir::RecordType>(type);
  if (record && layout.isTransparentUnion(record))
    return classifyObject(type, record.getElementType(0), loc);
  return classifyValue(type, loc);
}

FailureOr<ValuePassing> WasmABI::classifyValue(Type type, Location loc) const {
  if (isAggregateType(type))
    return classifyObject(type, type, loc);
  return classifyScalar(type, loc);
}

/// The callee reads a transparent union out of the buffer like any other
/// union, so the caller must not pass it as its first member either.
FailureOr<ValuePassing> WasmABI::classifyVariadicArgument(Type type,
                                                          Location loc) const {
  return classifyValue(type, loc);
}

static bool needsTwoWasmValues(Type abiType) {
  if (auto integer = dyn_cast<IntegerType>(abiType))
    return integer.getWidth() > 64;
  return isa<Float128Type>(abiType);
}

FailureOr<ValuePassing> WasmABI::classifyResult(Type type, bool isAtomic,
                                                Location loc) const {
  if (isa<cir::VoidType>(type))
    return ValuePassing{PassingKind::Ignore, type, Type(), false};
  if (isAtomicRecord(type, isAtomic))
    return ValuePassing{PassingKind::SRet, type, Type(), false};
  FailureOr<ValuePassing> passing = classifyValue(type, loc);
  if (failed(passing) || passing->kind == PassingKind::Ignore)
    return passing;
  if (passing->kind == PassingKind::Indirect || passing->valueCount() > 1 ||
      needsTwoWasmValues(passing->abiType))
    return ValuePassing{PassingKind::SRet, type, Type(), false};
  return passing;
}

/// Whether the value at `index` was declared `_Atomic`. `attributes` can be
/// null or, for a call with surplus arguments, longer than the signature.
static bool isDeclaredAtomic(ArrayAttr attributes, size_t index) {
  if (!attributes || index >= attributes.size())
    return false;
  auto dictionary = dyn_cast<DictionaryAttr>(attributes[index]);
  return dictionary &&
         dictionary.contains(cir::CIRDialect::getAtomicAlignAttrName());
}

FailureOr<LoweredSignature>
WasmABI::lowerSignature(cir::FuncType type,
                        const SignatureAttributes &attributes,
                        Location loc) const {
  MLIRContext *context = type.getContext();
  Type addressType = CIRToCoreTypeConverter::getAddressType(context);
  LoweredSignature signature;
  signature.isVariadic = type.isVarArg();

  FailureOr<ValuePassing> result = classifyResult(
      type.getReturnType(), isDeclaredAtomic(attributes.results, 0), loc);
  if (failed(result))
    return failure();
  signature.result = *result;

  SmallVector<Type> coreParameters;
  if (signature.returnsThroughPointer())
    coreParameters.push_back(addressType);
  for (auto [index, parameterType] : llvm::enumerate(type.getInputs())) {
    FailureOr<ValuePassing> parameter = classifyArgument(
        parameterType, isDeclaredAtomic(attributes.parameters, index), loc);
    if (failed(parameter))
      return failure();
    signature.parameters.push_back(*parameter);
    coreParameters.append(parameter->valueCount(), parameter->abiType);
  }
  if (signature.isVariadic)
    coreParameters.push_back(addressType);
  unsigned wasmParameterCount =
      coreParameters.size() +
      llvm::count_if(coreParameters, needsTwoWasmValues);
  if (wasmParameterCount > maxWasmParameterCount)
    return unsupported(loc, "function signature with " +
                                Twine(wasmParameterCount) +
                                " wasm parameters, of which engines accept " +
                                Twine(maxWasmParameterCount));

  SmallVector<Type> coreResults;
  if (signature.result.abiType)
    coreResults.push_back(signature.result.abiType);
  signature.coreType = FunctionType::get(context, coreParameters, coreResults);
  return signature;
}

} // namespace mlir::cirtocore

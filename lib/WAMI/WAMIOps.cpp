//===- WAMIOps.cpp - WAMI dialect operations --------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "WAMI/WAMIOps.h"
#include "WAMI/WAMIAttrs.h"
#include "WAMI/WAMIDialect.h"
#include "WAMI/WAMITypes.h"
#include "WasmNumericTypes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringSet.h"

using namespace mlir;
using namespace mlir::wami;

static LogicalResult verifyTypeSequence(StringRef what, TypeRange actual,
                                        TypeRange expected, Operation *op) {
  if (actual.size() != expected.size()) {
    return op->emitError(what)
           << " arity mismatch: expected " << expected.size() << " but got "
           << actual.size();
  }

  for (auto [idx, actualType, expectedType] :
       llvm::enumerate(actual, expected)) {
    if (actualType != expectedType) {
      return op->emitError(what)
             << " type mismatch at index " << idx << ": expected "
             << expectedType << " but got " << actualType;
    }
  }

  return success();
}

/// Resolves `ref` to a SymbolOpT and returns the function type it declares.
/// The symbol op may not have been verified yet when its user is, so its
/// attributes are checked here rather than read through generated accessors.
template <typename SymbolOpT>
static FailureOr<FunctionType>
resolveFunctionTypeSymbol(Operation *op, FlatSymbolRefAttr ref,
                          StringRef context, StringRef symbolKind) {
  StringRef symbolOpName = SymbolOpT::getOperationName();
  auto symbolOp = SymbolTable::lookupNearestSymbolFrom<SymbolOpT>(op, ref);
  if (!symbolOp) {
    op->emitError(context) << ": unknown " << symbolOpName << " symbol " << ref;
    return failure();
  }

  auto typeAttr = symbolOp->template getAttrOfType<TypeAttr>("type");
  if (!typeAttr) {
    op->emitError(context) << ": " << symbolOpName << " " << ref
                           << " missing 'type' attribute";
    return failure();
  }

  auto fnType = dyn_cast<FunctionType>(typeAttr.getValue());
  if (!fnType) {
    op->emitError(context) << ": expected function type for " << symbolKind
                           << ref;
    return failure();
  }
  return fnType;
}

static FailureOr<FunctionType>
resolveTypeFuncSymbol(Operation *op, FlatSymbolRefAttr ref, StringRef context) {
  return resolveFunctionTypeSymbol<TypeFuncOp>(op, ref, context, "");
}

static FailureOr<FunctionType>
resolveTagSignature(Operation *op, FlatSymbolRefAttr ref, StringRef context) {
  return resolveFunctionTypeSymbol<TagOp>(op, ref, context, "tag ");
}

static FailureOr<FunctionType>
resolveContSignature(Operation *op, FlatSymbolRefAttr ref, StringRef context) {
  auto contType = SymbolTable::lookupNearestSymbolFrom<TypeContOp>(op, ref);
  if (!contType) {
    op->emitError(context) << ": unknown wami.type.cont symbol " << ref;
    return failure();
  }

  // Not getFuncTypeAttr(): the wami.type.cont may not have been verified yet.
  auto funcTypeRef = contType->getAttrOfType<FlatSymbolRefAttr>("func_type");
  if (!funcTypeRef) {
    op->emitError(context) << ": wami.type.cont " << ref
                           << " missing 'func_type' attribute";
    return failure();
  }

  return resolveTypeFuncSymbol(op, funcTypeRef, context);
}

static FailureOr<FunctionType>
resolveFuncRefSignature(Operation *op, FuncRefType funcRef, StringRef context) {
  FlatSymbolRefAttr funcRefSym = funcRef.getFuncName();
  Operation *funcSym = SymbolTable::lookupNearestSymbolFrom(op, funcRefSym);
  if (!funcSym) {
    op->emitError(context) << ": unknown function symbol " << funcRefSym;
    return failure();
  }

  if (auto funcOp = dyn_cast<wasmssa::FuncOp>(funcSym))
    return funcOp.getFunctionType();
  if (auto importOp = dyn_cast<wasmssa::FuncImportOp>(funcSym))
    return importOp.getType();
  if (auto aliasOp = dyn_cast<FuncAliasOp>(funcSym))
    return aliasOp.getFunctionType();

  op->emitError(context) << ": symbol " << funcRefSym
                         << " is not a wasmssa.func or wasmssa.import_func";
  return failure();
}

static LogicalResult verifyContValueType(Operation *op, ContType contValueType,
                                         FlatSymbolRefAttr expectedSym,
                                         StringRef context,
                                         bool requireNonNull) {
  if (requireNonNull && contValueType.getNullable())
    return op->emitError(context) << " requires non-null continuation";

  if (contValueType.getTypeName() != expectedSym) {
    return op->emitError(context)
           << ": continuation value type " << contValueType
           << " does not match symbol " << expectedSym;
  }
  return success();
}

static unsigned countEnclosingStructuredLabels(Operation *op) {
  unsigned depth = 0;
  for (Operation *parent = op->getParentOp(); parent;
       parent = parent->getParentOp()) {
    if (isa<wasmssa::BlockOp, wasmssa::LoopOp, wasmssa::IfOp>(parent))
      ++depth;
  }
  return depth;
}

static LogicalResult verifyResumeHandlers(Operation *op, ArrayAttr handlers,
                                          StringRef context) {
  llvm::StringSet<> seenTags;
  unsigned labelDepth = countEnclosingStructuredLabels(op);

  for (Attribute handlerAttr : handlers) {
    auto onLabel = dyn_cast<OnLabelHandlerAttr>(handlerAttr);
    auto onSwitch = dyn_cast<OnSwitchHandlerAttr>(handlerAttr);
    if (!onLabel && !onSwitch) {
      return op->emitError(
          "handlers must contain #wami.on_label or #wami.on_switch attributes");
    }

    FlatSymbolRefAttr tagRef = onLabel ? onLabel.getTag() : onSwitch.getTag();
    if (!seenTags.insert(tagRef.getValue()).second)
      return op->emitError("duplicate handler tag ") << tagRef;

    if (onLabel) {
      int64_t level = onLabel.getLevel();
      if (level < 0)
        return op->emitError("on_label level must be non-negative");
      if (static_cast<uint64_t>(level) >= labelDepth) {
        return op->emitError("on_label level ")
               << level << " exceeds enclosing structured label depth "
               << labelDepth;
      }
    }

    FailureOr<FunctionType> tagSig = resolveTagSignature(op, tagRef, context);
    if (failed(tagSig))
      return failure();
    if (onSwitch && !tagSig->getInputs().empty())
      return op->emitError("on_switch handler tag must have empty inputs");
  }

  return success();
}

LogicalResult TypeContOp::verify() {
  if (failed(resolveTypeFuncSymbol(*this, getFuncTypeAttr(), "type.cont")))
    return failure();
  return success();
}

LogicalResult wami::ReturnOp::verify() {
  auto function = (*this)->getParentOfType<FunctionOpInterface>();
  if (!function)
    return emitOpError("must be inside a function");
  return verifyTypeSequence("result", getResults().getTypes(),
                            function.getResultTypes(), *this);
}

LogicalResult RefNullOp::verify() {
  if (auto contTy = dyn_cast<ContType>(getResult().getType());
      contTy && !contTy.getNullable()) {
    return emitOpError(
        "ref.null for continuation requires nullable continuation type");
  }

  return success();
}

LogicalResult ContNewOp::verify() {
  FlatSymbolRefAttr contTypeRef = getContTypeAttr();
  FailureOr<FunctionType> contSig =
      resolveContSignature(*this, contTypeRef, "cont.new");
  if (failed(contSig))
    return failure();

  FailureOr<FunctionType> funcSig =
      resolveFuncRefSignature(*this, getFunc().getType(), "cont.new");
  if (failed(funcSig))
    return failure();

  if (*funcSig != *contSig)
    return emitOpError("funcref signature does not match continuation type");

  ContType resultContTy = getResult().getType();
  if (resultContTy.getNullable())
    return emitOpError("cont.new result must be non-null continuation");

  if (resultContTy.getTypeName() != contTypeRef) {
    return emitOpError("result continuation type symbol ")
           << resultContTy.getTypeName()
           << " does not match cont_type attribute " << contTypeRef;
  }

  return success();
}

LogicalResult ContBindOp::verify() {
  FlatSymbolRefAttr srcRef = getSrcContTypeAttr();
  FlatSymbolRefAttr dstRef = getDstContTypeAttr();
  FailureOr<FunctionType> srcSig =
      resolveContSignature(*this, srcRef, "cont.bind source");
  FailureOr<FunctionType> dstSig =
      resolveContSignature(*this, dstRef, "cont.bind destination");
  if (failed(srcSig) || failed(dstSig))
    return failure();

  if (failed(verifyContValueType(*this, getCont().getType(), srcRef,
                                 "cont.bind", /*requireNonNull=*/true)))
    return failure();

  ContType resultContTy = getResult().getType();
  if (resultContTy.getNullable())
    return emitOpError("cont.bind result must be non-null continuation");
  if (resultContTy.getTypeName() != dstRef) {
    return emitOpError("result continuation symbol ")
           << resultContTy.getTypeName() << " does not match dst_cont_type "
           << dstRef;
  }

  TypeRange boundArgTypes = getBoundArgs().getTypes();
  ArrayRef<Type> srcInputs = srcSig->getInputs();
  ArrayRef<Type> dstInputs = dstSig->getInputs();

  if (srcInputs.size() != boundArgTypes.size() + dstInputs.size()) {
    return emitOpError("source continuation input arity must equal "
                       "bound_args + destination input arity");
  }
  ArrayRef<Type> boundInputTypes = srcInputs.take_front(boundArgTypes.size());
  ArrayRef<Type> remainingInputTypes =
      srcInputs.drop_front(boundArgTypes.size());

  for (auto [idx, argType, expectedType] :
       llvm::enumerate(boundArgTypes, boundInputTypes)) {
    if (argType != expectedType) {
      return emitOpError("bound argument type mismatch at index ")
             << idx << ": expected " << expectedType << " but got " << argType;
    }
  }

  for (auto [idx, dstTy, expectedType] :
       llvm::enumerate(dstInputs, remainingInputTypes)) {
    if (dstTy != expectedType) {
      return emitOpError("destination continuation input type mismatch at "
                         "index ")
             << idx << ": expected " << expectedType << " but got " << dstTy;
    }
  }

  return verifyTypeSequence("continuation result types", dstSig->getResults(),
                            srcSig->getResults(), *this);
}

LogicalResult SuspendOp::verify() {
  FailureOr<FunctionType> tagType =
      resolveTagSignature(*this, getTagAttr(), "suspend");
  if (failed(tagType))
    return failure();

  if (failed(verifyTypeSequence("suspend payload types",
                                getPayload().getTypes(), tagType->getInputs(),
                                *this)))
    return failure();

  return verifyTypeSequence("suspend result types", getResultTypes(),
                            tagType->getResults(), *this);
}

LogicalResult ResumeOp::verify() {
  FailureOr<FunctionType> contSig =
      resolveContSignature(*this, getContTypeAttr(), "resume");
  if (failed(contSig))
    return failure();

  if (failed(verifyContValueType(*this, getCont().getType(), getContTypeAttr(),
                                 "resume", /*requireNonNull=*/false)))
    return failure();

  if (failed(verifyTypeSequence("resume argument types", getArgs().getTypes(),
                                contSig->getInputs(), *this)))
    return failure();

  if (failed(verifyTypeSequence("resume result types", getResultTypes(),
                                contSig->getResults(), *this)))
    return failure();

  return verifyResumeHandlers(*this, getHandlers(), "resume handler");
}

LogicalResult BarrierOp::verifyRegions() {
  auto yieldOp = dyn_cast<BarrierYieldOp>(getBody().front().getTerminator());
  if (!yieldOp)
    return emitOpError("barrier body must terminate with wami.barrier.yield");

  return verifyTypeSequence("barrier yield types",
                            yieldOp.getValues().getTypes(), getResultTypes(),
                            *this);
}

/// A volatile load reports a write as well, which keeps it from being removed
/// or merged with another load.
static void
getLoadEffects(bool isVolatile,
               SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  effects.emplace_back(MemoryEffects::Read::get());
  if (isVolatile)
    effects.emplace_back(MemoryEffects::Write::get());
}

LogicalResult LoadOp::verify() {
  if (getSignExtend() && !getMemoryType())
    return emitOpError("'signed' requires a memory type");
  return success();
}

void LoadOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  getLoadEffects(getIsVolatile(), effects);
}

void ScalarLoadOp::getEffects(
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  getLoadEffects(getIsVolatile(), effects);
}

Value mlir::wami::createLoad(OpBuilder &builder, Location loc, Type type,
                             Value address, std::optional<uint64_t> alignment,
                             bool isVolatile) {
  if (isWasmNumericType(type))
    return LoadOp::create(builder, loc, type, address, alignment, isVolatile);
  return ScalarLoadOp::create(builder, loc, type, address, alignment,
                              isVolatile);
}

void mlir::wami::createStore(OpBuilder &builder, Location loc, Value address,
                             Value value, std::optional<uint64_t> alignment,
                             bool isVolatile) {
  if (isWasmNumericType(value.getType()))
    StoreOp::create(builder, loc, address, value, alignment, isVolatile);
  else
    ScalarStoreOp::create(builder, loc, address, value, alignment, isVolatile);
}

static bool isFunctionSymbol(Operation *symbol) {
  return isa_and_nonnull<func::FuncOp, wasmssa::FuncOp, wasmssa::FuncImportOp,
                         FuncAliasOp>(symbol);
}

static bool isDataSymbol(Operation *symbol) {
  return isa_and_nonnull<GlobalOp>(symbol);
}

static LogicalResult verifyAddendFitsInI32(Operation *op, int64_t addend) {
  if (!llvm::isInt<32>(addend))
    return op->emitOpError("addend ") << addend << " does not fit in 32 bits";
  return success();
}

LogicalResult
SymbolAddressOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  Operation *symbol =
      symbolTable.lookupNearestSymbolFrom(getOperation(), getSymbolAttr());
  if (!isDataSymbol(symbol))
    return emitOpError() << getSymbolAttr()
                         << " does not reference a wami.global";
  return verifyAddendFitsInI32(*this, getSignedAddend());
}

LogicalResult
FuncAddressOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  Operation *symbol =
      symbolTable.lookupNearestSymbolFrom(getOperation(), getFunctionAttr());
  if (!isFunctionSymbol(symbol))
    return emitOpError() << getFunctionAttr()
                         << " does not reference a function";
  return success();
}

FunctionType CallIndirectOp::getCalleeType() {
  return FunctionType::get(getContext(), getArgs().getTypes(),
                           getResultTypes());
}

static constexpr int64_t relocationSlotSize = 4;

SmallVector<RelocationAttr> GlobalOp::getRelocationList() {
  SmallVector<RelocationAttr> relocations;
  if (ArrayAttr array = getRelocationsAttr())
    llvm::append_range(relocations, array.getAsRange<RelocationAttr>());
  return relocations;
}

static bool describesObject(GlobalOp global) {
  return global.getSize() || global.getAlignment() || global.getSection() ||
         global.getInitializer() || global.getRelocations() ||
         global.getRetain();
}

static LogicalResult verifyGlobalDeclaration(GlobalOp global) {
  if (describesObject(global))
    return global.emitOpError(
        "external declaration must not have size, alignment, section, "
        "initializer, relocations or retain");
  return success();
}

static LogicalResult verifyGlobalAlias(GlobalOp global) {
  if (global.isDeclaration())
    return global.emitOpError("alias must not be external");
  if (describesObject(global))
    return global.emitOpError("alias must not have size, alignment, section, "
                              "initializer, relocations or retain");
  return success();
}

static LogicalResult verifyRelocationSlots(GlobalOp global, int64_t size) {
  int64_t firstFreeOffset = 0;
  for (RelocationAttr relocation : global.getRelocationList()) {
    int64_t offset = relocation.getOffset();
    if (offset < 0 || offset > size - relocationSlotSize)
      return global.emitOpError("relocation slot at offset ")
             << offset << " does not fit in " << size << " bytes";
    if (offset < firstFreeOffset)
      return global.emitOpError("relocation at offset ")
             << offset
             << " overlaps or precedes the previous relocation; slots must be "
                "listed by ascending offset";
    firstFreeOffset = offset + relocationSlotSize;
  }
  return success();
}

static LogicalResult verifyGlobalDefinition(GlobalOp global) {
  if (!global.getSize() || !global.getAlignment())
    return global.emitOpError("definition requires 'size' and 'align'");
  if (global.getSection() && global.getSection()->empty())
    return global.emitOpError("section name must not be empty");
  int64_t size = *global.getSize();

  std::optional<StringRef> initializer = global.getInitializer();
  if (initializer && static_cast<int64_t>(initializer->size()) != size)
    return global.emitOpError("initializer has ")
           << initializer->size() << " bytes but 'size' is " << size;
  if (global.getRelocations() && !initializer)
    return global.emitOpError("relocations require an initializer");
  return verifyRelocationSlots(global, size);
}

LogicalResult GlobalOp::verify() {
  if (getVisibility() == SymbolTable::Visibility::Nested)
    return emitOpError("visibility must be public or private");
  if (getWeak() && isPrivate() && !isDeclaration())
    return emitOpError("private (local) definition cannot have weak binding");
  if (isAlias())
    return verifyGlobalAlias(*this);
  return isDeclaration() ? verifyGlobalDeclaration(*this)
                         : verifyGlobalDefinition(*this);
}

static LogicalResult verifyRelocationTarget(GlobalOp global,
                                            RelocationAttr relocation,
                                            Operation *symbol) {
  switch (relocation.getKind()) {
  case RelocationKind::Data:
    if (!isDataSymbol(symbol))
      return global.emitOpError("data relocation target ")
             << relocation.getSymbol() << " does not reference a wami.global";
    return verifyAddendFitsInI32(global, relocation.getAddend());
  case RelocationKind::Function:
    if (!isFunctionSymbol(symbol))
      return global.emitOpError("function relocation target ")
             << relocation.getSymbol() << " does not reference a function";
    if (relocation.getAddend() != 0)
      return global.emitOpError("function relocation must have addend 0");
    return success();
  }
  llvm_unreachable("unknown relocation kind");
}

static LogicalResult verifyAliasTarget(GlobalOp alias,
                                       SymbolTableCollection &symbolTable) {
  auto target = symbolTable.lookupNearestSymbolFrom<GlobalOp>(
      alias, alias.getAliaseeAttr());
  if (!target || target.isDeclaration() || target.isAlias())
    return alias.emitOpError("alias target ")
           << alias.getAliaseeAttr()
           << " does not reference the definition of a wami.global";
  return success();
}

LogicalResult GlobalOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  if (isAlias())
    return verifyAliasTarget(*this, symbolTable);
  for (RelocationAttr relocation : getRelocationList()) {
    Operation *symbol = symbolTable.lookupNearestSymbolFrom(
        getOperation(), relocation.getSymbol());
    if (failed(verifyRelocationTarget(*this, relocation, symbol)))
      return failure();
  }
  return success();
}

LogicalResult FuncAliasOp::verify() {
  if (getLocal() && getWeak())
    return emitOpError("cannot be both local and weak");
  return success();
}

/// The target may still be a func.func while wami-convert-func runs; its type
/// is then not yet comparable with the converted type of the alias.
LogicalResult
FuncAliasOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  Operation *target =
      symbolTable.lookupNearestSymbolFrom(getOperation(), getAliaseeAttr());
  if (auto function = dyn_cast_if_present<func::FuncOp>(target))
    if (!function.isDeclaration())
      return success();
  auto function = dyn_cast_if_present<wasmssa::FuncOp>(target);
  if (!function)
    return emitOpError("alias target ")
           << getAliaseeAttr() << " does not reference a function definition";
  if (function.getFunctionType() != getFunctionType())
    return emitOpError("has type ")
           << getFunctionType() << " but its target " << getAliaseeAttr()
           << " has type " << function.getFunctionType();
  return success();
}

LogicalResult TagOp::verify() {
  if (getExternal() && getExportName())
    return emitOpError("an external tag cannot be exported");
  return success();
}

LogicalResult TryOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  auto tag = symbolTable.lookupNearestSymbolFrom<TagOp>(*this, getTagAttr());
  if (!tag)
    return emitOpError("unknown wami.tag symbol ") << getTagAttr();
  if (tag.getType().getNumResults() != 0)
    return emitOpError("the tag of an exception must not have results");
  if (getBody().getNumArguments() != 0)
    return emitOpError("body must not have arguments");
  return verifyTypeSequence("handler argument", getHandler().getArgumentTypes(),
                            tag.getType().getInputs(), *this);
}

LogicalResult TryYieldOp::verify() {
  return verifyTypeSequence(
      "try.yield", getValues().getTypes(),
      cast<TryOp>((*this)->getParentOp()).getResultTypes(), *this);
}

static void parseOptionalFlag(OpAsmParser &parser, StringRef keyword,
                              UnitAttr &flag) {
  if (succeeded(parser.parseOptionalKeyword(keyword)))
    flag = parser.getBuilder().getUnitAttr();
}

static ParseResult parseGlobalHeader(OpAsmParser &parser,
                                     StringAttr &visibility, UnitAttr &weak,
                                     UnitAttr &constant, UnitAttr &retain,
                                     StringAttr &symName) {
  StringRef visibilityKeyword;
  if (succeeded(parser.parseOptionalKeyword(&visibilityKeyword,
                                            {"public", "private"})))
    visibility = parser.getBuilder().getStringAttr(visibilityKeyword);
  parseOptionalFlag(parser, "weak", weak);
  parseOptionalFlag(parser, "constant", constant);
  parseOptionalFlag(parser, "retain", retain);
  return parser.parseSymbolName(symName);
}

static void printGlobalHeader(OpAsmPrinter &printer, Operation *,
                              StringAttr visibility, UnitAttr weak,
                              UnitAttr constant, UnitAttr retain,
                              StringAttr symName) {
  if (visibility)
    printer << visibility.getValue() << ' ';
  if (weak)
    printer << "weak ";
  if (constant)
    printer << "constant ";
  if (retain)
    printer << "retain ";
  printer.printSymbolName(symName.getValue());
}

// Included last: the generated parser and printer of wami.global call the
// static helpers above.
#define GET_OP_CLASSES
#include "WAMI/WAMIOps.cpp.inc"

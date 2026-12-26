//===- LowerSetjmp.cpp - Lower setjmp to exception handling -----*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Transforms/TransformsPasses.h"
#include "WAMI/WAMIOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::transforms {

#define GEN_PASS_DEF_LOWERSETJMP
#include "Transforms/TransformsPasses.h.inc"

static constexpr StringLiteral setjmpName = "setjmp";
static constexpr StringLiteral longjmpName = "longjmp";

/// The ABI of wasi-libc's libsetjmp. __wasm_longjmp throws the address of a
/// { jmp_buf *environment; int value; } under the tag.
namespace runtime {
static constexpr StringLiteral longjmpTag = "__c_longjmp";
static constexpr StringLiteral setjmp = "__wasm_setjmp";
static constexpr StringLiteral setjmpTest = "__wasm_setjmp_test";
static constexpr StringLiteral longjmp = "__wasm_longjmp";
static constexpr uint64_t thrownValueOffset = 4;
} // namespace runtime

/// Label __wasm_setjmp_test returns for a jmp_buf of another invocation; also
/// the label that starts a function body from its beginning.
static constexpr int32_t noLabel = 0;

static Value createI32(OpBuilder &builder, Location loc, int64_t value) {
  return arith::ConstantIntOp::create(builder, loc, value, /*width=*/32);
}

static Value createZero(OpBuilder &builder, Location loc, Type type) {
  return arith::ConstantOp::create(builder, loc,
                                   cast<TypedAttr>(builder.getZeroAttr(type)));
}

static Value createOffset(OpBuilder &builder, Location loc, Value address,
                          uint64_t offset) {
  return arith::AddIOp::create(builder, loc, address,
                               createI32(builder, loc, offset));
}

namespace {

/// Memory of the wrapper function that outlives the invocations of the body.
/// Its address identifies the invocation of the wrapper to the runtime and
/// must be unique among all active ones, so it is never empty.
class PersistentFrame {
public:
  uint64_t allocate(uint64_t slotSize, uint64_t slotAlignment) {
    uint64_t offset = llvm::alignTo(size, slotAlignment);
    size = offset + slotSize;
    alignment = std::max(alignment, slotAlignment);
    return offset;
  }

  uint64_t getSize() const { return std::max<uint64_t>(size, 1); }
  uint64_t getAlignment() const { return alignment; }

private:
  uint64_t size = 0;
  uint64_t alignment = 4;
};

/// Splits a function that calls setjmp into a body and a wrapper.
///
/// The body is the original function with three more parameters: the address
/// of the persistent frame, the label of the setjmp call to return from
/// (noLabel at first) and the value that call returns. The wrapper keeps the
/// name of the function. It runs the body in a try region and runs it again,
/// from the label found by the runtime, each time longjmp lands in it.
///
/// A new invocation of the body starts without the locals and the stack frame
/// of the interrupted one, so everything live across a setjmp call, including
/// each C variable, is kept in the persistent frame.
class SetjmpLowering {
public:
  SetjmpLowering(func::FuncOp function, ArrayRef<func::CallOp> setjmpCalls,
                 SymbolTable &symbols)
      : function(function), setjmpCalls(setjmpCalls), symbols(symbols),
        originalType(function.getFunctionType()) {}

  LogicalResult run() {
    hasDynamicAllocations =
        function
            .walk([](wami::DynamicAllocaOp) { return WalkResult::interrupt(); })
            .wasInterrupted();
    createEntry();
    moveStackSlotsToFrame();
    returnTwice();
    if (failed(keepLiveValuesInFrame()))
      return failure();
    createWrapper(outlineBody());
    return success();
  }

private:
  void createEntry() {
    Block *start = &function.getBody().front();
    entry = new Block();
    function.getBody().push_front(entry);
    for (BlockArgument argument : start->getArguments())
      argument.replaceAllUsesWith(
          entry->addArgument(argument.getType(), argument.getLoc()));
    start->eraseArguments(0, start->getNumArguments());

    Location loc = function.getLoc();
    Type i32 = IntegerType::get(function.getContext(), 32);
    frameAddress = entry->addArgument(i32, loc);
    resumedLabel = entry->addArgument(i32, loc);
    resumedValue = entry->addArgument(i32, loc);
    resumptionTargets.push_back(start);
  }

  void moveStackSlotsToFrame() {
    SmallVector<wami::AllocaOp> slots(function.getOps<wami::AllocaOp>());
    OpBuilder builder = OpBuilder::atBlockEnd(entry);
    for (wami::AllocaOp slot : slots) {
      uint64_t offset = frame.allocate(slot.getSize(), slot.getAlignment());
      slot.getResult().replaceAllUsesWith(
          createOffset(builder, slot.getLoc(), frameAddress, offset));
      slot.erase();
    }
  }

  /// Continues after each setjmp call either directly, with the value 0, or
  /// from the entry block, with the value given to longjmp.
  void returnTwice() {
    for (func::CallOp call : setjmpCalls)
      resumptionTargets.push_back(createResumption(call));

    SmallVector<int32_t> labels = llvm::to_vector(
        llvm::seq<int32_t>(noLabel + 1, resumptionTargets.size()));
    SmallVector<ValueRange> noOperands(labels.size());
    OpBuilder builder = OpBuilder::atBlockEnd(entry);
    cf::SwitchOp::create(builder, function.getLoc(), resumedLabel,
                         resumptionTargets.front(), ValueRange(), labels,
                         ArrayRef(resumptionTargets).drop_front(), noOperands);
  }

  Block *createResumption(func::CallOp call) {
    Location loc = call.getLoc();
    Block *continuation =
        call->getBlock()->splitBlock(std::next(call->getIterator()));
    call.getResult(0).replaceAllUsesWith(
        continuation->addArgument(call.getResult(0).getType(), loc));

    OpBuilder builder(call);
    Block *resumption = builder.createBlock(continuation);
    if (hasDynamicAllocations)
      keepDynamicAllocations(call, resumption);
    builder.setInsertionPointToEnd(resumption);
    cf::BranchOp::create(builder, loc, continuation, ValueRange{resumedValue});

    builder.setInsertionPoint(call);
    Value label = createI32(builder, loc, resumptionTargets.size());
    func::CallOp::create(builder, loc, runtime::setjmp, TypeRange(),
                         ValueRange{call.getOperand(0), label, frameAddress});
    Value directResult = createI32(builder, loc, 0);
    cf::BranchOp::create(builder, loc, continuation, ValueRange{directResult});
    call.erase();
    return resumption;
  }

  /// Every invocation of the body starts with the same stack pointer, so the
  /// one saved by an earlier invocation still delimits its allocations.
  void keepDynamicAllocations(func::CallOp call, Block *resumption) {
    Location loc = call.getLoc();
    uint64_t offset = frame.allocate(/*slotSize=*/4, /*slotAlignment=*/4);
    OpBuilder builder(call);
    Value stackPointer = wami::StackSaveOp::create(builder, loc);
    wami::StoreOp::create(builder, loc,
                          createOffset(builder, loc, frameAddress, offset),
                          stackPointer);
    builder.setInsertionPointToEnd(resumption);
    Value saved =
        wami::LoadOp::create(builder, loc, builder.getI32Type(),
                             createOffset(builder, loc, frameAddress, offset));
    wami::StackRestoreOp::create(builder, loc, saved);
  }

  /// The edges from the entry block bypass definitions that dominated all
  /// their uses before.
  LogicalResult keepLiveValuesInFrame() {
    DominanceInfo dominance(function);
    SmallVector<std::pair<Value, SmallVector<OpOperand *>>> bypassedValues;
    auto noteBypassedUses = [&](Value value) {
      SmallVector<OpOperand *> uses;
      for (OpOperand &use : value.getUses())
        if (!dominance.properlyDominates(value, use.getOwner()))
          uses.push_back(&use);
      if (!uses.empty())
        bypassedValues.push_back({value, std::move(uses)});
    };
    for (Block &block : function.getBody()) {
      llvm::for_each(block.getArguments(), noteBypassedUses);
      for (Operation &op : block)
        llvm::for_each(op.getResults(), noteBypassedUses);
    }

    for (auto &[value, uses] : bypassedValues)
      if (failed(keepInFrame(value, uses)))
        return failure();
    return success();
  }

  LogicalResult keepInFrame(Value value, ArrayRef<OpOperand *> uses) {
    Operation *definition = value.getDefiningOp();
    if (definition && definition->getNumOperands() == 0 &&
        isMemoryEffectFree(definition)) {
      for (OpOperand *use : uses)
        use->set(OpBuilder(use->getOwner())
                     .clone(*definition)
                     ->getResult(cast<OpResult>(value).getResultNumber()));
      return success();
    }

    Location loc = value.getLoc();
    Type type = value.getType();
    if (!type.isIntOrFloat())
      return emitError(loc) << "cannot keep a value of type " << type
                            << " across a setjmp call";
    uint64_t bits =
        std::max<uint64_t>(llvm::PowerOf2Ceil(type.getIntOrFloatBitWidth()), 8);
    Type memoryType = isa<IntegerType>(type)
                          ? IntegerType::get(type.getContext(), bits)
                          : type;
    uint64_t offset = frame.allocate(bits / 8, bits / 8);

    OpBuilder builder(value.getContext());
    builder.setInsertionPointAfterValue(value);
    Value stored = value;
    if (memoryType != type)
      stored = arith::ExtUIOp::create(builder, loc, memoryType, value);
    wami::createStore(builder, loc,
                      createOffset(builder, loc, frameAddress, offset), stored);

    for (OpOperand *use : uses) {
      builder.setInsertionPoint(use->getOwner());
      Value loaded =
          wami::createLoad(builder, loc, memoryType,
                           createOffset(builder, loc, frameAddress, offset));
      if (memoryType != type)
        loaded = arith::TruncIOp::create(builder, loc, type, loaded);
      use->set(loaded);
    }
    return success();
  }

  func::FuncOp outlineBody() {
    OpBuilder builder(function.getContext());
    auto body = func::FuncOp::create(
        builder, function.getLoc(), (function.getSymName() + ".setjmp").str(),
        builder.getFunctionType(entry->getArgumentTypes(),
                                originalType.getResults()));
    body.setPrivate();
    body.getBody().takeBody(function.getBody());
    symbols.insert(body, std::next(function->getIterator()));
    return body;
  }

  void createWrapper(func::FuncOp body) {
    Location loc = function.getLoc();
    Block *wrapperEntry = function.addEntryBlock();
    OpBuilder builder = OpBuilder::atBlockEnd(wrapperEntry);
    Type i32 = builder.getI32Type();
    Value persistentFrame = wami::AllocaOp::create(
        builder, loc, frame.getSize(), frame.getAlignment());
    Value stackPointer = wami::StackSaveOp::create(builder, loc);

    Region &region = function.getBody();
    Block *invoke =
        builder.createBlock(&region, region.end(), {i32, i32}, {loc, loc});
    Block *returned = builder.createBlock(&region, region.end());
    Block *thrown = builder.createBlock(&region, region.end());
    Block *resume = builder.createBlock(&region, region.end());
    Block *propagate = builder.createBlock(&region, region.end());

    builder.setInsertionPointToEnd(wrapperEntry);
    Value fromStart = createI32(builder, loc, noLabel);
    cf::BranchOp::create(builder, loc, invoke, {fromStart, fromStart});

    builder.setInsertionPointToEnd(invoke);
    SmallVector<Value> arguments(wrapperEntry->getArguments());
    arguments.push_back(persistentFrame);
    llvm::append_range(arguments, invoke->getArguments());
    wami::TryOp attempt = createAttempt(builder, body, arguments);
    Value exception = attempt.getResults().back();
    Value zero = createI32(builder, loc, 0);
    Value hasReturned = arith::CmpIOp::create(
        builder, loc, arith::CmpIPredicate::eq, exception, zero);
    cf::CondBranchOp::create(builder, loc, hasReturned, returned, thrown);

    builder.setInsertionPointToEnd(returned);
    func::ReturnOp::create(builder, loc, attempt.getResults().drop_back());

    builder.setInsertionPointToEnd(thrown);
    Value environment = wami::LoadOp::create(builder, loc, i32, exception);
    Value value = wami::LoadOp::create(
        builder, loc, i32,
        createOffset(builder, loc, exception, runtime::thrownValueOffset));
    Value label = func::CallOp::create(builder, loc, runtime::setjmpTest, i32,
                                       ValueRange{environment, persistentFrame})
                      .getResult(0);
    Value foreignJump = arith::CmpIOp::create(
        builder, loc, arith::CmpIPredicate::eq, label, fromStart);
    cf::CondBranchOp::create(builder, loc, foreignJump, propagate, resume);

    builder.setInsertionPointToEnd(resume);
    wami::StackRestoreOp::create(builder, loc, stackPointer);
    cf::BranchOp::create(builder, loc, invoke, {label, value});

    builder.setInsertionPointToEnd(propagate);
    func::CallOp::create(builder, loc, runtime::longjmp, TypeRange(),
                         ValueRange{environment, value});
    ub::UnreachableOp::create(builder, loc);
  }

  /// Calls the body; yields its results and 0, or placeholders and the address
  /// thrown by longjmp.
  wami::TryOp createAttempt(OpBuilder &builder, func::FuncOp body,
                            ArrayRef<Value> arguments) {
    Location loc = function.getLoc();
    Type i32 = builder.getI32Type();
    SmallVector<Type> yieldedTypes(originalType.getResults());
    yieldedTypes.push_back(i32);
    auto attempt =
        wami::TryOp::create(builder, loc, yieldedTypes, runtime::longjmpTag);

    OpBuilder::InsertionGuard guard(builder);
    builder.createBlock(&attempt.getBody());
    auto call = func::CallOp::create(builder, loc, body, arguments);
    SmallVector<Value> yielded(call.getResults());
    yielded.push_back(createI32(builder, loc, 0));
    wami::TryYieldOp::create(builder, loc, yielded);

    Block *handler = builder.createBlock(&attempt.getHandler(), {}, i32, loc);
    yielded.clear();
    for (Type type : originalType.getResults())
      yielded.push_back(createZero(builder, loc, type));
    yielded.push_back(handler->getArgument(0));
    wami::TryYieldOp::create(builder, loc, yielded);
    return attempt;
  }

  func::FuncOp function;
  ArrayRef<func::CallOp> setjmpCalls;
  SymbolTable &symbols;
  FunctionType originalType;
  bool hasDynamicAllocations = false;

  PersistentFrame frame;
  Block *entry = nullptr;
  Value frameAddress;
  Value resumedLabel;
  Value resumedValue;
  /// Indexed by label.
  SmallVector<Block *> resumptionTargets;
};

using CallsByFunction =
    llvm::MapVector<func::FuncOp, SmallVector<func::CallOp>>;

} // namespace

/// Returns null if the module does not use the C library's function `name`.
static FailureOr<func::FuncOp>
lookUpLibraryFunction(SymbolTable &symbols, StringRef name, FunctionType type) {
  auto function = symbols.lookup<func::FuncOp>(name);
  if (!function || !function.isDeclaration())
    return func::FuncOp();
  if (function.getFunctionType() != type)
    return function.emitError()
           << name << " is declared with type " << function.getFunctionType()
           << ", expected " << type;
  return function;
}

static LogicalResult declareRuntime(ModuleOp module, SymbolTable &symbols,
                                    StringRef name, FunctionType type) {
  if (Operation *existing = symbols.lookup(name)) {
    auto function = dyn_cast<func::FuncOp>(existing);
    if (!function || function.getFunctionType() != type)
      return existing->emitError()
             << name << " conflicts with a function of the setjmp runtime";
    return success();
  }
  auto declaration = func::FuncOp::create(module.getLoc(), name, type);
  declaration.setPrivate();
  symbols.insert(declaration, module.getBody()->begin());
  return success();
}

static LogicalResult declareSetjmpRuntime(ModuleOp module,
                                          SymbolTable &symbols) {
  OpBuilder builder = OpBuilder::atBlockBegin(module.getBody());
  Type i32 = builder.getI32Type();
  if (failed(declareRuntime(module, symbols, runtime::setjmp,
                            builder.getFunctionType({i32, i32, i32}, {}))) ||
      failed(declareRuntime(module, symbols, runtime::setjmpTest,
                            builder.getFunctionType({i32, i32}, i32))) ||
      failed(declareRuntime(module, symbols, runtime::longjmp,
                            builder.getFunctionType({i32, i32}, {}))))
    return failure();
  if (symbols.lookup<wami::TagOp>(runtime::longjmpTag))
    return success();
  builder.setInsertionPointToStart(module.getBody());
  symbols.insert(wami::TagOp::create(
      builder, module.getLoc(), runtime::longjmpTag, /*external=*/true,
      builder.getFunctionType(i32, {}), /*export_name=*/StringAttr()));
  return success();
}

static FailureOr<CallsByFunction> collectSetjmpCalls(ModuleOp module,
                                                     func::FuncOp setjmp) {
  std::optional<SymbolTable::UseRange> uses =
      SymbolTable::getSymbolUses(setjmp, module);
  if (!uses)
    return module.emitError("cannot enumerate the uses of setjmp");

  CallsByFunction callsByFunction;
  for (SymbolTable::SymbolUse use : *uses) {
    // ClangIR takes the address of a function to call it by another type.
    if (isOpTriviallyDead(use.getUser())) {
      use.getUser()->erase();
      continue;
    }
    auto call = dyn_cast<func::CallOp>(use.getUser());
    if (!call)
      return use.getUser()->emitError(
          "setjmp can only be called directly, its address has no meaning");
    auto function = dyn_cast<func::FuncOp>(call->getParentOp());
    if (!function)
      return call.emitError("setjmp must be lowered before control flow is "
                            "structured");
    callsByFunction[function].push_back(call);
  }
  return callsByFunction;
}

static LogicalResult lowerSetjmpCalls(ModuleOp module, SymbolTable &symbols) {
  Type i32 = IntegerType::get(module.getContext(), 32);
  FailureOr<func::FuncOp> declaration = lookUpLibraryFunction(
      symbols, setjmpName, FunctionType::get(module.getContext(), i32, i32));
  if (failed(declaration))
    return failure();
  if (!*declaration)
    return success();

  FailureOr<CallsByFunction> callsByFunction =
      collectSetjmpCalls(module, *declaration);
  if (failed(callsByFunction) || failed(declareSetjmpRuntime(module, symbols)))
    return failure();
  for (auto &[function, calls] : *callsByFunction)
    if (failed(SetjmpLowering(function, calls, symbols).run()))
      return failure();
  symbols.erase(*declaration);
  return success();
}

static LogicalResult redirectLongjmp(ModuleOp module, SymbolTable &symbols) {
  MLIRContext *context = module.getContext();
  Type i32 = IntegerType::get(context, 32);
  auto type = FunctionType::get(context, {i32, i32}, {});
  FailureOr<func::FuncOp> declaration =
      lookUpLibraryFunction(symbols, longjmpName, type);
  if (failed(declaration))
    return failure();
  if (!*declaration)
    return success();

  if (failed(declareRuntime(module, symbols, runtime::longjmp, type)) ||
      failed(SymbolTable::replaceAllSymbolUses(
          *declaration, StringAttr::get(context, runtime::longjmp), module)))
    return failure();
  symbols.erase(*declaration);
  return success();
}

namespace {

struct LowerSetjmp final : impl::LowerSetjmpBase<LowerSetjmp> {
  using LowerSetjmpBase::LowerSetjmpBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    SymbolTable symbols(module);
    if (failed(lowerSetjmpCalls(module, symbols)) ||
        failed(redirectLongjmp(module, symbols)))
      signalPassFailure();
  }
};

} // namespace

} // namespace mlir::transforms

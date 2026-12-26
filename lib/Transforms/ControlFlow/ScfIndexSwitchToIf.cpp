//===- ScfIndexSwitchToIf.cpp - scf.index_switch to scf.if ------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A switch becomes a chain of equality tests for a few cases and a binary
// search otherwise: the nesting depth of a chain grows with the number of cases
// and overflows recursive consumers of the IR as well as the code generators of
// WebAssembly engines.
//
// lift-cf-to-scf multiplexes every multi-exit construct through an
// scf.index_switch whose flag is `arith.index_castui %x : iN to index`.
// Comparing %x in iN instead of the index value keeps 64-bit flags exact on
// targets whose index type is narrower than 64 bits.
//
//===----------------------------------------------------------------------===//

#include "Transforms/TransformsPasses.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"

namespace mlir::transforms {

#define GEN_PASS_DEF_SCFINDEXSWITCHTOIF
#include "Transforms/TransformsPasses.h.inc"

namespace {

/// The value the case constants are compared against.
class Scrutinee {
public:
  static Scrutinee of(scf::IndexSwitchOp switchOp) {
    Value flag = switchOp.getArg();
    auto cast = flag.getDefiningOp<arith::IndexCastUIOp>();
    if (!cast)
      return {flag, std::nullopt};
    auto sourceType = dyn_cast<IntegerType>(cast.getIn().getType());
    if (!sourceType || sourceType.getWidth() > 64)
      return {flag, std::nullopt};
    return {cast.getIn(), sourceType.getWidth()};
  }

  bool canEqual(int64_t caseValue) const {
    if (!zeroExtendedFromWidth || *zeroExtendedFromWidth == 64)
      return true;
    return caseValue >= 0 &&
           static_cast<uint64_t>(caseValue) >> *zeroExtendedFromWidth == 0;
  }

  /// Whether unsigned comparison of case values as 64-bit integers agrees with
  /// the comparison of the scrutinee at run time. An index has a width that is
  /// not known here.
  bool hasKnownOrder() const { return zeroExtendedFromWidth.has_value(); }

  Scrutinee buildDistanceFrom(OpBuilder &builder, Location loc,
                              int64_t caseValue) const {
    if (caseValue == 0)
      return *this;
    Value constant = buildConstant(builder, loc, caseValue);
    return {arith::SubIOp::create(builder, loc, value, constant),
            zeroExtendedFromWidth};
  }

  Value buildCompare(OpBuilder &builder, Location loc,
                     arith::CmpIPredicate predicate, int64_t caseValue) const {
    Value constant = buildConstant(builder, loc, caseValue);
    return arith::CmpIOp::create(builder, loc, predicate, value, constant);
  }

private:
  Scrutinee(Value value, std::optional<unsigned> zeroExtendedFromWidth)
      : value(value), zeroExtendedFromWidth(zeroExtendedFromWidth) {}

  Value buildConstant(OpBuilder &builder, Location loc,
                      int64_t caseValue) const {
    return arith::ConstantOp::create(builder, loc, value.getType(),
                                     caseConstant(caseValue));
  }

  TypedAttr caseConstant(int64_t caseValue) const {
    Type type = value.getType();
    if (!zeroExtendedFromWidth)
      return IntegerAttr::get(type, caseValue);
    return IntegerAttr::get(
        type, APInt(*zeroExtendedFromWidth, static_cast<uint64_t>(caseValue)));
  }

  Value value;
  /// Width of the integer the index flag was zero-extended from, if any.
  std::optional<unsigned> zeroExtendedFromWidth;
};

struct SwitchCase {
  int64_t value;
  Region *region;

  uint64_t unsignedValue() const { return static_cast<uint64_t>(value); }
};

} // namespace

static constexpr size_t longestChain = 8;

static SmallVector<Value> moveBodyToInsertionPoint(OpBuilder &builder,
                                                   Region &region) {
  Block &body = region.front();
  auto yield = cast<scf::YieldOp>(body.getTerminator());
  SmallVector<Value> yielded(yield.getOperands());
  yield.erase();
  builder.getInsertionBlock()->getOperations().splice(
      builder.getInsertionPoint(), body.getOperations());
  return yielded;
}

static scf::IfOp createEmptyIf(OpBuilder &builder, Location loc,
                               TypeRange resultTypes, Value condition) {
  return scf::IfOp::create(builder, loc, resultTypes, condition,
                           /*addThenBlock=*/false, /*addElseBlock=*/false);
}

static SmallVector<Value> buildIfChain(OpBuilder &builder,
                                       scf::IndexSwitchOp switchOp,
                                       const Scrutinee &scrutinee,
                                       ArrayRef<SwitchCase> cases) {
  Location loc = switchOp.getLoc();
  OpBuilder::InsertionGuard guard(builder);
  scf::IfOp outermostIf;
  for (const SwitchCase &switchCase : cases) {
    Value isSelected = scrutinee.buildCompare(
        builder, loc, arith::CmpIPredicate::eq, switchCase.value);
    scf::IfOp ifOp =
        createEmptyIf(builder, loc, switchOp.getResultTypes(), isSelected);
    ifOp.getThenRegion().takeBody(*switchCase.region);
    if (outermostIf)
      scf::YieldOp::create(builder, loc, ifOp.getResults());
    else
      outermostIf = ifOp;
    builder.setInsertionPointToStart(&ifOp.getElseRegion().emplaceBlock());
  }

  Region *innermostElse = builder.getInsertionBlock()->getParent();
  innermostElse->takeBody(switchOp.getDefaultRegion());
  return outermostIf.getResults();
}

namespace {

using LeafBuilder = function_ref<SmallVector<Value>(const SwitchCase &)>;

} // namespace

/// Searches `sortedCases` for the case the scrutinee selects if it selects one
/// at all, and runs what `buildLeaf` builds for it.
static SmallVector<Value> buildBinarySearch(OpBuilder &builder, Location loc,
                                            const Scrutinee &scrutinee,
                                            ArrayRef<SwitchCase> sortedCases,
                                            TypeRange resultTypes,
                                            LeafBuilder buildLeaf) {
  if (sortedCases.size() == 1)
    return buildLeaf(sortedCases.front());

  size_t middle = sortedCases.size() / 2;
  ArrayRef<SwitchCase> lowerHalf = sortedCases.take_front(middle);
  ArrayRef<SwitchCase> upperHalf = sortedCases.drop_front(middle);
  Value isInLowerHalf = scrutinee.buildCompare(
      builder, loc, arith::CmpIPredicate::ult, upperHalf.front().value);
  scf::IfOp ifOp = createEmptyIf(builder, loc, resultTypes, isInLowerHalf);

  auto fillBranch = [&](Region &branch, ArrayRef<SwitchCase> half) {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(&branch.emplaceBlock());
    SmallVector<Value> results = buildBinarySearch(
        builder, loc, scrutinee, half, resultTypes, buildLeaf);
    scf::YieldOp::create(builder, loc, results);
  };
  fillBranch(ifOp.getThenRegion(), lowerHalf);
  fillBranch(ifOp.getElseRegion(), upperHalf);
  return ifOp.getResults();
}

static bool areConsecutive(ArrayRef<SwitchCase> sortedCases) {
  return sortedCases.back().unsignedValue() -
             sortedCases.front().unsignedValue() ==
         sortedCases.size() - 1;
}

static Value buildIsInRange(OpBuilder &builder, Location loc,
                            const Scrutinee &scrutinee,
                            ArrayRef<SwitchCase> consecutiveCases) {
  Scrutinee distance =
      scrutinee.buildDistanceFrom(builder, loc, consecutiveCases.front().value);
  return distance.buildCompare(builder, loc, arith::CmpIPredicate::ule,
                               consecutiveCases.size() - 1);
}

static SmallVector<Value>
buildConsecutiveSearch(OpBuilder &builder, scf::IndexSwitchOp switchOp,
                       const Scrutinee &scrutinee,
                       ArrayRef<SwitchCase> consecutiveCases) {
  Location loc = switchOp.getLoc();
  TypeRange resultTypes = switchOp.getResultTypes();
  Value isInRange = buildIsInRange(builder, loc, scrutinee, consecutiveCases);
  scf::IfOp ifOp = createEmptyIf(builder, loc, resultTypes, isInRange);
  ifOp.getElseRegion().takeBody(switchOp.getDefaultRegion());

  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(&ifOp.getThenRegion().emplaceBlock());
  SmallVector<Value> results = buildBinarySearch(
      builder, loc, scrutinee, consecutiveCases, resultTypes,
      [&](const SwitchCase &switchCase) {
        return moveBodyToInsertionPoint(builder, *switchCase.region);
      });
  scf::YieldOp::create(builder, loc, results);
  return ifOp.getResults();
}

/// Every leaf of the search can miss, but there is only one default region to
/// run, so the search also yields whether it missed.
static SmallVector<Value> buildSparseSearch(OpBuilder &builder,
                                            scf::IndexSwitchOp switchOp,
                                            const Scrutinee &scrutinee,
                                            ArrayRef<SwitchCase> sortedCases) {
  Location loc = switchOp.getLoc();
  auto createConstant = [&](TypedAttr value) -> Value {
    return arith::ConstantOp::create(builder, loc, value);
  };
  Value hit = createConstant(builder.getBoolAttr(false));
  SmallVector<Value> resultsOfMiss;
  for (Type type : switchOp.getResultTypes())
    resultsOfMiss.push_back(createConstant(builder.getZeroAttr(type)));
  resultsOfMiss.push_back(createConstant(builder.getBoolAttr(true)));

  SmallVector<Type> searchTypes(switchOp.getResultTypes());
  searchTypes.push_back(builder.getI1Type());
  auto buildLeaf = [&](const SwitchCase &switchCase) -> SmallVector<Value> {
    Value isSelected = scrutinee.buildCompare(
        builder, loc, arith::CmpIPredicate::eq, switchCase.value);
    scf::IfOp ifOp = createEmptyIf(builder, loc, searchTypes, isSelected);
    ifOp.getThenRegion().takeBody(*switchCase.region);
    Operation *yield = ifOp.getThenRegion().front().getTerminator();
    yield->insertOperands(yield->getNumOperands(), hit);

    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(&ifOp.getElseRegion().emplaceBlock());
    scf::YieldOp::create(builder, loc, resultsOfMiss);
    return ifOp.getResults();
  };
  SmallVector<Value> found = buildBinarySearch(
      builder, loc, scrutinee, sortedCases, searchTypes, buildLeaf);
  Value missed = found.pop_back_val();

  scf::IfOp ifOp =
      createEmptyIf(builder, loc, switchOp.getResultTypes(), missed);
  ifOp.getThenRegion().takeBody(switchOp.getDefaultRegion());
  if (!found.empty()) {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(&ifOp.getElseRegion().emplaceBlock());
    scf::YieldOp::create(builder, loc, found);
  }
  return ifOp.getResults();
}

static SmallVector<SwitchCase> getSelectableCases(scf::IndexSwitchOp switchOp,
                                                  const Scrutinee &scrutinee) {
  SmallVector<SwitchCase> cases;
  for (auto [value, region] :
       llvm::zip_equal(switchOp.getCases(), switchOp.getCaseRegions()))
    if (scrutinee.canEqual(value))
      cases.push_back({value, &region});
  return cases;
}

static bool haveZeroConstants(TypeRange types) {
  return llvm::all_of(types, [](Type type) {
    return static_cast<bool>(Builder(type.getContext()).getZeroAttr(type));
  });
}

static SmallVector<Value> buildSelection(OpBuilder &builder,
                                         scf::IndexSwitchOp switchOp) {
  Scrutinee scrutinee = Scrutinee::of(switchOp);
  SmallVector<SwitchCase> cases = getSelectableCases(switchOp, scrutinee);
  if (cases.empty())
    return moveBodyToInsertionPoint(builder, switchOp.getDefaultRegion());
  if (cases.size() <= longestChain || !scrutinee.hasKnownOrder())
    return buildIfChain(builder, switchOp, scrutinee, cases);

  SmallVector<SwitchCase> sortedCases(cases);
  llvm::sort(sortedCases, [](const SwitchCase &lhs, const SwitchCase &rhs) {
    return lhs.unsignedValue() < rhs.unsignedValue();
  });
  if (areConsecutive(sortedCases))
    return buildConsecutiveSearch(builder, switchOp, scrutinee, sortedCases);
  if (haveZeroConstants(switchOp.getResultTypes()))
    return buildSparseSearch(builder, switchOp, scrutinee, sortedCases);
  return buildIfChain(builder, switchOp, scrutinee, cases);
}

static void lowerAndEraseDeadFlagCast(scf::IndexSwitchOp switchOp) {
  auto flagCast = switchOp.getArg().getDefiningOp<arith::IndexCastUIOp>();
  OpBuilder builder(switchOp);
  SmallVector<Value> results = buildSelection(builder, switchOp);
  switchOp->replaceAllUsesWith(results);
  switchOp.erase();
  if (flagCast && flagCast->use_empty())
    flagCast.erase();
}

namespace {

struct ScfIndexSwitchToIf final
    : impl::ScfIndexSwitchToIfBase<ScfIndexSwitchToIf> {
  using ScfIndexSwitchToIfBase::ScfIndexSwitchToIfBase;

  void runOnOperation() override {
    SmallVector<scf::IndexSwitchOp> switches;
    getOperation()->walk<WalkOrder::PostOrder>(
        [&](scf::IndexSwitchOp switchOp) { switches.push_back(switchOp); });

    for (scf::IndexSwitchOp switchOp : switches)
      lowerAndEraseDeadFlagCast(switchOp);
  }
};

} // namespace

} // namespace mlir::transforms

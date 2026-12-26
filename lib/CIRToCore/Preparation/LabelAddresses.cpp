//===- LabelAddresses.cpp - Addresses of C labels ---------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "LabelAddresses.h"
#include "../CIRToCoreTypeConverter.h"

#include "mlir/IR/AttrTypeSubElements.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

#include "llvm/ADT/DenseMap.h"

namespace mlir::cirtocore {

namespace {

class LabelNumbering {
public:
  explicit LabelNumbering(ModuleOp module) {
    for (cir::FuncOp function : module.getOps<cir::FuncOp>())
      function.walk([&](cir::LabelOp label) {
        uint32_t number = numbers.size() + 1;
        numbers.insert({{function.getSymNameAttr(), label.getLabel()}, number});
      });
  }

  bool empty() const { return numbers.empty(); }

  uint32_t numberOf(FlatSymbolRefAttr function, cir::LabelAttr label) const {
    return numberOf(function.getAttr(), label);
  }

  uint32_t numberOf(cir::LabelOp label) const {
    auto function = label->getParentOfType<cir::FuncOp>();
    return numberOf(function.getSymNameAttr(), label.getLabel());
  }

private:
  uint32_t numberOf(StringAttr function, cir::LabelAttr label) const {
    auto found = numbers.find({function, label});
    assert(found != numbers.end() &&
           "the ClangIR verifier guarantees that referenced labels exist");
    return found->second;
  }

  llvm::DenseMap<std::pair<StringAttr, cir::LabelAttr>, uint32_t> numbers;
};

} // namespace

static cir::ConstPtrAttr getLabelAddress(cir::PointerType type,
                                         uint32_t number) {
  Builder builder(type.getContext());
  return cir::ConstPtrAttr::get(type, builder.getI64IntegerAttr(number));
}

static cir::IntAttr getLabelDifference(cir::BlockAddrDiffAttr difference,
                                       const LabelNumbering &numbering) {
  int64_t lhs =
      numbering.numberOf(difference.getFunc(), difference.getLhsLabel());
  int64_t rhs =
      numbering.numberOf(difference.getFunc(), difference.getRhsLabel());
  cir::IntType type = difference.getType();
  return cir::IntAttr::get(type, APInt(type.getWidth(), lhs - rhs,
                                       /*isSigned=*/true,
                                       /*implicitTrunc=*/true));
}

static AttrTypeReplacer
createConstantReplacer(const LabelNumbering &numbering) {
  AttrTypeReplacer replacer;
  // Types never mention labels, and record types can be recursive.
  replacer.addReplacement(
      [](Type type) { return std::make_pair(type, WalkResult::skip()); });
  replacer.addReplacement([&](cir::BlockAddrInfoAttr address) -> Attribute {
    return getLabelAddress(
        address.getType(),
        numbering.numberOf(address.getFunc(), address.getLabel()));
  });
  replacer.addReplacement([&](cir::BlockAddrDiffAttr difference) -> Attribute {
    return getLabelDifference(difference, numbering);
  });
  return replacer;
}

static void replaceLabelConstants(ModuleOp module,
                                  const LabelNumbering &numbering) {
  AttrTypeReplacer replacer = createConstantReplacer(numbering);
  module.walk([&](Operation *op) {
    if (auto global = dyn_cast<cir::GlobalOp>(op)) {
      if (Attribute initializer = global.getInitialValueAttr())
        global.setInitialValueAttr(replacer.replace(initializer));
    } else if (auto constant = dyn_cast<cir::ConstantOp>(op)) {
      constant.setValueAttr(
          cast<TypedAttr>(replacer.replace(Attribute(constant.getValue()))));
    }
  });
}

static void replaceBlockAddress(cir::BlockAddressOp op,
                                const LabelNumbering &numbering) {
  cir::BlockAddrInfoAttr address = op.getBlockAddrInfo();
  uint32_t number = numbering.numberOf(address.getFunc(), address.getLabel());
  OpBuilder builder(op);
  auto constant = cir::ConstantOp::create(
      builder, op.getLoc(), getLabelAddress(op.getAddr().getType(), number));
  op.replaceAllUsesWith(constant.getResult());
  op.erase();
}

static Block *createTrapBlock(OpBuilder &builder, Location loc,
                              Region &region) {
  OpBuilder::InsertionGuard guard(builder);
  Block *block = builder.createBlock(&region, region.end());
  cir::TrapOp::create(builder, loc);
  return block;
}

static void replaceIndirectBranch(cir::IndirectBrOp op,
                                  const LabelNumbering &numbering) {
  SmallVector<APInt> labels;
  for (Block *successor : op.getSuccessors()) {
    auto label = cast<cir::LabelOp>(successor->front());
    labels.push_back(APInt(addressWidth, numbering.numberOf(label)));
  }
  SmallVector<ValueRange> operands;
  for (OperandRange successorOperands : op.getSuccOperands())
    operands.push_back(successorOperands);

  OpBuilder builder(op);
  Location loc = op.getLoc();
  Type integer = cir::IntType::get(op.getContext(), addressWidth,
                                   /*isSigned=*/false);
  Value address = cir::CastOp::create(builder, loc, integer,
                                      cir::CastKind::ptr_to_int, op.getAddr());
  Block *unknownLabel = createTrapBlock(builder, loc, *op->getParentRegion());
  cir::SwitchFlatOp::create(builder, loc, address, unknownLabel, ValueRange(),
                            labels, op.getSuccessors(), operands);
  op.erase();
}

template <typename OpTy> static SmallVector<OpTy> collect(ModuleOp module) {
  SmallVector<OpTy> ops;
  module.walk([&](OpTy op) { ops.push_back(op); });
  return ops;
}

void lowerLabelAddresses(ModuleOp module) {
  LabelNumbering numbering(module);
  if (numbering.empty())
    return;
  replaceLabelConstants(module, numbering);
  for (auto op : collect<cir::BlockAddressOp>(module))
    replaceBlockAddress(op, numbering);
  for (auto op : collect<cir::IndirectBrOp>(module))
    replaceIndirectBranch(op, numbering);
  for (auto op : collect<cir::LabelOp>(module))
    op.erase();
}

} // namespace mlir::cirtocore

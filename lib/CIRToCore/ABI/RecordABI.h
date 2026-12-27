//===- RecordABI.h - How the C ABI sees record types ------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_CIRTOCORE_ABI_RECORDABI_H
#define LIB_CIRTOCORE_ABI_RECORDABI_H

#include "CIRLayout.h"

namespace mlir::cirtocore {

/// Whether no member of `record` holds data. A flexible array member counts as
/// data, a zero-length array does not.
bool isEmptyRecord(cir::RecordType record);

/// Returns the type of the only scalar `record` consists of, looking through
/// nested records, arrays of length one and the declared type of a bit-field.
/// Returns null if there is no such scalar or if it does not fill the record.
/// The members of an `_Atomic` record do not count, as in Clang.
Type getSingleElement(cir::RecordType record, CIRLayout &layout);

} // namespace mlir::cirtocore

#endif // LIB_CIRTOCORE_ABI_RECORDABI_H

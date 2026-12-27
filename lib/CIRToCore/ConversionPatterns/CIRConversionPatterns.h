//===- CIRConversionPatterns.h - Pattern entry points ----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LIB_CIRTOCORE_CONVERSIONPATTERNS_CIRCONVERSIONPATTERNS_H
#define LIB_CIRTOCORE_CONVERSIONPATTERNS_CIRCONVERSIONPATTERNS_H

#include "../ConversionContext.h"

namespace mlir::cirtocore {

void populateCIRConvertArithmeticPatterns(ConversionContext &context,
                                          RewritePatternSet &patterns);
void populateCIRConvertAtomicsPatterns(ConversionContext &context,
                                       RewritePatternSet &patterns);
void populateCIRConvertBitfieldsPatterns(ConversionContext &context,
                                         RewritePatternSet &patterns);
void populateCIRConvertBuiltinsPatterns(ConversionContext &context,
                                        RewritePatternSet &patterns);
void populateCIRConvertCallsPatterns(ConversionContext &context,
                                     RewritePatternSet &patterns);
void populateCIRConvertCastsPatterns(ConversionContext &context,
                                     RewritePatternSet &patterns);
void populateCIRConvertComplexPatterns(ConversionContext &context,
                                       RewritePatternSet &patterns);
void populateCIRConvertConstantsPatterns(ConversionContext &context,
                                         RewritePatternSet &patterns);
void populateCIRConvertControlFlowPatterns(ConversionContext &context,
                                           RewritePatternSet &patterns);
void populateCIRConvertFloatBuiltinsPatterns(ConversionContext &context,
                                             RewritePatternSet &patterns);
void populateCIRConvertFuncPatterns(ConversionContext &context,
                                    RewritePatternSet &patterns);
void populateCIRConvertGlobalsPatterns(ConversionContext &context,
                                       RewritePatternSet &patterns);
void populateCIRConvertInlineAsmPatterns(ConversionContext &context,
                                         RewritePatternSet &patterns);
void populateCIRConvertIntegerBuiltinsPatterns(ConversionContext &context,
                                               RewritePatternSet &patterns);
void populateCIRConvertMemoryPatterns(ConversionContext &context,
                                      RewritePatternSet &patterns);
void populateCIRConvertVarArgsPatterns(ConversionContext &context,
                                       RewritePatternSet &patterns);
void populateCIRConvertVectorsPatterns(ConversionContext &context,
                                       RewritePatternSet &patterns);
void populateCIRConvertWasmIntrinsicsPatterns(ConversionContext &context,
                                              RewritePatternSet &patterns);

} // namespace mlir::cirtocore

#endif // LIB_CIRTOCORE_CONVERSIONPATTERNS_CIRCONVERSIONPATTERNS_H

//===- DeepRecursion.cpp - Run a tool with large stacks ---------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Support/DeepRecursion.h"

#include "llvm/Support/thread.h"
#include <optional>

#if defined(__GLIBC__)
#include <pthread.h>
#endif

namespace mlir {

static constexpr unsigned stackSize = 256u << 20;

/// MLIR runs function passes and verification on a thread pool whose stack size
/// it does not let its users choose.
static void enlargeStacksOfLaterThreads() {
#if defined(__GLIBC__)
  pthread_attr_t attributes;
  if (pthread_getattr_default_np(&attributes) != 0)
    return;
  if (pthread_attr_setstacksize(&attributes, stackSize) == 0)
    (void)pthread_setattr_default_np(&attributes);
  (void)pthread_attr_destroy(&attributes);
#endif
}

int runWithDeepRecursion(llvm::function_ref<int()> toolMain) {
  enlargeStacksOfLaterThreads();
  int exitCode = 0;
  llvm::thread thread(std::optional<unsigned>(stackSize),
                      [&] { exitCode = toolMain(); });
  thread.join();
  return exitCode;
}

} // namespace mlir

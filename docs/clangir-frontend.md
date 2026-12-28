# ClangIR Frontend

The ClangIR frontend compiles C to WebAssembly without LLVM IR. Clang emits
[ClangIR](https://github.com/llvm/llvm-project/tree/main/clang/lib/CIR) (CIR), `wasm-opt` converts
it to core MLIR dialects plus the linear-memory operations of the `wami`
dialect, and the WAMI backend compiles the result. The output is a relocatable
object that is linked against wasi-libc.

It is an optional part of this project, built with `-DWAMI_ENABLE_CIR=ON`.

## Pipeline

<img src="figures/clangir-frontend.svg" width="500" alt="The ClangIR frontend: Clang, flatten, convert, restructure, legalize, WAMI backend, link">

Boxes are program representations, with the steps between them on the right.
Shaded steps prepare C for the shared WAMI backend. Their passes are part of
this project, except for the upstream `lift-cf-to-scf` and `canonicalize`.

`wami cc --frontend=cir` runs these tools, the first three once per source
file:

| Stage | Command | Output |
|---|---|---|
| `clang-cir` | `clang --target=wasm32-wasip1 --sysroot=... -O0 -fclangir -emit-cir` | `.cir` |
| `wasm-opt` | `wasm-opt --pass-pipeline=...` (passes below) | `.wasmstack.mlir` |
| `wasm-emit` | `wasm-emit --mlir-to-wasm --relocatable` | `.o` |
| `wasm-ld` | `wasm-ld` from wasi-sdk with `crt1-command.o`, libc and the compiler-rt builtins | `.wasm` |

`wasm-opt` runs the following passes in this order. `CIR_TO_WASMSTACK` in
`scripts/wami/pipelines.py` defines the sequence and explains its ordering
constraints.

ClangIR to core dialects (the `cir-*` passes are part of Clang):

1. `cir-hoist-allocas`: moves fixed-size allocas to the function entry, so that
   a jump past a declaration cannot leave uses undominated.
2. `cir-flatten-cfg`: replaces structured ClangIR control flow by basic blocks.
3. `cir-goto-solver`: replaces `goto` by branches.
4. `cir-fold-empty-branches`: removes blocks that only branch.
5. `convert-cir-to-core` (`lib/CIRToCore`): converts flat ClangIR to `func`,
   `arith`, `math`, `cf`, `ub` and `wami` operations, with function signatures
   lowered to the wasm32 C ABI. It erases unreachable blocks first.

Structured control flow:

6. `lower-setjmp`: lowers `setjmp` and `longjmp` to WebAssembly exceptions and
   calls to wasi-libc's `libsetjmp`.
7. `erase-unreachable-blocks`: `lift-cf-to-scf` rejects unreachable blocks.
8. `flatten-early-returns`: returns from inside the nested code, so that
   `lift-cf-to-scf` does not nest everything behind an early return.
9. `lift-cf-to-scf`: lifts the control-flow graph to `scf`.
10. `canonicalize`: removes most of the values the lift introduces.

Legalization to what WebAssembly supports (`lib/Transforms`, `lib/WAMI`):

11. `ub-poison-to-zero`: replaces poison by zero.
12. `expand-f128`: expands `long double` to two `i64` and soft-float calls.
13. `expand-wide-ints`: expands integers of 65 to 128 bits to two `i64`.
14. `legalize-int-widths`: rewrites the remaining integers of unusual widths to
    `i32` or `i64`.
15. `scf-index-switch-to-if`: lowers `scf.index_switch` to nested `scf.if`,
    as a binary search if it has many cases.
16. `wami-lower-frame`: lowers stack allocations to stack pointer arithmetic.
17. `wami-lower-libm-math`: replaces math operations that have no WebAssembly
    instruction by calls to the C library.

WAMI backend:

18. `wami-convert-scf`, `wami-convert-arith`, `wami-convert-math`,
    `wami-convert-func`: convert each dialect to WasmSSA and `wami`.
19. `reconcile-unrealized-casts`: removes the casts the conversions leave.
20. `convert-to-wasmstack`: stackifies WasmSSA into the `wasmstack` dialect.
21. `verify-wasmstack`: checks stack balance and types.
22. `fold-wasmstack-locals`: removes locals that hold one constant or a value
    that is read right away.
23. `share-wasmstack-locals`, followed by a second `verify-wasmstack`: gives
    locals that are never live together the same index.

## Source Layout

| Path | Contents |
|---|---|
| `scripts/wami/{cc,torture,wasi}.py` | `wami cc` and `wami torture`; the pass sequence is in `pipelines.py` |
| `lib/CIRToCore/Preparation` | Rewrites of ClangIR before the conversion: label addresses, fortified calls, overflow checks, aggregates carried by loops, vector operations by lanes |
| `lib/CIRToCore/ABI` | Memory layout, record classification and the wasm32 C ABI |
| `lib/CIRToCore/ConversionPatterns` | One file of patterns per group of operations; `Builtins` holds atomics, builtins and inline assembly |
| `lib/CIRToCore/ConversionSupport` | Helpers the patterns share: memory accesses, vector lanes, library calls, values passed to functions |
| `lib/CIRToCore/Finalization` | Constructors, destructors and the entry point wasi-libc expects |
| `lib/Transforms/ControlFlow` | `erase-unreachable-blocks`, `flatten-early-returns`, `lower-setjmp`, `scf-index-switch-to-if` |
| `lib/Transforms/TypeLegalization` | `ub-poison-to-zero`, `expand-f128`, `expand-wide-ints`, `legalize-int-widths` |
| `lib/WAMI` | `wami-lower-frame`, `wami-lower-libm-math` and the conversion of the linear-memory operations |
| `lib/wasmstack`, `lib/Target/WasmStack` | Linking operations of the `wasmstack` dialect and the relocatable object writer |

`test/CIRToCore` tests the frontend, and the tests of the other passes are next
to those of their library. `test/integration/c-frontend` compiles C programs and
runs them, and checks the calling convention against wasi-sdk's clang.
`convert-cir-to-core` is the only part that depends on Clang; everything after
it is built and tested without `WAMI_ENABLE_CIR`.

## Get LLVM with ClangIR

The frontend needs an LLVM/MLIR install that also contains Clang with ClangIR,
from the `wami` branch of
[byeongjee/llvm-project](https://github.com/byeongjee/llvm-project/tree/wami).
On top of upstream LLVM, the branch fixes crashes, rejected programs and
miscompilations of ClangIR for wasm32; its commit messages describe them. The
commit to use is pinned as `LLVM_COMMIT` in
`.github/workflows/build-and-test.yml`. In the commands below, `$WAMI` is this
repository and `$PREFIX` the LLVM install:

```sh
LLVM_COMMIT=$(sed -n 's/^ *LLVM_COMMIT: //p' "$WAMI/.github/workflows/build-and-test.yml")
```

On x86-64 Ubuntu 24.04, download the install that CI publishes for that commit:

```sh
curl -fL "https://github.com/byeongjee/mlir-wasm-dialect/releases/download/llvm-$LLVM_COMMIT/llvm-install-ubuntu-24.04-x86_64.tar.xz" \
  | tar -xJ -C "$HOME"
PREFIX=$HOME/llvm-install
```

Elsewhere, build it:

```sh
git clone --branch wami https://github.com/byeongjee/llvm-project
cd llvm-project
git checkout "$LLVM_COMMIT"

cmake -G Ninja -S llvm -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DLLVM_ENABLE_PROJECTS="clang;mlir" \
  -DCLANG_ENABLE_CIR=ON \
  -DCLANG_ENABLE_STATIC_ANALYZER=OFF \
  -DLLVM_TARGETS_TO_BUILD="host;WebAssembly" \
  -DLLVM_ENABLE_ASSERTIONS=ON \
  -DLLVM_ENABLE_ZLIB=OFF \
  -DLLVM_ENABLE_ZSTD=OFF \
  -DLLVM_ENABLE_LZMA=OFF \
  -DLLVM_INSTALL_UTILS=ON
cmake --build build --target install
```

## Build WAMI

The tests need `lit` (`pip install lit`), which is not part of an LLVM install.

```sh
cd "$WAMI"
cmake -G Ninja -S . -B build \
  -DWAMI_ENABLE_CIR=ON \
  -DMLIR_DIR="$PREFIX/lib/cmake/mlir" \
  -DClang_DIR="$PREFIX/lib/cmake/clang" \
  -DLLVM_EXTERNAL_LIT="$(which lit)" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build
PATH="$WASI_SDK_PATH/bin:$PATH" cmake --build build --target check-wasm
```

Configuration fails if Clang was built without `CLANG_ENABLE_CIR`. The build
directory must be `build` in the repository, where `wami` looks for `wasm-opt`
and `wasm-emit`. The tests in `test/CIRToCore` are reported as unsupported in a
build without `WAMI_ENABLE_CIR`.

The tests that link take `wasm-ld` from `PATH`, where wasi-sdk's has to come
first. LLD 18, which Ubuntu 24.04 packages, does not work: it rejects objects
that contain `ref.func` with `invalid elemtype`. With LLD older than 19, or
without [wasi-sdk](https://github.com/WebAssembly/wasi-sdk) in `WASI_SDK_PATH`,
the tests that link or run programs are reported as unsupported.

## Compile and Run a C Program

This needs [uv](https://docs.astral.sh/uv/),
[wasi-sdk](https://github.com/WebAssembly/wasi-sdk) (25 is the version tested)
and Node.js:

```sh
export WASI_SDK_PATH=/path/to/wasi-sdk
export WAMI_CIR_CLANG="$PREFIX/bin/clang"
uv run wami cc hello.c -o out/hello.wasm --frontend=cir
node toolchain/wasi-executor/run_wasi.mjs out/hello.wasm
```

The intermediate files of each stage (`hello.hello.cir`,
`hello.hello.wasmstack.mlir`, `hello.hello.o`) are written next to the output.
`--cflags` replaces the default compiler flags (`-O0`), and `-l` links a library
of the wasi-sdk sysroot. `--frontend=llvm` compiles the same program with
wasi-sdk's clang.

| Variable | Meaning |
|---|---|
| `WASI_SDK_PATH` | wasi-sdk install. Required by both frontends. |
| `WAMI_CIR_CLANG` | Clang built with ClangIR. |
| `LLVM_BIN_DIR`, `MLIR_DIR` | Searched in this order for `clang` if `WAMI_CIR_CLANG` is unset: `$LLVM_BIN_DIR`, then the `bin` directory of the install that contains `$MLIR_DIR`. `PATH` is not searched. |
| `WASM_LD_BIN` | Replaces wasi-sdk's `wasm-ld`. LLD 18 and older cannot link the objects of this frontend. |

## Run the GCC Torture Tests

`wami torture` compiles and runs GCC's `gcc.c-torture/execute` suite. A sparse
checkout of GCC has to include `gcc/testsuite/gcc.dg` too: `pr105777`,
`pr109938`, `pr109986`, `pr30314` and `pr98304-2` include files from it.

```sh
git clone --filter=blob:none --no-checkout https://github.com/gcc-mirror/gcc
git -C gcc sparse-checkout set \
  gcc/testsuite/gcc.c-torture/execute gcc/testsuite/gcc.dg
git -C gcc checkout cf12239e7a30b8818cc1a067ac26d6396f8b20df
```

A run of the LLVM frontend serves as the baseline of the ClangIR run:

```sh
SUITE=/path/to/gcc/gcc/testsuite/gcc.c-torture/execute
uv run wami torture "$SUITE" --frontend=llvm -j4
uv run wami torture "$SUITE" --frontend=cir -j4 \
  --baseline results/torture/llvm.json
```

Each run writes `results/torture/<frontend>.json` and
`results/torture/<frontend>.summary.txt`, which groups the failures by stage and
diagnostic. With `--baseline`, the command lists the tests that pass in the
baseline but not in this run, and exits with 1 if there are any. It refuses a
baseline made with other `--cflags`, `--libraries` or, if both suites are git
checkouts, another commit of the suite. Useful options:

- `--filter '2000*'`: run only the tests whose names match. Repeatable.
- `--only-from <report>`: rerun only the tests that failed in an earlier report.
- `--work-dir <dir>`: keep the intermediate files and modules of every test.

### Results

The numbers are for GCC commit `cf12239e7a30` (1840 tests) and wasi-sdk 25.
"Baseline" is wasi-sdk's clang.

| Flags | Baseline | ClangIR | Passed by ClangIR only | Regressions |
|---|---|---|---|---|
| `-O0` (default) | 1720 | 1728 | 8 | 0 |
| `-O2` | 1706 | 1692 | 12 | 26 |
| `-O2 -U__OPTIMIZE__` | 1718 | 1728 | 13 | 3 |

At `-O0`, Clang rejects 97 of the tests in the baseline. About a quarter of
these, 25, use `__builtin_setjmp`, `__builtin_longjmp` or
`__builtin_return_address`, which Clang supports on other targets but not on
WebAssembly. Most of the others use GCC extensions that Clang does not
implement, such as nested functions, variable-length arrays in structures and
some builtins. Of the remaining tests, 6 do not link, 16 fail at run time and
one is for x86 only.

For `-O2`, pass the default flags of `--cflags` along, and give the reports
other names:

```sh
O2="-O2 -D_WASI_EMULATED_MMAN -mllvm -wasm-enable-sjlj"
uv run wami torture "$SUITE" --frontend=llvm -j4 --cflags "$O2" \
  --report results/torture/llvm-O2.json
uv run wami torture "$SUITE" --frontend=cir -j4 --cflags "$O2" \
  --report results/torture/cir-O2.json --baseline results/torture/llvm-O2.json
```

None of the regressions at `-O2` is a miscompilation:

- 25 tests check that the compiler performs an optimization, which this frontend
  does not do. Most compile these checks only if `__OPTIMIZE__` is defined, and
  call an undefined function or `abort` if a comparison was not folded, a call
  of the C library not replaced or a function not inlined. Without the macro, 24
  of them pass. `ieee/fp-cmp-7` checks unconditionally and fails at `-O0` too,
  in both frontends.
- `eeprof-1` uses `-finstrument-functions`, which is an error (see below). At
  `-O2`, LLVM drops the return address, because the hooks of this test ignore
  it.

`-U__OPTIMIZE__` therefore tests the code of `-O2` better. The tests that pass
are then those that pass at `-O0`. The third regression in that row is
`builtins/strstr-asm`, which passes in the baseline only because LLVM folds the
calls of `strstr`; it fails at `-O0` in both frontends. The results at `-O3` are
the same as in that row.

## Limitations

- Only C is supported. `wami cc` does not link a C++ standard library, and
  `convert-cir-to-core` rejects variables with dynamic initializers.
- There is no debug information: `-g` has no effect on the object, because
  `wasm-emit` writes no DWARF sections.
- No SIMD or threads instructions are generated, whatever `-m` flags are given.
  The `target_features` section of an object always lists `bulk-memory`,
  `mutable-globals`, `nontrapping-fptoint` and `sign-ext`, and
  `exception-handling` if the object catches exceptions.
- `_Thread_local` variables become ordinary globals. Like the lowering of
  atomics below, this is only valid in a single-threaded module. wasi-sdk's
  clang does the same unless threads are enabled.
- Half-precision numbers are not supported: Clang rejects `_Float16` for this
  target, and `convert-cir-to-core` rejects `__fp16`, which Clang accepts.
- A direct call whose arguments or result cannot be adapted to the signature of
  the callee, which C allows for functions without a prototype, compiles to a
  trap without a diagnostic. Missing arguments are zero, and surplus ones are
  dropped.
- An optimization level does not make the program faster. It is passed to Clang,
  but no LLVM optimization runs, and the WAMI passes are the same at every
  level. CI runs three programs of `test/integration/c-frontend` at `-O2`
  too.
- `setjmp` and `longjmp` need wasi-libc's `libsetjmp`: pass `-l setjmp` and
  `--cflags "-O0 -mllvm -wasm-enable-sjlj"`. `__builtin_setjmp` and
  `__builtin_longjmp` are rejected by Clang for this target.
- Integers wider than 128 bits are not supported. Clang already rejects
  `_BitInt(N)` with N > 128 for wasm32.
- GNU vectors are passed and returned as Clang does without `simd128`: one
  WebAssembly parameter per element, and a result of more than one element
  through memory. A signature with more than 1000 WebAssembly parameters, which
  engines reject, is an error.
- Vectors passed as variadic arguments keep their memory layout, which is what
  `va_arg` reads in both compilers. At `-O0`, wasi-sdk's clang gives every
  element of the argument its own slot of at least 4 bytes, so `va_arg` reads
  wrong values, even within one object, for vectors of several `char`, `short`
  or `_Bool` elements and for some lengths of other vectors.
- For some other variadic arguments, too, wasi-sdk's clang disagrees with its own
  `va_arg`, and a ClangIR object agrees with one side of it. A variadic
  `__int128` lies at a multiple of 16 bytes, where `va_arg` of both compilers
  looks; a call compiled by wasi-sdk's clang only aligns it to 8.
- Atomic operations are lowered to plain memory accesses, because the modules
  are single-threaded.
- For `_Atomic` objects larger than 8 bytes, Clang calls `__atomic_load`,
  `__atomic_store`, `__atomic_exchange` and `__atomic_compare_exchange`, which
  no library of wasi-sdk defines, so linking fails with an undefined symbol in
  both frontends. Compile `compiler-rt/lib/builtins/atomic.c` of LLVM with
  `clang --target=wasm32-wasip1 -O2 -c` and link its object to use them.
- Of the `__builtin_wasm_*` functions, those for memory size, growth, copy and
  fill work on memory 0, and those for scalar minimum, maximum and conversion of
  floating-point numbers to integers, trapping or saturating, work as well. The
  ones for thread-local storage and for atomic wait and notify are errors. Clang
  rejects those that need a feature the target does not have, such as
  `simd128`.
- `-finstrument-functions` and `-finstrument-functions-after-inlining` are
  errors: the hooks receive the return address, which WebAssembly code cannot
  observe. `-finstrument-function-entry-bare` calls
  `__cyg_profile_func_enter_bare` and `-Xclang -pg` calls `__mcount` at the
  entry of each function; wasi-libc defines neither, so the program has to.
  Clang ignores a plain `-pg` for this target without a warning.
- Inline assembly is supported only if its template is empty or contains only
  comments; `nop` is an instruction and rejected. The alternatives of an operand
  have to be tied to the same output. File-scope assembly with any other
  contents is an error.
- `export_name` has no effect on a `static` function, as with wasi-sdk's clang,
  because the linker does not see it, or on a function alias, because Clang
  drops it there. It is an error on a variable.
- Variables of address space 1, which LLVM places in WebAssembly globals, are
  errors.
- `__attribute__((section))` is ignored on functions, as in LLVM, and rejected
  on variables for `.init_array` and `.fini_array`.
- A sequence of forward jumps to one label (`if (...) goto out;`, `continue`)
  nests as deeply as it is long, which makes compile time quadratic: 4000 of
  them in one function take about a minute. Early returns do not nest, except
  at `-O2` in the scope of a local variable: Clang then ends its lifetime before
  each of them, in code that they share.
- Other unsupported constructs stop `convert-cir-to-core` with an error that
  names them.

# WAMI: Compilation to WebAssembly through MLIR without Losing Abstraction

WAMI is an MLIR-based compilation pipeline for WebAssembly. It is the artifact
of [WAMI: Compilation to WebAssembly through MLIR without Losing
Abstraction](https://arxiv.org/abs/2506.16048).

## Architecture

<img src="docs/figures/compiler-overview.svg" width="100%" alt="C, core MLIR and coroutine programs reach the same core dialects, which the WAMI backend lowers through WasmSSA + WAMI and WasmStack to WebAssembly">

Every input reaches the same core dialects and shares the backend from there.
Blue marks the parts of this project; WasmSSA is an upstream MLIR dialect that
the `wami` dialect extends.

- **WasmSSA + WAMI** keeps SSA values, so it can still be transformed like other
  MLIR, but its operations and control flow are those of WebAssembly.
- **WasmStack** is the stack machine itself: operands are implicit, and
  `verify-wasmstack` checks stack balance and types before emission.

The pass sequences are defined in `scripts/wami/pipelines.py` and
`scripts/wami/coro.py`. The ClangIR frontend has
[its own diagram](docs/clangir-frontend.md#pipeline).

The figures are drawn in TikZ. After editing one, rebuild its SVG:

```sh
cd docs/figures
pdflatex compiler-overview.tex && pdftocairo -svg compiler-overview.pdf compiler-overview.svg
```

## Project Layout

`include/` holds only the public dialect, pass, and emitter entry-point headers;
library-internal headers live next to their sources under `lib/`.

- `include/WAMI`, `lib/WAMI`: WAMI dialect + conversion passes
- `include/wasmstack`, `lib/wasmstack`: WasmStack dialect, stackification,
  verifier, and emitter bridge
- `include/Target/WasmStack`, `lib/Target/WasmStack`: WebAssembly binary emitter
- `include/Transforms`, `lib/Transforms`: loop and arithmetic optimizations;
  `ControlFlow` and `TypeLegalization` hold the passes that rewrite control flow
  and types WebAssembly lacks, in part to WAMI operations
- `include/Support`, `lib/Support`: helpers shared by the two tools below
- `wasm-opt`: driver for passes
- `wasm-emit`: MLIR-to-Wasm binary tool
- `include/Coro`, `lib/Coro`: coroutine intrinsics and passes
- `include/CIRToCore`, `lib/CIRToCore`: ClangIR frontend (`convert-cir-to-core`),
  built only with `-DWAMI_ENABLE_CIR=ON`; see
  [docs/clangir-frontend.md](docs/clangir-frontend.md)
- `benchmark/polybench`: benchmark scripts
- `toolchain/local-executor`, `toolchain/mcu-wasm-executor`, `toolchain/wasmtime-executor`: runtime harnesses
- `toolchain/wasi-executor`: runs WASI command modules on Node.js (`node:wasi`)

## Build

Build LLVM/MLIR first, then this project.

This repository currently requires the LLVM/MLIR from:

- https://github.com/byeongjee/llvm-project/tree/wami

Using upstream LLVM/MLIR without the changes of that branch is not supported.
The exact LLVM commit CI builds against is pinned as `LLVM_COMMIT` in
`.github/workflows/build-and-test.yml`. Building that LLVM requires
CMake 3.31 or newer. For x86-64 Ubuntu 24.04, the
[release](https://github.com/byeongjee/mlir-wasm-dialect/releases)
`llvm-<LLVM_COMMIT>` holds a prebuilt install of it; `lit` is separate
(`pip install lit`).

Then configure and build this project:

```sh
mkdir -p build
cmake -G Ninja -S . -B build \
  -DMLIR_DIR=$PREFIX/lib/cmake/mlir \
  -DLLVM_EXTERNAL_LIT=$BUILD_DIR/bin/llvm-lit \
  -DCMAKE_BUILD_TYPE=Debug
cmake --build build --target check-wasm
```

The ClangIR frontend, which compiles C, is optional: it needs an LLVM install
that includes Clang with ClangIR, as the prebuilt one does, and
`-DWAMI_ENABLE_CIR=ON` in the configure command above. See
[docs/clangir-frontend.md](docs/clangir-frontend.md) for the build, the pass
pipeline, the current results and the limitations.

## Test

The tests that link objects need `wasm-ld` from LLD 19 or newer in `PATH`, such
as wasi-sdk's: `PATH="$WASI_SDK_PATH/bin:$PATH"`. LLD 18, which Ubuntu 24.04
packages, rejects some of the objects, so these tests are then reported as
unsupported.

Run focused suites:

```sh
llvm-lit build/test/WAMI
llvm-lit build/test/wasmstack
```

Run one test file:

```sh
llvm-lit build/test/wasmstack/full-pipeline-verify.mlir
```

Opt-in execution benchmarks:

```sh
RUN_WASMTIME_BENCH=1 llvm-lit build/test/integration/benchmarks
```

Opt-in stack-switching runtime tests with Wizard Engine:

```sh
RUN_WIZARD_STACK_SWITCHING=1 \
WIZARD_ENGINE_DIR=/path/to/wizard-engine \
llvm-lit build/test/integration/stack-switching
```

## Development Setup

Install [pre-commit](https://pre-commit.com) to enable formatting and linting
hooks:

```sh
pip install pre-commit
pre-commit install
```

This runs clang-format, ruff, and cmake-format automatically on
each commit. To check all files manually:

```sh
pre-commit run --all-files
```

CI also runs clang-tidy and fails on any finding: over the translation units a
pull request changes, and over every translation unit on `main`. The rule set
in `.clang-tidy` tracks the one MLIR uses. To run it locally on the translation
units your branch changes (requires a build with `compile_commands.json` and
the TableGen-generated headers, so build before running it):

```sh
cmake -G Ninja -S . -B build \
  -DMLIR_DIR=$PREFIX/lib/cmake/mlir \
  -DLLVM_EXTERNAL_LIT=$BUILD_DIR/bin/llvm-lit \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build
git diff --name-only --diff-filter=d origin/main... -- \
  'lib/*.cpp' 'wasm-opt/*.cpp' 'wasm-emit/*.cpp' \
  | xargs -r run-clang-tidy -quiet -p build/ -j "$(nproc)"
```

## Tool Prerequisites

- [WABT](https://github.com/WebAssembly/wabt) (`wasm-validate`, `wasm-objdump`,
  `wat2wasm`)
- [WASI-SDK](https://github.com/WebAssembly/wasi-sdk) for LLVM backend script
  flow (`WASI_SDK_PATH`)
- [WAMR](https://github.com/bytecodealliance/wasm-micro-runtime) for MCU runs
- [Zephyr](https://docs.zephyrproject.org/latest/index.html) (optional, only
  needed for testing on microcontrollers)

Example environment variables:

```sh
export WASI_SDK_PATH=/path/to/wasi-sdk
export ZEPHYR_BASE=/path/to/zephyrproject/zephyr
export WAMR_ROOT_DIR=/path/to/wasm-micro-runtime
export WIZARD_ENGINE_DIR=/path/to/wizard-engine
```

## Usage

### Preferred New Pipeline

```sh
build/bin/wasm-opt input.mlir \
  --wami-convert-all \
  --convert-to-wasmstack \
  --verify-wasmstack \
  -o out.wasmstack.mlir

build/bin/wasm-emit out.wasmstack.mlir --mlir-to-wasm -o out.wasm
```

Integers narrower than 32 bits are passed zero-extended across function
boundaries. Clang's WebAssembly C ABI sign-extends `signed char` and `short`, so
imported or exported functions called from C must use unsigned narrow types, or
`int`.

### The `wami` Command

The compile, run and benchmark tooling is a Python package (`scripts/wami`)
managed with [uv](https://docs.astral.sh/uv/). `uv run` installs it on first
use:

```sh
uv run wami --help
uv run wami compile -i benchmark/polybench/small/2mm.mlir -o 2mm-wami --compiler=wami
uv run wami compile -i benchmark/polybench/small/2mm.mlir -o 2mm-llvm --compiler=llvm
uv run wami run benchmark/polybench/small/2mm.mlir --device=local_wasmtime --compiler=wami --use-aot=false
```

| Command | Purpose |
|---|---|
| `wami compile` | MLIR to WebAssembly through the WAMI or the LLVM backend |
| `wami compile-aot` | WebAssembly to a WAMR AOT module (`wamrc` in Docker) |
| `wami run` | Compile and execute on `local_wasmtime`, `local_node`, `local_wamr` or `mcu` |
| `wami coro-run` | Build a coroutine program and run it on Wizard |
| `wami reproduce` | Run the paper experiments (`build`, `correctness`, `perf`, `plot`, `stack-switching`) |
| `wami cc` | C to a WASI command module, `--frontend=llvm` (wasi-sdk clang) or `--frontend=cir` (ClangIR and the WAMI backend) |
| `wami torture` | Run GCC's `gcc.c-torture/execute` suite through `wami cc` and report per-stage failures |

`wami compile --compiler=wami` follows the same `wami -> wasmstack -> wasm-emit`
pipeline shown above.

C programs are compiled at `-O0` and linked like wasi-sdk's own driver does
(`crt1-command.o`, libc, compiler-rt builtins) with an 8 MiB stack:

```sh
uv run wami cc hello.c -o out/hello.wasm --frontend=llvm
node toolchain/wasi-executor/run_wasi.mjs out/hello.wasm
uv run wami torture <gcc>/gcc/testsuite/gcc.c-torture/execute --frontend=llvm -j4
uv run wami torture <gcc>/gcc/testsuite/gcc.c-torture/execute --frontend=cir -j4 \
    --baseline results/torture/llvm.json
```

Programs that call `setjmp` need `-l setjmp`, and `--cflags "-O0 -mllvm
-wasm-enable-sjlj"` to include wasi-libc's `<setjmp.h>`. The jumps are
WebAssembly exceptions of the legacy `try`/`catch` encoding, the same as in
wasi-sdk's own objects, which Node runs without flags.

`run_wasi.mjs` exits with the program's exit code, or with 134 and a
`wasi-executor: trap: <reason>` line on stderr when it traps. `wami torture`
writes `results/torture/<frontend>.json` and a summary next to it; with
`--baseline` it exits with 1 if a test the baseline passes no longer passes.

Environment:

- `WASI_SDK_PATH` (required): wasi-sdk install, used to link libc.
- `MLIR_DIR` or `LLVM_BIN_DIR`: where `mlir-opt`, `mlir-translate`, `opt` and
  `llc` are taken from, before `PATH`.
- `WASM_LD_BIN`: overrides `wasm-ld`. `wami cc --frontend=cir` needs LLD 19 or
  newer.
- `WAMI_CIR_CLANG`: a clang built with `CLANG_ENABLE_CIR=ON`, for
  `--frontend=cir`. Defaults to `clang` next to the LLVM tools above; `PATH` is
  not searched.
- `WIZARD_ENGINE_DIR` or `WIZARD_WIZENG_BIN`: for `coro-run` and
  `reproduce stack-switching`.
- `ZEPHYRPROJECT`: for `--device=mcu`.

To work on the package itself:

```sh
uv run pytest -m unit
uv run pyright
```

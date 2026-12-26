# WAMI: Compilation to WebAssembly through MLIR without Losing Abstraction

WAMI is an MLIR-based compilation pipeline for WebAssembly. It is the artifact
of [WAMI: Compilation to WebAssembly through MLIR without Losing
Abstraction](https://arxiv.org/abs/2506.16048).

## Project Layout

`include/` holds only the public dialect, pass, and emitter entry-point headers;
library-internal headers live next to their sources under `lib/`.

- `include/WAMI`, `lib/WAMI`: WAMI dialect + conversion passes
- `include/wasmstack`, `lib/wasmstack`: WasmStack dialect, stackification,
  verifier, and emitter bridge
- `include/Target/WasmStack`, `lib/Target/WasmStack`: WebAssembly binary emitter
- `include/Transforms`, `lib/Transforms`: dialect-independent loop and
  arithmetic passes
- `include/Support`, `lib/Support`: helpers shared by the two tools below
- `wasm-opt`: driver for passes
- `wasm-emit`: MLIR-to-Wasm binary tool
- `include/Coro`, `lib/Coro`: coroutine intrinsics and passes
- `benchmark/polybench`: benchmark scripts
- `toolchain/local-executor`, `toolchain/mcu-wasm-executor`, `toolchain/wasmtime-executor`: runtime harnesses
- `toolchain/wasi-executor`: runs WASI command modules on Node.js (`node:wasi`)

## Build

Build LLVM/MLIR first, then this project.

This repository currently requires a patched LLVM/MLIR from:

- https://github.com/byeongjee/llvm-project/tree/wami

Using upstream LLVM/MLIR without these compatibility patches is not supported.
The exact LLVM commit CI builds against is pinned as `LLVM_COMMIT` in
`.github/workflows/build-and-test.yml`. Building that LLVM requires
CMake 3.31 or newer.

Then configure and build this project:

```sh
mkdir -p build
cmake -G Ninja -S . -B build \
  -DMLIR_DIR=$PREFIX/lib/cmake/mlir \
  -DLLVM_EXTERNAL_LIT=$BUILD_DIR/bin/llvm-lit \
  -DCMAKE_BUILD_TYPE=Debug
cmake --build build --target check-wasm
```

## Test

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

`wami compile --compiler=wami` follows the same `wami -> wasmstack -> wasm-emit`
pipeline shown above.

Environment:

- `WASI_SDK_PATH` (required): wasi-sdk install, used to link libc.
- `MLIR_DIR` or `LLVM_BIN_DIR`: where `mlir-opt`, `mlir-translate`, `opt` and
  `llc` are taken from, before `PATH`.
- `WASM_LD_BIN`: overrides `wasm-ld`.
- `WIZARD_ENGINE_DIR` or `WIZARD_WIZENG_BIN`: for `coro-run` and
  `reproduce stack-switching`.
- `ZEPHYRPROJECT`: for `--device=mcu`.

To work on the package itself:

```sh
uv run pytest -m unit
uv run pyright
```

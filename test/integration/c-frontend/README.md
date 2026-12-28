# C Frontend Runtime Tests

These tests compile C with the ClangIR frontend, link the object against
wasi-libc and run the program under Node's WASI runtime. `test/CIRToCore` tests
the conversion of ClangIR itself; the tests here also cover the ClangIR that Clang
writes, and the behavior of the program.

Most tests go through

1. `%cir_clang`: the Clang of the LLVM install that WAMI was built against, with
   `-fclangir -emit-cir` and the target flags of `wami cc`
2. `wasm-opt %cir_to_wasmstack_pipeline`: the `CIR_TO_WASMSTACK` pass sequence of
   `scripts/wami/pipelines.py`
3. `wasm-emit --mlir-to-wasm --relocatable`
4. `%wasi_link` and `%run_wasi`, as in `test/integration/c-backend`

`abi.c` checks the calling convention. It is compiled once with ClangIR and once
with wasi-sdk's clang (`%wasi_clang`), and each object calls the functions of the
other with every type listed in `Inputs/abi-cases.def`.

`abi.c`, `code-after-trap.c` and `optimized-scopes.c` also compile with
`%cir_clang -O2`, the others only at `-O0`. WAMI does not optimize this code; the
level changes the ClangIR that Clang writes, for example by marking the lifetime
of locals.

## Environment

The tests need the lit feature `cir_clang`. It is enabled when `wasi_exec` is (see
`test/integration/c-backend`) and WAMI was configured with `WAMI_ENABLE_CIR=ON`
and a `Clang_DIR` whose install contains the `clang` executable. Otherwise they
are reported as unsupported.

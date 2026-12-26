# C Backend Runtime Tests

These tests check that relocatable objects produced by `wasm-emit` behave
like objects produced by clang: they are linked against wasi-libc with the
wasi-sdk `wasm-ld` and executed under Node's WASI runtime.

Each test is a contract-level program (core dialects plus the `wami` linear
memory operations, or `wasmssa` directly) that goes through

1. `wasm-opt --wami-convert-all --reconcile-unrealized-casts
   --convert-to-wasmstack --verify-wasmstack`
2. `wasm-emit --mlir-to-wasm --relocatable`
3. `wasm-validate` on the object
4. `%wasi_link`: `wasm-ld -m wasm32 crt1-command.o <object> -lc
   libclang_rt.builtins-wasm32.a --stack-first -z stack-size=8388608`
5. `wasm-validate` on the linked module
6. `%run_wasi`: `node toolchain/wasi-executor/run_wasi.mjs`

The `contract-*` tests start one level higher, from the cf-form core contract
a C frontend produces, and replace step 1 with `%core_contract_pipeline`: the
`CORE_CONTRACT_TO_WASMSTACK` pass sequence of `scripts/wami/pipelines.py`,
which is the backend half of the ClangIR pipeline. Their expected output is
what wasi-sdk clang prints for the same program.

`%expect_exit N` asserts the exit status; a WebAssembly trap is reported as
status 134.

## Environment

The tests carry `REQUIRES: wasi_exec`. The feature is enabled when all of
these are found:

- a wasi-sdk at `WASI_SDK_PATH` (default `/opt/wasi-sdk`)
- `node` on `PATH`
- `wasm-validate` and `wasm-objdump` (wabt) on `PATH`

Without them the tests are reported as unsupported.

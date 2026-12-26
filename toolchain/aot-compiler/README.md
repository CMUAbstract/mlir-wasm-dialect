# AOT compiler

We can use `wami compile-aot` to compile wasm files into aot files.
Since WAMR has limited support for Mac, we use docker to build and use the wamr
compiler.
The command currently uses the docker image `byeongjeecmu/wamr:latest`, which is
compiled from the Dockerfile (taken from WAMR devcontainer).

## Usage
```
uv run wami compile-aot \
-i input.wasm \
-o output.aot -- \
--opt-level=3 --target=thumbv7em --target-abi=eabihf --cpu=cortex-m4
```

# ruff: noqa: F821
# -*- Python -*-

import glob
import os
import re
import shutil
import subprocess
import sys

import lit.formats
import lit.util

from lit.llvm import llvm_config
from lit.llvm.subst import ToolSubst
from lit.llvm.subst import FindTool

# Configuration file for the 'lit' test runner.

# name: The name of this test suite.
config.name = "WASM"

# Use lit's internal shell: external shell execution is deprecated upstream.
config.test_format = lit.formats.ShTest()

# suffixes: A list of file extensions to treat as test files.
config.suffixes = [".mlir"]

# test_source_root: The root path where tests are located.
config.test_source_root = os.path.dirname(__file__)

# test_exec_root: The root path where tests should be run.
config.test_exec_root = os.path.join(config.wasm_obj_root, "test")

config.substitutions.append(("%PATH%", config.environment["PATH"]))
config.substitutions.append(("%shlibext", config.llvm_shlib_ext))
config.substitutions.append(("%wasm_src_root", config.wasm_src_root))

llvm_config.with_system_environment(
    [
        "HOME",
        "INCLUDE",
        "LIB",
        "TMP",
        "TEMP",
        "RUN_WIZARD_STACK_SWITCHING",
        "WIZARD_ENGINE_DIR",
        "WIZARD_WIZENG_BIN",
        "WIZARD_WIZENG_OPTS",
        "WASI_SDK_PATH",
    ]
)

llvm_config.use_default_substitutions()

# excludes: A list of directories to exclude from the testsuite. The 'Inputs'
# subdirectories contain auxiliary inputs for various tests in their parent
# directories.
config.excludes = ["Inputs", "Examples", "CMakeLists.txt", "README.txt", "LICENSE.txt"]

# test_exec_root: The root path where tests should be run.
config.test_exec_root = os.path.join(config.wasm_obj_root, "test")
config.wasm_tools_dir = os.path.join(config.wasm_obj_root, "bin")
config.wasm_libs_dir = os.path.join(config.wasm_obj_root, "lib")

config.substitutions.append(("%wasm_libs", config.wasm_libs_dir))

# Tweak the PATH to include the tools dir.
llvm_config.with_environment("PATH", config.llvm_tools_dir, append_path=True)

tool_dirs = [config.wasm_tools_dir, config.llvm_tools_dir]
tools = [
    "mlir-opt",
    "wasm-opt",
    "wasm-emit",
]

llvm_config.add_tool_substitutions(tools, tool_dirs)

# Optional wabt tools used by integration tests.
wabt_tools = [
    ToolSubst("wasm-validate", command=FindTool("wasm-validate"), unresolved="ignore"),
    ToolSubst("wasm-objdump", command=FindTool("wasm-objdump"), unresolved="ignore"),
]
llvm_config.add_tool_substitutions(
    wabt_tools, tool_dirs + [config.environment.get("PATH", "")]
)

if config.enable_cir:
    config.available_features.add("cir")

if all(tool.was_resolved for tool in wabt_tools):
    config.available_features.add("wabt")

if shutil.which("wasm-interp", path=config.environment.get("PATH", "")):
    config.available_features.add("wasm_interp")

# LLD 18 reads a table number that declarative element segments do not have, so it
# rejects objects that contain ref.func with "invalid elemtype".
OLDEST_USABLE_LLD = 19


def is_usable_lld(wasm_ld):
    banner = subprocess.run(
        [wasm_ld, "--version"], capture_output=True, text=True
    ).stdout
    version = re.search(r"\bLLD (\d+)\.", banner)
    return version is not None and int(version[1]) >= OLDEST_USABLE_LLD


# Optional wasm-ld used by relocatable/linking tests.
wasm_ld_dirs = tool_dirs + [config.environment.get("PATH", "")]
wasm_ld = lit.util.which("wasm-ld", os.pathsep.join(wasm_ld_dirs))
if wasm_ld:
    llvm_config.add_tool_substitutions(
        [ToolSubst("wasm-ld", command=wasm_ld)], wasm_ld_dirs
    )
    if is_usable_lld(wasm_ld):
        config.available_features.add("wasm_ld")

# Optional LLVM-backend tools used by pure LLVM -> Wasm integration tests.
# (Includes explicit LLVM coroutine optimization pipeline via `opt`.)
llvm_backend_tools = [
    ToolSubst(
        "mlir-translate", command=FindTool("mlir-translate"), unresolved="ignore"
    ),
    ToolSubst("opt", command=FindTool("opt"), unresolved="ignore"),
    ToolSubst("llc", command=FindTool("llc"), unresolved="ignore"),
]
llvm_config.add_tool_substitutions(
    llvm_backend_tools, tool_dirs + [config.environment.get("PATH", "")]
)
if all(tool.was_resolved for tool in llvm_backend_tools) and wasm_ld:
    config.available_features.add("llvm_wasm_backend")

# Optional wasmtime execution integration tests (opt-in).
# Enabled only when cargo is available and RUN_WASMTIME_BENCH=1.
run_wasmtime_bench = os.environ.get("RUN_WASMTIME_BENCH", "") == "1"
cargo = shutil.which("cargo")
if run_wasmtime_bench and cargo:
    config.available_features.add("wasmtime_exec")
    run_wasm_manifest = os.path.join(
        config.wasm_src_root, "toolchain", "wasmtime-executor", "Cargo.toml"
    )
    run_wasm_cmd = (
        f"{cargo} run --quiet --manifest-path {run_wasm_manifest} --bin run_wasm_bin --"
    )
    config.substitutions.append(("%run_wasm_bin", run_wasm_cmd))

# Optional wizard-engine execution integration tests (opt-in).
# Enabled only when WIZARD_ENGINE_DIR is set and RUN_WIZARD_STACK_SWITCHING=1.
run_wizard_stack = os.environ.get("RUN_WIZARD_STACK_SWITCHING", "") == "1"
wizard_engine_dir = os.environ.get("WIZARD_ENGINE_DIR", "")
wizard_runner = os.path.join(
    config.wasm_src_root, "test", "integration", "stack-switching", "run_wizard_bin.py"
)
if (
    run_wizard_stack
    and wizard_engine_dir
    and os.path.isdir(wizard_engine_dir)
    and os.path.isfile(wizard_runner)
):
    config.available_features.add("wizard_exec")
    config.substitutions.append(
        ("%run_wizard_bin", f"{sys.executable} {wizard_runner}")
    )

llvm_config.with_environment(
    "PYTHONPATH",
    [
        os.path.join(config.mlir_obj_dir, "python_packages", "wasm"),
    ],
    append_path=True,
)

# Optional C-backend execution tests: relocatable objects emitted by wasm-emit
# are linked against wasi-libc and run under Node's WASI runtime. Enabled when
# a wasi-sdk (WASI_SDK_PATH, default /opt/wasi-sdk), node and wabt are present.
wasi_sdk_path = os.environ.get("WASI_SDK_PATH", "/opt/wasi-sdk")
wasi_sdk_ld = os.path.join(wasi_sdk_path, "bin", "wasm-ld")
wasi_libdir = os.path.join(wasi_sdk_path, "share", "wasi-sysroot", "lib", "wasm32-wasi")
wasi_crt1 = os.path.join(wasi_libdir, "crt1-command.o")
wasi_builtins = sorted(
    glob.glob(
        os.path.join(
            wasi_sdk_path,
            "lib",
            "clang",
            "*",
            "lib",
            "wasi",
            "libclang_rt.builtins-wasm32.a",
        )
    )
)
wasi_node = shutil.which("node")
wasi_runner = os.path.join(
    config.wasm_src_root, "toolchain", "wasi-executor", "run_wasi.mjs"
)
if (
    os.path.isfile(wasi_sdk_ld)
    and is_usable_lld(wasi_sdk_ld)
    and os.path.isfile(wasi_crt1)
    and wasi_builtins
    and wasi_node
    and os.path.isfile(wasi_runner)
    and "wabt" in config.available_features
):
    config.available_features.add("wasi_exec")
    config.substitutions.append(
        (
            "%wasi_link",
            (
                f"{wasi_sdk_ld} -m wasm32 -L{wasi_libdir} {wasi_crt1} -lc "
                f"{wasi_builtins[-1]} --stack-first -z stack-size=8388608"
            ),
        )
    )
    config.substitutions.append(("%run_wasi", f"{wasi_node} {wasi_runner}"))
    config.substitutions.append(
        (
            "%expect_exit",
            f"{sys.executable} "
            + os.path.join(
                config.wasm_src_root,
                "test",
                "integration",
                "c-backend",
                "expect_exit.py",
            ),
        )
    )

# The two halves of the ClangIR pipeline, taken from the driver so that the
# tests run exactly the pass sequence `wami cc` runs.
sys.path.insert(0, os.path.join(config.wasm_src_root, "scripts"))
from wami import pipelines  # noqa: E402
from wami.cc import WASI_TRIPLE  # noqa: E402

config.substitutions.append(
    (
        "%cir_to_core_pipeline",
        "--pass-pipeline='" + pipelines.builtin_module(pipelines.CIR_TO_CORE) + "'",
    )
)
config.substitutions.append(
    (
        "%core_contract_pipeline",
        "--pass-pipeline='"
        + pipelines.builtin_module(pipelines.CORE_CONTRACT_TO_WASMSTACK)
        + "'",
    )
)
config.substitutions.append(
    (
        "%cir_to_wasmstack_pipeline",
        "--pass-pipeline='"
        + pipelines.builtin_module(pipelines.CIR_TO_WASMSTACK)
        + "'",
    )
)

# Tests that start from C: %cir_clang writes ClangIR, and %wasi_clang is the
# compiler whose objects and calling convention the ClangIR frontend has to match.
wasi_target_flags = f"--target={WASI_TRIPLE} --sysroot=" + os.path.join(
    wasi_sdk_path, "share", "wasi-sysroot"
)
if "wasi_exec" in config.available_features and os.path.isfile(config.cir_clang):
    config.available_features.add("cir_clang")
    config.substitutions.append(
        ("%cir_clang", f"{config.cir_clang} {wasi_target_flags} -fclangir -emit-cir")
    )
    config.substitutions.append(
        (
            "%wasi_clang",
            os.path.join(wasi_sdk_path, "bin", "clang") + f" {wasi_target_flags}",
        )
    )
    config.substitutions.append(("%node", wasi_node))

"""Unit tests for executor helpers."""

from __future__ import annotations

from pathlib import Path

import pytest
from wami.aot import DOCKER_IMAGE, docker_command
from wami.devices import embed_wasm_header

pytestmark = pytest.mark.unit


class TestEmbedWasmHeader:
    def test_matches_xxd_include_format(self, tmp_path: Path):
        module = tmp_path / "module.wasm"
        module.write_bytes(bytes(range(14)))
        header = tmp_path / "wasm.h"

        embed_wasm_header(module, header)

        assert header.read_text() == (
            "unsigned char wasm_file[] = {\n"
            "  0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b,\n"
            "  0x0c, 0x0d\n"
            "};\n"
            "unsigned int wasm_file_len = 14;\n"
        )


class TestDockerCommand:
    def test_mounts_input_and_output_directories(self, tmp_path: Path):
        wasm = tmp_path / "in" / "a.wasm"
        aot = tmp_path / "out" / "a.aot"

        cmd = docker_command(wasm, aot, ["--opt-level=3"])

        assert f"{wasm.parent}:/input_dir" in cmd
        assert f"{aot.parent}:/output_dir" in cmd
        assert cmd[-4:-2] == [DOCKER_IMAGE, "/bin/bash"]
        assert "--opt-level=3 /workspace/input.wasm" in cmd[-1]

    def test_quotes_names_and_flags_for_the_container_shell(self, tmp_path: Path):
        wasm = tmp_path / "my module.wasm"
        aot = tmp_path / "out put.aot"

        script = docker_command(wasm, aot, ["--cpu=a b; rm -rf /"])[-1]

        assert "cp '/input_dir/my module.wasm' /workspace/input.wasm" in script
        assert "'--cpu=a b; rm -rf /'" in script
        assert "'/output_dir/out put.aot'" in script

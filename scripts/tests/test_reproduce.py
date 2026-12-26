"""Unit tests for the reproduce helpers."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from wami.reproduce import ReproduceOptions, select_perf_rows

pytestmark = pytest.mark.unit


def _row(**overrides) -> dict:
    row = {
        "device": "local_wasmtime",
        "size": "small",
        "tag": "2mm",
        "compiler": "wami",
        "binaryen_opt_level": 2,
    }
    row.update(overrides)
    return row


class TestSelectPerfRows:
    opts = ReproduceOptions(
        results_dir=Path("results"), benchmark_filter=re.compile("^(2mm|atax)$")
    )

    def test_keeps_wami_rows_at_measured_binaryen_levels(self):
        rows = [_row(binaryen_opt_level=level) for level in range(5)]

        selected = select_perf_rows(rows, self.opts)

        assert [row["binaryen_opt_level"] for row in selected] == [0, 2, 4]

    def test_keeps_llvm_rows_only_at_o3(self):
        rows = [_row(compiler="llvm", llvm_opt_level=level) for level in range(4)]

        selected = select_perf_rows(rows, self.opts)

        assert [row["llvm_opt_level"] for row in selected] == [3]

    @pytest.mark.parametrize(
        "mismatch",
        [{"device": "mcu"}, {"size": "large"}, {"tag": "3mm"}],
    )
    def test_drops_rows_for_other_devices_sizes_and_benchmarks(self, mismatch):
        assert select_perf_rows([_row(**mismatch)], self.opts) == []

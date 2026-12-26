"""Run a command and succeed only if it exits with the expected status.

Usage: expect_exit.py <status> <command> [args...]

The command's stdout and stderr pass through unchanged so the output can still
be piped into FileCheck.
"""

import subprocess
import sys


def main() -> int:
    expected = int(sys.argv[1])
    actual = subprocess.run(sys.argv[2:], check=False).returncode
    if actual == expected:
        return 0
    print(f"expected exit status {expected}, got {actual}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())

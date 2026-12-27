"""Check that the time a command takes is proportional to the size of its input.

Usage: expect_linear_time.py <small input> <large input> <command>...

Runs the command on each input, passed as the last argument, and compares CPU
times, which unlike elapsed time do not depend on what else the machine runs.
"""

import os
import resource
import subprocess
import sys

# Caches make large inputs slower per byte, the more so on a busy machine. The
# inputs should differ enough in size to tell this from quadratic time.
TOLERATED_SLOWDOWN = 4


def cpu_seconds(command: list[str]) -> float:
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    return after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime


def main() -> None:
    small, large, *command = sys.argv[1:]
    size_ratio = os.path.getsize(large) / os.path.getsize(small)
    small_time = cpu_seconds([*command, small])
    large_time = cpu_seconds([*command, large])
    summary = (
        f"{size_ratio:.1f} times the input takes {large_time / small_time:.1f} "
        f"times as long ({small_time:.2f} s, {large_time:.2f} s)"
    )
    if large_time > TOLERATED_SLOWDOWN * size_ratio * small_time:
        sys.exit(f"error: not linear: {summary}")
    print(summary)


if __name__ == "__main__":
    main()

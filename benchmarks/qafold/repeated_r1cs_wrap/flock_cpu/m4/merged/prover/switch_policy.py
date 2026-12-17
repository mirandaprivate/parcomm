#!/usr/bin/env python3
"""Apply the 8B W8A8 policy before the unmodified v7 driver commits to the input."""
import json
import os
from pathlib import Path
import sys


def select_options(args, argv, capacities):
    # The driver assigns defaults to both of these even when the caller omitted
    # them. Distinguish an explicit zero switch count or terminal bound.
    explicit = {arg.partition("=")[0] for arg in argv}
    if (args.outer_version != 7 or args.field != "f65521-ext8"
            or (args.interleave_log, args.packed_log) != (7, 4)
            or explicit.intersection({"--merged-switches", "--terminal-log", "--optimize-merged"})):
        return argv
    capacity = json.loads(args.hidden_capacity.read_bytes())
    if capacity != capacities["8b8"] or any(type(v) is not int for v in capacity.values()):
        return argv
    # The byte-minimum plan has a 2^17 terminal. Keep the width fixed and
    # let the native planner derive the 2^10 terminal from the two switches.
    return [v for v in argv if v != "--optimize-inner"] + ["--merged-switches", "2"]


def main():
    wrap = Path(sys.argv.pop(1)).resolve(strict=True)
    sys.path.insert(0, str(wrap))
    sys.argv[0] = str(wrap / "run_outer.py")
    from run_outer import arguments

    args = arguments()
    try:
        profiles = json.loads((wrap / "model-capacities.json").read_bytes())
        opts = select_options(args, sys.argv[1:], profiles)
    except (ValueError, OSError, KeyError):
        sys.exit("run_v7: cannot read public capacity or model profiles")
    os.execv(sys.executable, [sys.executable, "-B", sys.argv[0], *opts])


if __name__ == "__main__":
    main()

"""Recover the PR Impact Analyzer matrix from the agent's console output.

The agent is told to write ``test_matrix.json`` itself, but a model can still
print the JSON and skip the write. When the file is missing, scan the captured
log for the last JSON object that looks like a matrix and write it out, so one
skipped tool call does not fail the whole PR verification run.

Usage: extract_agent_matrix.py <agent_log> <matrix_file>
Exit codes: 0 written or already present, 1 nothing usable found.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _candidates(text: str):
    # strict=False: the console wraps long strings, leaving raw newlines inside them
    decoder = json.JSONDecoder(strict=False)
    for start in (m.start() for m in re.finditer(r"\{", text)):
        try:
            value, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and isinstance(value.get("matrix"), list) and (
            "run_all" in value or "skip_tests" in value
        ):
            yield value


def main(log_path: str, matrix_path: str) -> int:
    target = Path(matrix_path)
    if target.is_file():
        print(f"{target} already written by the agent")
        return 0
    log = Path(log_path)
    if not log.is_file():
        print(f"::error::Agent log {log} not found")
        return 1
    found = list(_candidates(ANSI.sub("", log.read_text(errors="replace"))))
    if not found:
        print("::error::Agent did not write the matrix file and printed no matrix JSON")
        return 1
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(found[-1], indent=2))
    print(f"::warning::Agent skipped writing {target}; recovered the matrix from its output")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))

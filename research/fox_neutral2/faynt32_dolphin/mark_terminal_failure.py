"""Mark an already-recorded timeout as terminal without overwriting evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from orchestrate import _write_json


def mark(game_root: Path, attempt_number: int) -> dict:
    output = game_root / "terminal_failure.json"
    if output.exists():
        raise RuntimeError(f"refusing to overwrite {output}")
    rows = json.loads((game_root / "attempts.json").read_text())
    matches = [row for row in rows if int(row["attempt"]) == attempt_number]
    if len(matches) != 1 or matches[0].get("returncode") != 124:
        raise ValueError("terminal marker requires one recorded returncode 124")
    payload = {**matches[0], "reason": "external_timeout", "retry": False,
               "score": None}
    _write_json(output, payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game_root", type=Path)
    parser.add_argument("attempt", type=int)
    args = parser.parse_args()
    print(json.dumps(mark(args.game_root, args.attempt), sort_keys=True))


if __name__ == "__main__":
    main()

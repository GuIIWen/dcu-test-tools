#!/usr/bin/env python3
"""Maintainer script: regenerate schemas/*.schema.json from dcu_test_tools/spec.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dcu_test_tools.spec import export_schemas


def main() -> int:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else (REPO_ROOT / "schemas")
    written = export_schemas(out_dir)
    sys.stdout.write(json.dumps({"written": [str(p) for p in written]}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

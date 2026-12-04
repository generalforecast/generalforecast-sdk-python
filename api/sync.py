# SPDX-FileCopyrightText: General Forecast, Inc.
# SPDX-License-Identifier: MIT

"""Copy the API spec from a gfi checkout and pin the commit it came from.

gfi's `gf/api/openapi.yaml` is the contract; `api/openapi.yaml` here is a
copy of it, byte for byte, at one gfi commit. This script reads the spec at
a git ref of a gfi checkout (not its working tree, so local edits never
leak in), writes the copy and `api/pin.toml` with the commit and the copy's
SHA-256, and regenerates the types. `tests/test_spec_pin.py` fails when the
copy no longer matches its pin, so the spec only changes through here.

    uv run python api/sync.py ../gfi            # gfi's origin/main
    uv run python api/sync.py ../gfi --ref v1.4  # another ref
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "api" / "openapi.yaml"
PIN = ROOT / "api" / "pin.toml"
UPSTREAM = "gf/api/openapi.yaml"


def git(checkout: Path, *args: str) -> bytes:
    """A git command's output in the gfi checkout."""
    return subprocess.run(
        ["git", "-C", str(checkout), *args], check=True, capture_output=True
    ).stdout


def pin_text(commit: str, digest: str) -> str:
    """The pin file's text."""
    return (
        "# api/openapi.yaml is gfi's gf/api/openapi.yaml at this commit.\n"
        "# Written by api/sync.py; tests/test_spec_pin.py checks the copy against it.\n"
        f'commit = "{commit}"\n'
        f'sha256 = "{digest}"\n'
    )


def main(argv: list[str] | None = None) -> int:
    """Copy the spec at a ref, write the pin, and regenerate the types."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("gfi", type=Path, help="a gfi checkout")
    parser.add_argument(
        "--ref", default="origin/main", help="the gfi ref (default: origin/main)"
    )
    args = parser.parse_args(argv)
    commit = git(args.gfi, "rev-parse", "--verify", f"{args.ref}^{{commit}}")
    commit_id = commit.decode().strip()
    body = git(args.gfi, "show", f"{commit_id}:{UPSTREAM}")
    SPEC.write_bytes(body)
    PIN.write_text(pin_text(commit_id, hashlib.sha256(body).hexdigest()))
    sys.path.insert(0, str(ROOT / "api"))
    import generate

    generate.main([])
    print(f"api/openapi.yaml is gfi {commit_id[:12]}'s {UPSTREAM}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

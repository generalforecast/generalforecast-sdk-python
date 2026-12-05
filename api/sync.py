# SPDX-FileCopyrightText: General Forecast, Inc.
# SPDX-License-Identifier: MIT

"""Copy gfi's API spec into api/openapi.yaml, pinned by commit and digest.

gfi's `gf/api/openapi.yaml` is the contract. `api/openapi.yaml` is a copy
of it at one gfi commit, and `api/pin.json` names that commit and the
copy's SHA-256. While a server change the SDK needs is still on an open gfi
branch, the pin can name it under `merge`, with the commit it branched from
as its `base`: the copy is then the three-way merge of the branch's spec
onto the pinned commit's (`git merge-file`), and must merge cleanly.

    uv run python api/sync.py --gfi ../gfi                 # gfi's origin/main
    uv run python api/sync.py --gfi ../gfi --ref origin/x  # another ref
    uv run python api/sync.py --gfi ../gfi --ref origin/x --merge origin/y
    uv run python api/sync.py --check                      # the copy matches its pin
    uv run python api/sync.py --check --upstream           # and gfi still serves it
    uv run python api/sync.py --check --upstream --release # and it is all on gfi's main

Without `--gfi`, the spec is read from GitHub with `gh`, which needs read
access to generalforecast/gfi (`GH_TOKEN`). A refresh regenerates the
Python and TypeScript types.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "api" / "openapi.yaml"
PIN = ROOT / "api" / "pin.json"
REPOSITORY = "generalforecast/gfi"
UPSTREAM = "gf/api/openapi.yaml"


class Failed(Exception):
    """A check or a step that failed, with what to do."""


def _run(*args: str, input: bytes | None = None) -> bytes:
    try:
        return subprocess.run(
            list(args), check=True, capture_output=True, input=input
        ).stdout
    except FileNotFoundError:
        raise Failed(f"`{args[0]}` is not installed") from None
    except subprocess.CalledProcessError as error:
        detail = error.stderr.decode(errors="replace").strip().splitlines()
        raise Failed(
            f"`{' '.join(args[:3])}` failed: {detail[-1] if detail else error}"
        ) from None


class Source:
    """Where gfi's commits are read: a local checkout, or GitHub through `gh`."""

    def __init__(self, checkout: Path | None) -> None:
        self.checkout = checkout

    def commit(self, ref: str) -> str:
        """The full commit id a ref names."""
        if self.checkout is not None:
            out = _run(
                "git",
                "-C",
                str(self.checkout),
                "rev-parse",
                "--verify",
                f"{ref}^{{commit}}",
            )
            return out.decode().strip()
        out = _run(
            "gh",
            "api",
            f"repos/{REPOSITORY}/commits/{ref.removeprefix('origin/')}",
            "--jq",
            ".sha",
        )
        return out.decode().strip()

    def spec(self, commit: str) -> bytes:
        """The spec's bytes at a commit."""
        if self.checkout is not None:
            return _run("git", "-C", str(self.checkout), "show", f"{commit}:{UPSTREAM}")
        return _run(
            "gh", "api", "-H", "Accept: application/vnd.github.raw",
            f"repos/{REPOSITORY}/contents/{UPSTREAM}?ref={commit}",
        )  # fmt: skip

    def base(self, one: str, other: str) -> str:
        """The commit two commits branched from."""
        if self.checkout is not None:
            return (
                _run("git", "-C", str(self.checkout), "merge-base", one, other)
                .decode()
                .strip()
            )
        out = _run(
            "gh",
            "api",
            f"repos/{REPOSITORY}/compare/{one}...{other}",
            "--jq",
            ".merge_base_commit.sha",
        )
        return out.decode().strip()

    def on_main(self, commit: str) -> bool:
        """Whether a commit is gfi's main or one of its ancestors."""
        if self.checkout is not None:
            done = subprocess.run(
                ["git", "-C", str(self.checkout), "merge-base", "--is-ancestor", commit, "origin/main"],
                capture_output=True, check=False,
            )  # fmt: skip
            return done.returncode == 0
        out = _run(
            "gh",
            "api",
            f"repos/{REPOSITORY}/compare/main...{commit}",
            "--jq",
            ".status",
        )
        return out.decode().strip() in ("identical", "behind")


def merged(source: Source, pin: dict[str, Any]) -> bytes:
    """The spec a pin names: its commit's, with each `merge` branch's merged onto it."""
    body = source.spec(pin["commit"])
    for branch in pin.get("merge", ()):
        with tempfile.TemporaryDirectory() as scratch:
            ours, base, theirs = (Path(scratch) / n for n in ("ours", "base", "theirs"))
            ours.write_bytes(body)
            base.write_bytes(source.spec(branch["base"]))
            theirs.write_bytes(source.spec(branch["commit"]))
            done = subprocess.run(
                ["git", "merge-file", "-p", str(ours), str(base), str(theirs)],
                capture_output=True,
                check=False,
            )
            if done.returncode != 0:
                raise Failed(
                    f"gfi {branch['commit'][:12]}'s spec does not merge cleanly onto "
                    f"{pin['commit'][:12]}'s; pin a commit that has both"
                )
            body = done.stdout
    return body


def digest(body: bytes) -> str:
    """The copy's SHA-256, as the pin keeps it."""
    return hashlib.sha256(body).hexdigest()


def read_pin() -> dict[str, Any]:
    """The pin, as api/pin.json holds it."""
    return json.loads(PIN.read_text())


def refresh(source: Source, ref: str, merges: list[str]) -> str:
    """Writes the copy and the pin for `ref`, with `merges` merged onto it, and regenerates the types."""
    commit = source.commit(ref)
    pin: dict[str, Any] = {"repository": REPOSITORY, "path": UPSTREAM, "commit": commit}
    if merges:
        pin["merge"] = []
        for branch in merges:
            head = source.commit(branch)
            pin["merge"].append({"commit": head, "base": source.base(commit, head)})
    body = merged(source, pin)
    pin["sha256"] = digest(body)
    SPEC.write_bytes(body)
    PIN.write_text(json.dumps(pin, indent=2) + "\n")
    sys.path.insert(0, str(ROOT / "api"))
    import generate

    generate.main([])
    return commit


def check(source: Source | None, release: bool) -> None:
    """Checks the copy against its pin; with `source`, against gfi itself.

    Raises:
        Failed: Naming what differs and how to refresh.
    """
    pin = read_pin()
    if digest(SPEC.read_bytes()) != pin["sha256"]:
        raise Failed(
            "api/openapi.yaml does not match api/pin.json; edit gfi's spec instead and "
            "refresh the copy with `uv run python api/sync.py --gfi ../gfi`"
        )
    if source is None:
        return
    found = digest(merged(source, pin))
    if found != pin["sha256"]:
        raise Failed(
            f"gfi {pin['commit'][:12]}'s spec has digest {found}, not the pinned "
            f"{pin['sha256']}; refresh the copy"
        )
    if release:
        pending = [b["commit"][:12] for b in pin.get("merge", ())]
        if pending:
            raise Failed(
                f"the spec merges gfi branches not yet on main ({', '.join(pending)}); "
                "release once they merge, after `api/sync.py` pins main"
            )
        if not source.on_main(pin["commit"]):
            raise Failed(
                f"gfi {pin['commit'][:12]} is not on gfi's main; pin a commit of main"
            )


def main(argv: list[str] | None = None) -> int:
    """Refreshes the copy, or checks it."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--gfi", type=Path, help="a gfi checkout (default: GitHub, through gh)"
    )
    parser.add_argument(
        "--ref", default="origin/main", help="the gfi ref to pin (default: origin/main)"
    )
    parser.add_argument(
        "--merge", action="append", default=[], metavar="REF",
        help="an open gfi branch whose spec is merged onto the ref's (repeatable)",
    )  # fmt: skip
    parser.add_argument(
        "--check", action="store_true", help="check the copy against its pin"
    )
    parser.add_argument(
        "--upstream", action="store_true", help="with --check, also read gfi"
    )
    parser.add_argument(
        "--release", action="store_true",
        help="with --upstream, also require the pin to be on gfi's main, with no branch merged",
    )  # fmt: skip
    args = parser.parse_args(argv)
    source = Source(args.gfi)
    try:
        if args.check:
            check(source if args.upstream else None, args.release)
            where = "gfi's spec" if args.upstream else "its pin"
            print(f"api/openapi.yaml matches {where}", file=sys.stderr)
            return 0
        commit = refresh(source, args.ref, args.merge)
    except Failed as failure:
        print(f"error: {failure}", file=sys.stderr)
        return 1
    print(f"api/openapi.yaml is gfi {commit[:12]}'s {UPSTREAM}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

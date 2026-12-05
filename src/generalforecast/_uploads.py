# SPDX-FileCopyrightText: General Forecast, Inc.
# SPDX-License-Identifier: MIT

"""A table on its way up: the bytes an upload sends, and the session it can resume.

An upload never holds its table whole. A Parquet or Arrow file goes up as it
is, read a slice at a time; anything else (a CSV, a frame, an iterator of
record batches) is written to a temporary Parquet file a batch at a time
first. Either way the table's digest is read a batch at a time beside it.

An upload of a file keeps its session in a small state file next to it
(`.<name>.gf-upload`), or in the user's cache directory where that cannot be
written, so an upload cut off by a dropped connection or a restart goes on
from the bytes the service holds. The state names the server, project,
context and version, and what identifies the bytes: the file's size and
modification time, or the digest of the Parquet written from it.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import mmap
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from generalforecast import _data

# The formats the service takes as they are, by file suffix: their bytes go
# up unchanged.
RAW = {".parquet": "parquet", ".pq": "parquet", ".arrow": "arrow", ".feather": "arrow"}
STATE_SUFFIX = ".gf-upload"


@dataclass
class Upload:
    """The bytes of one upload and what the service is told of them.

    `body` is sliced a chunk at a time and never read whole. `fingerprint`
    says which bytes these are, for resuming; None where they cannot be
    told apart from another run's, as rows held in memory.
    """

    body: Any
    size: int
    format: str
    digest: str
    rows: int
    columns: int
    file: str | None
    label: str
    fingerprint: dict[str, Any] | None = None
    state_path: Path | None = None
    _close: list[Any] = field(default_factory=list)

    def announcement(self) -> dict[str, Any]:
        """The upload's `data`, as a context's create or new version sends it."""
        return {
            "format": self.format,
            "bytes": self.size,
            "file": self.file,
            "digest": self.digest,
            "rows": self.rows,
        }

    def close(self) -> None:
        """Lets go of the file and any temporary copy."""
        for item in reversed(self._close):
            with contextlib.suppress(OSError, ValueError, BufferError):
                item.close()
        self._close.clear()


def _path(data: Any) -> Path | None:
    if isinstance(data, (str, os.PathLike)):
        path = Path(os.fspath(data)).expanduser()
        return path if path.is_file() else None
    return None


def prepare(data: Any, *, what: str = "data") -> Upload:
    """The upload of rows: a Parquet or Arrow file as it is, anything else as Parquet written a batch at a time.

    Raises:
        InvalidInput: For rows that cannot be read as a table.
    """
    path = _path(data)
    if path is not None and path.suffix.lower() in RAW:
        digest = _data.digest_of(path, what=what)
        file = path.open("rb")
        body = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        stat = path.stat()
        return Upload(
            body=body,
            size=len(body),
            format=RAW[path.suffix.lower()],
            digest=digest.finish(),
            rows=digest.rows,
            columns=len(digest.schema or ()),
            file=path.name,
            label=path.name,
            fingerprint={
                "file": str(path.resolve()),
                "bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            },
            state_path=state_path(path),
            _close=[file, body],
        )
    spooled = _data.spooled(data, what=what)
    fingerprint = None
    if path is not None:
        # Parquet written from the same rows is the same bytes, so a restart
        # writes the bytes the session holds again; their digest says so.
        fingerprint = {
            "file": str(path.resolve()),
            "sha256": hashlib.sha256(spooled.body).hexdigest(),
        }
    return Upload(
        body=spooled.body,
        size=len(spooled.body),
        format="parquet",
        digest=spooled.digest,
        rows=spooled.rows,
        columns=spooled.columns,
        file=path.name if path is not None else None,
        label=path.name if path is not None else "rows",
        fingerprint=fingerprint,
        state_path=state_path(path) if path is not None else None,
        _close=[spooled],
    )


def state_path(source: Path) -> Path:
    """Where an upload of `source` keeps its session: beside it, else in the user's cache directory."""
    beside = source.parent / f".{source.name}{STATE_SUFFIX}"
    if os.access(source.parent, os.W_OK):
        return beside
    key = hashlib.sha256(str(source.resolve()).encode()).hexdigest()[:32]
    return cache_home() / "uploads" / f"{key}{STATE_SUFFIX}"


def cache_home() -> Path:
    """The user's cache directory for the SDK."""
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "generalforecast"


def saved(upload: Upload, where: str, context: str) -> dict[str, Any] | None:
    """The session an earlier run of this upload kept, when it is for the same bytes, server, project and context."""
    if upload.state_path is None or upload.fingerprint is None:
        return None
    try:
        found = json.loads(upload.state_path.read_text())
    except (OSError, ValueError):
        return None
    same = (
        isinstance(found, dict)
        and found.get("where") == where
        and found.get("context") == context
        and found.get("digest") == upload.digest
        and found.get("bytes") == upload.size
        and found.get("fingerprint") == upload.fingerprint
    )
    return found if same else None


def save(upload: Upload, where: str, context: str, target: dict[str, Any]) -> None:
    """Keeps an open upload's session, readable by the user alone, so a later run resumes it."""
    if upload.state_path is None or upload.fingerprint is None:
        return
    state = {
        "where": where,
        "context": context,
        "digest": upload.digest,
        "bytes": upload.size,
        "fingerprint": upload.fingerprint,
        **target,
    }
    with contextlib.suppress(OSError):
        upload.state_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(
            upload.state_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600
        )
        with os.fdopen(descriptor, "w") as file:
            json.dump(state, file)


def forget(upload: Upload) -> None:
    """Removes an upload's kept session, once it is done or gone."""
    if upload.state_path is not None:
        with contextlib.suppress(OSError):
            upload.state_path.unlink()

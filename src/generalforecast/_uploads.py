# SPDX-FileCopyrightText: General Forecast, Inc.
# SPDX-License-Identifier: MIT

"""Uploads left open, so an upload cut short resumes in the next process.

An upload to a signed resumable URL keeps its session on the object store
for days. While its bytes go up, gf keeps the session's URL in a private
file under `~/.config/gf/uploads/`, named by a hash of the client's server
and credential, what is uploaded (`context adult`), the table's digest and
its size. The next upload of the same rows there finds it, asks the
session how many bytes it holds, and sends the rest. The file goes once the
upload is done, or when it is older than KEEP_SECONDS. Where private files
are not supported nothing is kept, and an upload starts again from its
first byte.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import time
from typing import Any

from generalforecast import _auth, _files
from generalforecast.errors import Error

# How long an open upload is remembered; an object store keeps a resumable
# session for about a week.
KEEP_SECONDS = 6 * 86400.0
_LIMIT = 16384

LOG = logging.getLogger("generalforecast.uploads")


def _folder() -> Any:
    return _auth.config_dir() / "uploads"


def key(scope: str, what: str, digest: str, size: int) -> str:
    """The name an open upload is kept under."""
    text = "\0".join((scope, what, digest, str(size)))
    return hashlib.sha256(text.encode()).hexdigest()[:32]


def find(name: str) -> dict[str, Any] | None:
    """The open upload kept under `name`, when there is one young enough to resume."""
    if not _files.secure_persistence_supported():
        return None
    try:
        raw = _files.read_private(
            _folder() / f"{name}.json", limit=_LIMIT, missing_ok=True
        )
        record = json.loads(raw) if raw else None
    except (Error, ValueError) as error:
        # A record that cannot be read is no reason to fail an upload: it
        # only loses the resume, and the upload starts from its first byte.
        LOG.debug("cannot read the open upload %s: %s", name, error)
        forget(name)
        return None
    if not isinstance(record, dict) or not isinstance(record.get("url"), str):
        return None
    if time.time() - float(record.get("saved") or 0) > KEEP_SECONDS:
        forget(name)
        return None
    return record


def keep(name: str, record: dict[str, Any]) -> None:
    """Remembers an open upload, so another process can resume it."""
    if not _files.secure_persistence_supported():
        return
    _prune()
    body = json.dumps({**record, "saved": time.time()}).encode()
    try:
        _files.write_private(_folder() / f"{name}.json", body)
    except (Error, OSError) as error:
        # Not remembering it loses only the resume.
        LOG.debug("cannot keep the open upload %s: %s", name, error)


def forget(name: str) -> None:
    """Forgets an upload that finished or can no longer be resumed."""
    with contextlib.suppress(OSError):
        (_folder() / f"{name}.json").unlink()


def _prune() -> None:
    """Forgets uploads too old to resume, which no one came back to."""
    folder = _folder()
    if not folder.is_dir():
        return
    cutoff = time.time() - KEEP_SECONDS
    for path in folder.glob("*.json"):
        with contextlib.suppress(OSError):
            if os.lstat(path).st_mtime < cutoff:
                path.unlink()

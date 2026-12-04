# SPDX-FileCopyrightText: General Forecast, Inc.
# SPDX-License-Identifier: MIT

"""Owner-private local files: no-follow reads, atomic 0600 writes and locks.

Importing this module is portable. Calls fail with a typed `Unsupported`
where the platform cannot provide no-follow opens, POSIX modes or advisory
locks, instead of silently persisting state with weaker guarantees. Every
other refusal names the file and says how to fix it.
"""

import contextlib
import errno
import os
import secrets
import stat
import time
from collections.abc import Generator
from pathlib import Path

from generalforecast.errors import Error, InvalidInput, Unsupported

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None

_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
# How often a lock file's creation is retried after a racing creator's ENOENT.
_CREATE_ATTEMPTS = 50


def secure_persistence_supported() -> bool:
    """Reports whether owner-private persistence is enforceable on this host."""
    return (
        os.name == "posix"
        and bool(_NOFOLLOW and _DIRECTORY)
        and fcntl is not None
        and hasattr(os, "geteuid")
    )


def shown(path: str | os.PathLike[str]) -> str:
    """A path as messages show it, under the home directory as `~/...`."""
    text, home = str(path), str(Path.home())
    return "~" + text[len(home) :] if text.startswith(home + os.sep) else text


def _supported() -> None:
    if not secure_persistence_supported():
        raise Unsupported("owner-only files are not supported on this platform")


def _remake(path: str | os.PathLike[str]) -> str:
    return f"remove `{shown(path)}`, then run the command again"


def _private(info: os.stat_result, path: str | os.PathLike[str]) -> None:
    """Refuses anything but a regular file the current user owns and no one else can open."""
    where = shown(path)
    if not stat.S_ISREG(info.st_mode):
        raise InvalidInput(f"`{where}` is not a regular file", hint=_remake(path))
    if info.st_uid != os.geteuid():
        raise InvalidInput(f"`{where}` belongs to another user", hint=_remake(path))
    mode = stat.S_IMODE(info.st_mode)
    if mode & 0o077:
        opened = "readable" if mode & 0o044 else "writable" if mode & 0o022 else "open"
        raise InvalidInput(
            f"`{where}` is {opened} by other users",
            note=f"its mode is {mode:04o}; it holds secrets, so gf keeps it 0600",
            hint=f"run `chmod 600 {where}`",
        )


def _unopenable(error: OSError, path: str | os.PathLike[str]) -> Error:
    """The error for a private file that cannot be opened, naming it and its errno.

    A link refused by `O_NOFOLLOW` is not a private regular file; any other
    failure says what the system reported.
    """
    code = errno.errorcode.get(error.errno or 0, "unknown")
    where = shown(path)
    if error.errno in (errno.ELOOP, errno.EMLINK):
        return InvalidInput(
            f"`{where}` is a link, not a private file", note=code, hint=_remake(path)
        )
    reason = os.strerror(error.errno or 0).lower()
    return InvalidInput(f"cannot open `{where}`: {reason}", note=code)


def _directory(path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    return os.open(path.parent, os.O_RDONLY | _DIRECTORY | _CLOEXEC)


def read_private(
    path: str | os.PathLike[str], *, limit: int, missing_ok: bool = False
) -> bytes | None:
    """Reads at most limit bytes from an owner-only regular file, never a link."""
    _supported()
    try:
        fd = os.open(path, os.O_RDONLY | _NOFOLLOW | _CLOEXEC | _NONBLOCK)
    except FileNotFoundError:
        if missing_ok:
            return None
        raise InvalidInput(f"no file at `{shown(path)}`") from None
    except OSError as error:
        raise _unopenable(error, path) from error
    try:
        _private(os.fstat(fd), path)
        chunks, size = [], 0
        while size <= limit and (chunk := os.read(fd, limit + 1 - size)):
            chunks.append(chunk)
            size += len(chunk)
    finally:
        os.close(fd)
    if size > limit:
        raise InvalidInput(
            f"`{shown(path)}` is too large: more than {limit:,} bytes",
            hint=_remake(path),
        )
    return b"".join(chunks)


def write_private(path: str | os.PathLike[str], data: bytes) -> None:
    """Atomically replaces path with a fsynced 0600 file in the same directory."""
    _supported()
    target = Path(path)
    directory = _directory(target)
    temporary = f".{target.name}.{secrets.token_hex(8)}.tmp"
    try:
        try:
            found = os.stat(target.name, dir_fd=directory, follow_symlinks=False)
            _private(found, target)
        except FileNotFoundError:
            pass
        fd = os.open(
            temporary,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW | _CLOEXEC,
            0o600,
            dir_fd=directory,
        )
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view) :]
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(temporary, target.name, src_dir_fd=directory, dst_dir_fd=directory)
        os.fsync(directory)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary, dir_fd=directory)
        raise
    finally:
        os.close(directory)


@contextlib.contextmanager
def private_lock(path: str | os.PathLike[str]) -> Generator[None]:
    """Holds an exclusive advisory lock on the owner-only path.lock sibling."""
    _supported()
    assert fcntl is not None
    target = Path(path)
    directory = _directory(target)
    lock = target.with_name(target.name + ".lock")
    try:
        fd = _open_lock(lock.name, directory)
    except OSError as error:
        raise _unopenable(error, lock) from error
    finally:
        os.close(directory)
    try:
        _private(os.fstat(fd), lock)
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _open_lock(name: str, directory: int) -> int:
    """Opens or creates a lock file, retrying a create that lost a race.

    On macOS, when several processes or threads create the same new file at
    once with `O_CREAT`, the losers can fail with ENOENT although the file
    exists a moment later; opening it again succeeds. Any other errno, or
    ENOENT that persists, is raised as it is.
    """
    for attempt in range(_CREATE_ATTEMPTS):
        try:
            return os.open(
                name,
                os.O_RDWR | os.O_CREAT | _NOFOLLOW | _CLOEXEC,
                0o600,
                dir_fd=directory,
            )
        except FileNotFoundError:
            if attempt == _CREATE_ATTEMPTS - 1:
                raise
            time.sleep(0.001 * (attempt + 1))
    raise AssertionError("unreachable")

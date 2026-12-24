"""Storage abstraction: the same pipeline writes to a local folder, a Databricks
Unity Catalog Volume (``/Volumes/...``, a POSIX path) or any fsspec URL
(``abfss://`` on ADLS Gen2, ``s3://``, ``gs://``, ``memory://`` in tests).

Design: stages keep working on a local directory (``RunStore.local_dir``). For a
POSIX location that directory *is* the run directory. For a URL the store pulls the
remote run directory into a private staging folder before the stage and pushes it
back afterwards, so modelling code never needs to know where the run lives.

The single-open seal of the final test is written straight to the destination with
an exclusive create *before* any test label is read (see :meth:`RunStore.create_exclusive`).
"""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any, Iterator

from .config import is_uri, resolve_location


def _fs_and_path(uri: str) -> tuple[Any, str]:
    try:
        import fsspec
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise ImportError(
            f"Location {uri!r} needs fsspec (pip install 'banking-crm-next-best-offer[cloud]')."
        ) from exc
    fs, path = fsspec.core.url_to_fs(uri)
    return fs, path


def join(location: str, *parts: str) -> str:
    """Join path segments for both POSIX paths and URLs."""
    base = str(location).rstrip("/\\")
    tail = "/".join(str(p).strip("/\\") for p in parts if str(p))
    if not tail:
        return base
    if is_uri(base):
        return f"{base}/{tail}"
    return str(Path(base) / tail)


def exists(location: str) -> bool:
    if is_uri(location):
        fs, path = _fs_and_path(location)
        return bool(fs.exists(path))
    return Path(location).exists()


def read_text(location: str) -> str:
    if is_uri(location):
        fs, path = _fs_and_path(location)
        with fs.open(path, "rb") as handle:
            return handle.read().decode("utf-8")
    return Path(location).read_text(encoding="utf-8")


@contextmanager
def open_binary(location: str) -> Iterator[Any]:
    """Open a file for streaming reads (pandas.read_csv accepts the handle)."""
    if is_uri(location):
        fs, path = _fs_and_path(location)
        with fs.open(path, "rb") as handle:
            yield handle
    else:
        with Path(location).open("rb") as handle:
            yield handle


class RunStore:
    """One immutable run directory, local or remote, addressed by ``location``."""

    def __init__(self, location: str | Path) -> None:
        self.location = resolve_location(location)
        self.remote = is_uri(self.location)
        self._staging: tempfile.TemporaryDirectory[str] | None = None
        if self.remote:
            self._staging = tempfile.TemporaryDirectory(prefix="nbo-run-")
            self.local_dir = Path(self._staging.name) / self.run_id
        else:
            self.local_dir = Path(self.location)

    @property
    def run_id(self) -> str:
        return self.location.rstrip("/\\").replace("\\", "/").rsplit("/", 1)[-1]

    # -- remote sync -------------------------------------------------------------
    def pull(self) -> None:
        """Copy the remote run directory into the staging folder (no-op when local)."""
        if not self.remote:
            return
        fs, path = _fs_and_path(self.location)
        if fs.exists(path):
            if self.local_dir.exists():
                shutil.rmtree(self.local_dir)
            self.local_dir.mkdir(parents=True, exist_ok=True)
            for remote_file in fs.find(path):
                rel = remote_file[len(path.rstrip("/")) + 1:]
                target = self.local_dir / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                fs.get_file(remote_file, str(target))

    def push(self) -> None:
        """Upload every staged file to the remote run directory (no-op when local)."""
        if not self.remote or not self.local_dir.exists():
            return
        fs, path = _fs_and_path(self.location)
        for local_file in sorted(p for p in self.local_dir.rglob("*") if p.is_file()):
            rel = local_file.relative_to(self.local_dir).as_posix()
            remote_file = f"{path.rstrip('/')}/{rel}"
            parent = remote_file.rsplit("/", 1)[0]
            fs.makedirs(parent, exist_ok=True)
            fs.put_file(str(local_file), remote_file)

    def has(self, name: str) -> bool:
        """Whether ``name`` exists at the destination (remote truth, not the staging copy)."""
        if self.remote:
            return exists(join(self.location, name))
        return (self.local_dir / name).exists()

    def create_exclusive(self, name: str, payload: dict[str, Any]) -> None:
        """Create ``name`` once; raise FileExistsError if it already exists.

        Local paths and Volumes use the OS exclusive create (``open('x')``). For URLs
        fsspec has no portable O_EXCL, so the marker is checked and written to the
        remote store immediately, before the caller reads any sealed data.
        """
        body = json.dumps(payload, indent=2)
        if not self.remote:
            self.local_dir.mkdir(parents=True, exist_ok=True)
            with (self.local_dir / name).open("x", encoding="utf-8") as handle:
                handle.write(body)
            return
        target = join(self.location, name)
        fs, path = _fs_and_path(target)
        if fs.exists(path):
            raise FileExistsError(f"{target} already exists: the sealed test was opened before.")
        fs.makedirs(path.rsplit("/", 1)[0], exist_ok=True)
        with fs.open(path, "wb") as handle:
            handle.write(body.encode("utf-8"))
        self.local_dir.mkdir(parents=True, exist_ok=True)
        (self.local_dir / name).write_text(body, encoding="utf-8")

    def close(self) -> None:
        if self._staging is not None:
            self._staging.cleanup()
            self._staging = None

    def __enter__(self) -> "RunStore":
        self.pull()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if exc_type is None:
                self.push()
        finally:
            self.close()

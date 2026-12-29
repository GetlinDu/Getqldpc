"""Read and write paired experiment reports and their checksummed shot arrays."""

from __future__ import annotations

from hashlib import file_digest
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numba
import numpy as np
import scipy
import stim

from . import __version__
from .outputs import prepare_output

SCHEMA_VERSION = 1


def environment_versions() -> dict[str, str]:
    """Return package versions for a newly measured experiment."""
    return {
        "getqldpc": __version__, "python": platform.python_version(), "stim": stim.__version__,
        "numpy": np.__version__, "numba": numba.__version__, "scipy": scipy.__version__,
    }


def _check_schema(report: dict) -> None:
    # Reports published through v1.2 have no schema_version. Do not upgrade them on read.
    if not isinstance(report, dict):
        raise ValueError("Expected a JSON object in report.json")
    if "schema_version" in report:
        version = report["schema_version"]
        if type(version) is not int or version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported report schema_version {version!r}")


def _checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def save_report(output_dir: str | Path, report: dict, arrays: dict, *, overwrite: bool = False) -> None:
    """Save report.json and shots.npz, adding metadata to the caller's report.

    Both files are serialized before replacing either one. Study-specific fields
    and recorded version numbers are preserved.
    """
    _check_schema(report)
    directory = prepare_output(output_dir, ("report.json", "shots.npz"), overwrite=overwrite)
    if any(np.asarray(value).dtype.hasobject for value in arrays.values()):
        raise ValueError("Shot arrays must not require pickle")
    with TemporaryDirectory(dir=directory) as temp:
        archive = Path(temp) / "shots.npz"
        np.savez_compressed(archive, **arrays)
        metadata = {**environment_versions(), **report, "schema_version": SCHEMA_VERSION,
                    "shots_sha256": _checksum(archive)}
        path = Path(temp) / "report.json"
        path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        archive.replace(directory / archive.name)
        path.replace(directory / path.name)
    report.update(metadata)


def load_report(directory: str | Path) -> dict:
    """Read report.json, accepting legacy reports without a schema version."""
    report = json.loads((Path(directory) / "report.json").read_text(encoding="utf-8"))
    _check_schema(report)
    return report


def open_archive(directory: str | Path, report: dict) -> np.lib.npyio.NpzFile:
    """Verify the shot archive and return it for use in a with block."""
    _check_schema(report)
    archive = Path(directory) / "shots.npz"
    if _checksum(archive) != report.get("shots_sha256"):
        raise ValueError("Shot archive checksum does not match report.json")
    return np.load(archive, allow_pickle=False)

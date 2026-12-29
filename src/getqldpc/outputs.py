"""Shared rules for generated files and the immutable results shipped with a checkout."""

from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp


def is_published(path: str | Path) -> bool:
    """Recognize the results tree even from a wheel, a subdirectory or a symlink."""
    target = Path(path).resolve()
    for parent in (target, *target.parents):
        if parent.name.lower() == "results":
            root = parent.parent
            if (root / "src" / "getqldpc").is_dir() or (parent / "bb_36_projective_si1000.json").is_file():
                return True
    return False


def prepare_output(
    directory: str | Path | None, filenames: Iterable[str], *, overwrite: bool = False,
) -> Path:
    """Check all destinations before work starts. Never clear a reused directory."""
    root = Path("runs" if directory is None else directory)
    if is_published(root):
        raise ValueError(f"Published results are read-only: {root}. Choose a directory under runs/.")
    for name in filenames:
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError(f"Expected a filename, got {name!r}")
        if directory is None:
            continue
        target = root / name
        if target.is_symlink() or (target.exists() and (not target.is_file() or target.stat().st_nlink > 1)):
            raise ValueError(f"Refusing to replace a link or non-regular file: {target}")
        if target.exists() and not overwrite:
            raise ValueError(f"{target} already exists. Choose a new directory or use --overwrite.")
    root.mkdir(parents=True, exist_ok=True)
    if directory is None:
        prefix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")
        return Path(mkdtemp(prefix=prefix, dir=root))
    return root

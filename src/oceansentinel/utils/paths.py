"""Project-root discovery and path resolution.

No module in the project should hardcode an absolute path. Everything is resolved against
the project root, which is found (in order) from ``$OCEANSENTINEL_ROOT`` or by walking up
from a starting directory until a ``pyproject.toml`` declaring ``oceansentinel`` is found.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT_ENV_VAR = "OCEANSENTINEL_ROOT"
_MARKER = "pyproject.toml"


class ProjectRootNotFoundError(RuntimeError):
    """Raised when the OceanSentinel project root cannot be located."""


def _is_project_root(path: Path) -> bool:
    marker = path / _MARKER
    if not marker.is_file():
        return False
    try:
        return 'name = "oceansentinel"' in marker.read_text(encoding="utf-8")
    except OSError:
        return False


def find_project_root(start: Path | None = None) -> Path:
    """Return the project root directory.

    Args:
        start: Directory to start searching upward from. Defaults to this file's location.

    Raises:
        ProjectRootNotFoundError: If no root is found and the env var is unset or invalid.
    """
    env = os.environ.get(ROOT_ENV_VAR)
    if env:
        root = Path(env).expanduser().resolve()
        if not root.is_dir():
            raise ProjectRootNotFoundError(f"${ROOT_ENV_VAR}={env!r} is not a directory")
        return root

    current = (start or Path(__file__)).resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if _is_project_root(candidate):
            return candidate
    raise ProjectRootNotFoundError(
        f"Could not find OceanSentinel project root above {current}. "
        f"Set ${ROOT_ENV_VAR} to the project directory."
    )


def resolve_path(path: str | os.PathLike[str], root: Path) -> Path:
    """Resolve ``path`` against ``root`` unless it is already absolute."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else (root / p).resolve()


def ensure_dir(path: Path) -> Path:
    """Create ``path`` (and parents) if missing and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path

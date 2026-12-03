"""Project storage monitoring and budget enforcement.

Sizes are computed from actual on-disk file sizes (``os.stat().st_size``) with symlinks
skipped, so linked external datasets are never double counted. Paths listed in more than one
category are counted once (first category wins) so the total is never inflated.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from oceansentinel.utils.config import Config
from oceansentinel.utils.logging import get_logger
from oceansentinel.utils.paths import resolve_path

log = get_logger(__name__)
GB = 1024**3


class StorageBudgetError(RuntimeError):
    """Raised when a write would exceed the project storage limit or the disk-free floor."""


def dir_size_bytes(path: Path) -> tuple[int, int]:
    """Return ``(total_bytes, file_count)`` under ``path``; 0 if missing. Symlinks are skipped."""
    if not path.exists():
        return 0, 0
    if path.is_file():
        return path.stat().st_size, 1
    total, count = 0, 0
    stack = [path]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                            count += 1
                    except OSError as exc:  # file vanished or permission denied
                        log.warning("Skipping unreadable entry", extra={"path": entry.path, "error": str(exc)})
        except OSError as exc:
            log.warning("Skipping unreadable directory", extra={"path": str(current), "error": str(exc)})
    return total, count


def _size_excluding(root: Path, excluded: set[Path]) -> int:
    """Bytes under ``root`` excluding the subtrees in ``excluded`` (no double walking)."""
    if root in excluded or not root.is_dir():
        return 0
    total = 0
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    try:
                        if entry.is_symlink():
                            continue
                        p = Path(entry.path)
                        if entry.is_dir(follow_symlinks=False):
                            if p.resolve() not in excluded:
                                stack.append(p)
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


@dataclass
class CategoryUsage:
    name: str
    bytes: int
    files: int
    paths: list[str]
    counted_in_budget: bool

    @property
    def gb(self) -> float:
        return self.bytes / GB


@dataclass
class StorageReport:
    categories: list[CategoryUsage]
    budget_bytes: int
    target_bytes: int
    other_bytes: int
    disk_free_bytes: int
    disk_total_bytes: int
    warn_fraction: float
    notes: list[str] = field(default_factory=list)

    @property
    def budgeted_bytes(self) -> int:
        return sum(c.bytes for c in self.categories if c.counted_in_budget) + self.other_bytes

    @property
    def total_bytes(self) -> int:
        return sum(c.bytes for c in self.categories) + self.other_bytes

    @property
    def remaining_bytes(self) -> int:
        return self.budget_bytes - self.budgeted_bytes

    @property
    def status(self) -> str:
        used = self.budgeted_bytes
        if used > self.budget_bytes:
            return "OVER_LIMIT"
        if used > self.target_bytes:
            return "OVER_TARGET"
        if used > self.warn_fraction * self.budget_bytes:
            return "WARNING"
        return "OK"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.update(
            budgeted_bytes=self.budgeted_bytes,
            total_bytes=self.total_bytes,
            remaining_bytes=self.remaining_bytes,
            status=self.status,
        )
        return d

    def format_table(self) -> str:
        """Readable report covering every category, totals and remaining budget."""
        lines = [f"{'Category':<14}{'Size':>12}{'Files':>9}  In budget", "-" * 46]
        for c in self.categories:
            lines.append(f"{c.name:<14}{_fmt(c.bytes):>12}{c.files:>9}  {'yes' if c.counted_in_budget else 'no'}")
        lines.append(f"{'other':<14}{_fmt(self.other_bytes):>12}{'':>9}  yes")
        lines.append("-" * 46)
        lines.append(f"{'Project total':<14}{_fmt(self.total_bytes):>12}")
        lines.append(f"{'Budgeted':<14}{_fmt(self.budgeted_bytes):>12}  (target {_fmt(self.target_bytes)}, "
                     f"limit {_fmt(self.budget_bytes)})")
        lines.append(f"{'Remaining':<14}{_fmt(self.remaining_bytes):>12}  status: {self.status}")
        lines.append(f"{'Disk free':<14}{_fmt(self.disk_free_bytes):>12}  of {_fmt(self.disk_total_bytes)}")
        lines.extend(f"note: {n}" for n in self.notes)
        return "\n".join(lines)


def _fmt(n: int) -> str:
    sign = "-" if n < 0 else ""
    n = abs(n)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{sign}{n:.0f} {unit}" if unit == "B" else f"{sign}{n:.2f} {unit}"
        n /= 1024
    return f"{sign}{n:.2f} GB"


class StorageMonitor:
    """Measures project storage by category and enforces the configured budget."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        st = cfg.get("storage")
        self.root = cfg.root
        self.limit_bytes = int(float(st["limit_gb"]) * GB)
        self.target_bytes = int(float(st["target_gb"]) * GB)
        self.warn_fraction = float(st["warn_fraction"])
        self.min_free_bytes = int(float(st["min_free_disk_gb"]) * GB)
        self.count_envs = bool(st.get("count_environments", False))
        paths = cfg.get("paths")
        self.categories: dict[str, list[Path]] = {
            name: [resolve_path(paths.get(e, e), self.root) for e in entries]
            for name, entries in st["categories"].items()
        }

    def _counted(self, category: str) -> bool:
        return self.count_envs or category != "environments"

    def report(self) -> StorageReport:
        seen: list[Path] = []
        usages: list[CategoryUsage] = []
        notes: list[str] = []
        for name, paths in self.categories.items():
            total, files, listed = 0, 0, []
            for p in paths:
                # Skip a path already counted, or nested inside one already counted.
                if any(p == s or s in p.parents for s in seen):
                    notes.append(f"{p.relative_to(self.root) if p.is_relative_to(self.root) else p} "
                                 f"already counted; skipped in '{name}'")
                    continue
                b, n = dir_size_bytes(p)
                total, files = total + b, files + n
                listed.append(str(p))
                seen.append(p)
            usages.append(CategoryUsage(name, total, files, listed, self._counted(name)))

        # Everything else under the project root (source, docs, configs, stray files), measured
        # by walking the root while pruning the already-categorised directories.
        other = _size_excluding(self.root, {p for p in seen if p == self.root or self.root in p.parents})

        du = shutil.disk_usage(self.root)
        rep = StorageReport(usages, self.limit_bytes, self.target_bytes, other, du.free, du.total,
                            self.warn_fraction, notes)
        if rep.status != "OK":
            log.warning("Storage status %s", rep.status, extra={"budgeted_bytes": rep.budgeted_bytes})
        return rep

    def check_can_write(self, n_bytes: int) -> None:
        """Raise :class:`StorageBudgetError` if writing ``n_bytes`` would break a constraint."""
        if n_bytes < 0:
            raise ValueError("n_bytes must be non-negative")
        rep = self.report()
        if rep.budgeted_bytes + n_bytes > self.limit_bytes:
            raise StorageBudgetError(
                f"Writing {_fmt(n_bytes)} would raise project usage to "
                f"{_fmt(rep.budgeted_bytes + n_bytes)}, above the {_fmt(self.limit_bytes)} limit."
            )
        if rep.disk_free_bytes - n_bytes < self.min_free_bytes:
            raise StorageBudgetError(
                f"Writing {_fmt(n_bytes)} would leave {_fmt(rep.disk_free_bytes - n_bytes)} free on disk, "
                f"below the {_fmt(self.min_free_bytes)} floor."
            )

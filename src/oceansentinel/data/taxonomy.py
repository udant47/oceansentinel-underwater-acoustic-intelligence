"""Original-label -> project-taxonomy mapping, driven by ``configs/datasets.yaml``.

Original labels are never modified; mapping only fills ``Annotation.mapped_label``. A label that
has no mapping, or is listed as uncertain, maps to ``None`` with an explicit exclusion reason.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


class TaxonomyError(ValueError):
    """Raised for an inconsistent taxonomy configuration."""


@dataclass(frozen=True)
class Taxonomy:
    supervised: tuple[str, ...]
    unknown_holdout: tuple[str, ...]
    unlabeled: tuple[str, ...]
    mapping: Mapping[str, Mapping[str, str | None]]

    @classmethod
    def from_config(cls, tax: Mapping[str, Any]) -> "Taxonomy":
        t = cls(tuple(tax["supervised_classes"]), tuple(tax.get("unknown_holdout_classes", ())),
                tuple(tax.get("unlabeled_classes", ())), tax["mapping"])
        t.validate()
        return t

    @property
    def all_targets(self) -> set[str]:
        return set(self.supervised) | set(self.unknown_holdout) | set(self.unlabeled)

    def validate(self) -> None:
        groups = [set(self.supervised), set(self.unknown_holdout), set(self.unlabeled)]
        if any(a & b for i, a in enumerate(groups) for b in groups[i + 1:]):
            raise TaxonomyError("A class cannot be both supervised, unknown-holdout and/or unlabeled")
        for src, m in self.mapping.items():
            for orig, target in m.items():
                if target is not None and target not in self.all_targets:
                    raise TaxonomyError(f"{src}:{orig} maps to undefined class {target!r}")

    def map(self, source: str, original_label: str, uncertain: frozenset[str] = frozenset()) -> tuple[str | None, str]:
        """Return ``(mapped_label, exclusion_reason)``."""
        if not original_label:
            return None, "missing original label"
        if original_label in uncertain:
            return None, f"uncertain original label {original_label!r}"
        m = self.mapping.get(source)
        if m is None:
            return None, f"no mapping for source {source!r}"
        if original_label in m:
            target = m[original_label]
        elif "*" in m:
            target = m["*"]
        else:
            return None, f"unmapped original label {original_label!r}"
        return (target, "") if target else (None, f"label {original_label!r} excluded by taxonomy")

    def role(self, mapped: str | None) -> str:
        if mapped in self.supervised:
            return "supervised"
        if mapped in self.unknown_holdout:
            return "unknown_holdout"
        if mapped in self.unlabeled:
            return "unlabeled"
        return "excluded"

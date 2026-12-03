"""Chunked, compressed HDF5 storage for window-level embeddings.

Layout (one file per backbone x dataset)::

    /embeddings   (N, D)  float16|float32, gzip, chunked by rows, resizable
    /recording_id (N,)    variable-length UTF-8
    /start_s      (N,)    float32
    /end_s        (N,)    float32
    attrs: backbone, embedding_dim, sample_rate, window_seconds, hop_seconds, dtype, schema_version

Schema 2 adds optional per-row metadata columns under ``/meta/<name>`` (string, float32 or bool) and
optional extra embedding layers under ``/layers/<name>`` (N, D_layer). If a ``window_id`` column exists,
appends refuse duplicate window ids (resume-safe, no duplicate embeddings).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import h5py
import numpy as np

SCHEMA_VERSION = 2
_STR = h5py.string_dtype(encoding="utf-8")


@dataclass
class EmbeddingBatch:
    embeddings: np.ndarray
    recording_id: np.ndarray
    start_s: np.ndarray
    end_s: np.ndarray
    attrs: dict[str, Any]
    meta: dict[str, np.ndarray] | None = None
    layers: dict[str, np.ndarray] | None = None


def _dec(values: np.ndarray) -> np.ndarray:
    return np.array([v.decode() if isinstance(v, bytes) else v for v in values], dtype=object)


class EmbeddingStore:
    """Append-only writer / reader. Open with ``mode="w"`` to create, ``"a"`` to append, ``"r"`` to read."""

    def __init__(self, path: str | Path, mode: str = "r", *, attrs: Mapping[str, Any] | None = None,
                 dtype: str = "float16", compression: str | None = "gzip", compression_level: int = 4,
                 chunk_rows: int = 1024, meta_columns: Mapping[str, str] | None = None,
                 extra_layers: Mapping[str, int] | None = None) -> None:
        self.path = Path(path)
        if mode not in {"r", "w", "a"}:
            raise ValueError("mode must be r, w or a")
        if mode == "r" and not self.path.exists():
            raise FileNotFoundError(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = h5py.File(self.path, mode)
        if mode == "w" or "embeddings" not in self._f:
            if attrs is None or "embedding_dim" not in attrs or "backbone" not in attrs:
                raise ValueError("Creating a store requires attrs with at least 'backbone' and 'embedding_dim'")
            dim = int(attrs["embedding_dim"])
            kw = dict(compression=compression, compression_opts=compression_level) if compression == "gzip" else {}
            self._f.create_dataset("embeddings", shape=(0, dim), maxshape=(None, dim), dtype=dtype,
                                   chunks=(chunk_rows, dim), **kw)
            self._f.create_dataset("recording_id", shape=(0,), maxshape=(None,), dtype=_STR, chunks=(chunk_rows,))
            for name in ("start_s", "end_s"):
                self._f.create_dataset(name, shape=(0,), maxshape=(None,), dtype="float32", chunks=(chunk_rows,))
            kinds = {"str": _STR, "f4": "float32", "bool": "bool", "i4": "int32"}
            for name, kind in (meta_columns or {}).items():
                self._f.create_dataset(f"meta/{name}", shape=(0,), maxshape=(None,), dtype=kinds[kind],
                                       chunks=(chunk_rows,), **kw)
            for name, ldim in (extra_layers or {}).items():
                self._f.create_dataset(f"layers/{name}", shape=(0, int(ldim)), maxshape=(None, int(ldim)),
                                       dtype=dtype, chunks=(chunk_rows, int(ldim)), **kw)
            for k, v in {**attrs, "dtype": dtype, "schema_version": SCHEMA_VERSION}.items():
                self._f.attrs[k] = v
        self._ids: set[str] | None = None

    def __len__(self) -> int:
        return int(self._f["embeddings"].shape[0])

    @property
    def attrs(self) -> dict[str, Any]:
        return {k: (v.item() if hasattr(v, "item") else v) for k, v in self._f.attrs.items()}

    @property
    def meta_columns(self) -> list[str]:
        return sorted(self._f["meta"].keys()) if "meta" in self._f else []

    @property
    def layer_names(self) -> list[str]:
        return sorted(self._f["layers"].keys()) if "layers" in self._f else []

    def existing_window_ids(self) -> set[str]:
        if self._ids is None:
            self._ids = set(_dec(self._f["meta/window_id"][:])) if "meta/window_id" in self._f else set()
        return self._ids

    def append(self, embeddings: np.ndarray, recording_id: str | list[str], start_s: np.ndarray,
               end_s: np.ndarray, meta: Mapping[str, Any] | None = None,
               layers: Mapping[str, np.ndarray] | None = None) -> None:
        emb = np.asarray(embeddings)
        if emb.ndim != 2 or emb.shape[1] != self._f["embeddings"].shape[1]:
            raise ValueError(f"Expected (n, {self._f['embeddings'].shape[1]}) embeddings, got {emb.shape}")
        if not np.all(np.isfinite(emb)):
            raise ValueError("Embeddings contain NaN or Inf")
        n = emb.shape[0]
        ids = [recording_id] * n if isinstance(recording_id, str) else list(recording_id)
        if not (len(ids) == len(start_s) == len(end_s) == n):
            raise ValueError("recording_id, start_s and end_s must have one entry per embedding row")
        meta = dict(meta or {})
        layers = dict(layers or {})
        if set(meta) != set(self.meta_columns):
            raise ValueError(f"meta columns {sorted(meta)} != store columns {self.meta_columns}")
        if set(layers) != set(self.layer_names):
            raise ValueError(f"layers {sorted(layers)} != store layers {self.layer_names}")
        for k, v in meta.items():
            if len(v) != n:
                raise ValueError(f"meta column {k!r} has {len(v)} rows, expected {n}")
        for k, v in layers.items():
            v = np.asarray(v)
            if v.shape != (n, self._f[f"layers/{k}"].shape[1]) or not np.all(np.isfinite(v)):
                raise ValueError(f"layer {k!r} has bad shape {v.shape} or non-finite values")
        if "window_id" in meta:
            new_ids = [str(x) for x in meta["window_id"]]
            if len(set(new_ids)) != n or self.existing_window_ids() & set(new_ids):
                raise ValueError("duplicate window_id: these windows are already stored")
        old = len(self)
        extra = [(f"meta/{k}", np.asarray(v, dtype=object) if self._f[f"meta/{k}"].dtype.kind == "O"
                  else np.asarray(v, dtype=self._f[f"meta/{k}"].dtype)) for k, v in meta.items()]
        extra += [(f"layers/{k}", np.asarray(v)) for k, v in layers.items()]
        for name, values in (("embeddings", emb), ("recording_id", np.asarray(ids, dtype=object)),
                             ("start_s", np.asarray(start_s, dtype=np.float32)),
                             ("end_s", np.asarray(end_s, dtype=np.float32)), *extra):
            ds = self._f[name]
            ds.resize(old + n, axis=0)
            ds[old:old + n] = values
        if "window_id" in meta and self._ids is not None:
            self._ids.update(str(x) for x in meta["window_id"])

    def flush(self) -> None:
        self._f.flush()

    def read(self, rows: slice | None = None) -> EmbeddingBatch:
        sl = rows or slice(None)
        return EmbeddingBatch(
            embeddings=self._f["embeddings"][sl],
            recording_id=np.array([s.decode() if isinstance(s, bytes) else s for s in self._f["recording_id"][sl]]),
            start_s=self._f["start_s"][sl],
            end_s=self._f["end_s"][sl],
            attrs=self.attrs,
            meta={k: (_dec(self._f[f"meta/{k}"][sl]) if self._f[f"meta/{k}"].dtype.kind == "O"
                      else self._f[f"meta/{k}"][sl]) for k in self.meta_columns},
            layers={k: self._f[f"layers/{k}"][sl] for k in self.layer_names},
        )

    def close(self) -> None:
        if self._f.id.valid:
            self._f.close()

    def __enter__(self) -> "EmbeddingStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

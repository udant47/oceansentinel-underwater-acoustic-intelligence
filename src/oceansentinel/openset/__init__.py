"""Confidence estimation and unknown (open-set) scoring on frozen embeddings (Phase 5).

Open-set scores here measure distance from the *training distribution of the SRKW detector*; they are not an
anomaly detector and do not recognise new species. See docs/openset/PROTOCOL.md.
"""

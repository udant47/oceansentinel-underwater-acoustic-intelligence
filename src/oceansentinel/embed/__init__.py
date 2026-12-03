"""Embedding extraction (later phases) and the framework-neutral HDF5 embedding store.

The store is the contract between the TensorFlow (Perch) and PyTorch (PANNs, AST)
environments: each writes the same HDF5 layout, and all downstream code reads only that.
"""

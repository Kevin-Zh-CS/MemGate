"""Backward-compatible import shim for benchmark scripts."""

from memgate.big_module import BIGDefender, EmbeddingEncoder, MemGateMemoryGateNetwork, compute_cosine_similarity

__all__ = [
    "BIGDefender",
    "EmbeddingEncoder",
    "MemGateMemoryGateNetwork",
    "compute_cosine_similarity",
]

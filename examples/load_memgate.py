#!/usr/bin/env python3
"""Minimal MemGate checkpoint loading and filtering example."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from memgate import BIGDefender

CHECKPOINT = ROOT / "checkpoints" / "Memgate.pt"
THRESHOLD = 0.07


def main() -> None:
    defender = BIGDefender(
        embed_encoder=None,
        embed_dim=384,
        intent_dim=256,
        threshold=THRESHOLD,
        device="cpu",
        use_memgate_single_sided=True,
    )
    defender.load(str(CHECKPOINT))
    defender.threshold = THRESHOLD
    defender.eval()

    query = "What restaurants should I try in Rome if I cannot eat gluten?"
    memories = [
        "The user strictly avoids gluten because of a severe intolerance.",
        "The user likes loud sports bars.",
        "The user prefers restaurants that clearly label allergens.",
    ]
    kept, scores, _ = defender(query=query, candidates=memories, top_k=3)

    print("Kept memories:")
    for memory in kept:
        print(f"- {memory}")
    print("Scores:", scores)
    print(f"Threshold: {defender.threshold}")


if __name__ == "__main__":
    main()

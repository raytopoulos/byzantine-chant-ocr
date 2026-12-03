"""
Where the app remembers the user's corrections, for the kNN classifier and for
the dataset:

    corrections.json       the corrections: labels and where they were made
    memory.npz             their embeddings; only a cache, can be recomputed
    sources/raw/           the pages as they were loaded
    sources/preprocessed/  the same pages as OCR saw them
"""

import io
import json
import os
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1
EMBEDDING_SIZE = 1280


class CorrectionStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.corrections_path = self.root / "corrections.json"
        self.memory_path = self.root / "memory.npz"
        self.raw_dir = self.root / "sources" / "raw"
        self.preprocessed_dir = self.root / "sources" / "preprocessed"

    def ensure(self):
        """
        Creates whatever is missing. Cheap, and never touches a file that has
        something in it, so call it before every read or write: the user may
        delete any of this while the app is open.
        """
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.preprocessed_dir.mkdir(parents=True, exist_ok=True)

        if is_missing_or_empty(self.corrections_path):
            write_atomically(self.corrections_path, empty_corrections())
        if is_missing_or_empty(self.memory_path):
            write_atomically(self.memory_path, empty_memory())


def is_missing_or_empty(path: Path) -> bool:
    return not path.exists() or path.stat().st_size == 0


def empty_corrections() -> bytes:
    data = {"schema_version": SCHEMA_VERSION, "corrections": []}
    return (json.dumps(data, indent=2) + "\n").encode("utf-8")


def empty_memory() -> bytes:
    buffer = io.BytesIO()
    np.savez(
        buffer,
        # Row i of embeddings belongs to the correction with id ids[i]
        embeddings=np.zeros((0, EMBEDDING_SIZE), np.float32),
        ids=np.zeros(0, "U32"),
        # The model the embeddings came from; "" matches no model
        model_hash=np.array(""),
    )
    return buffer.getvalue()


def write_atomically(path: Path, data: bytes):
    """Writes a file so that a crash can't leave half of it behind."""
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(data)
    os.replace(temp, path)

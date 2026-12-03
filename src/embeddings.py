"""
Labelled embeddings to compare a sign with: the known ones of the model's
dataset, and the ones from the user's corrections.

    known = Embeddings.load(model_dir / "reference.npz")
    memory = Embeddings.load(datadir / "memory.npz")
    combined = known + memory
    combined.rank(vector)

Only `memory` changes. After an add or remove, join the two again.
"""

import io
import os
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from model import transform

EMBEDDING_SIZE = 1280


class RankedLabel(NamedTuple):
    label: str
    # Cosine similarity of the label's closest example: 1 is identical
    similarity: float
    # The id of that example, or "" if it is a known one
    id: str


class Embeddings:
    """
    Row i of `vectors` is an example of labels[i], so labels repeat. ids[i] is
    the id of the correction it came from, or "" for a known example.
    """

    def __init__(self, model_version, labels=(), vectors=None, ids=None):
        if vectors is None:
            vectors = np.zeros((0, EMBEDDING_SIZE))

        self.model_version = str(model_version)
        self.labels = [str(x) for x in labels]
        self.vectors = np.array(vectors, np.float32)
        self.ids = [""] * len(self.labels) if ids is None else [str(x) for x in ids]
        self._directions = None

        if self.vectors.shape != (len(self.labels), EMBEDDING_SIZE):
            raise ValueError(
                f"Expected {len(self.labels)} vectors of {EMBEDDING_SIZE} numbers, "
                f"got an array of shape {self.vectors.shape}"
            )
        if len(self.ids) != len(self.labels):
            raise ValueError(f"{len(self.labels)} labels but {len(self.ids)} ids")

        used = [x for x in self.ids if x]
        if len(used) != len(set(used)):
            raise ValueError("Two embeddings have the same id")

    @classmethod
    def load(cls, path):
        with np.load(path) as data:
            return cls(
                data["model_version"].item(),
                data["labels"],
                data["vectors"],
                data["ids"],
            )

    def save(self, path):
        buffer = io.BytesIO()
        np.savez(
            buffer,
            model_version=np.array(self.model_version),
            labels=np.array(self.labels, dtype=str),
            vectors=self.vectors,
            ids=np.array(self.ids, dtype=str),
        )
        write_atomically(Path(path), buffer.getvalue())

    @property
    def directions(self):
        """The vectors scaled to length 1."""
        if self._directions is None:
            self._directions = normalize(self.vectors)
        return self._directions

    def __len__(self):
        return len(self.labels)

    def __add__(self, other):
        """A new object with the rows of both. Neither of the two changes."""
        if not isinstance(other, Embeddings):
            return NotImplemented
        if self.model_version != other.model_version:
            raise ValueError(
                "Can't compare embeddings from different models: "
                f"{self.model_version} and {other.model_version}"
            )
        return Embeddings(
            self.model_version,
            self.labels + other.labels,
            np.concatenate([self.vectors, other.vectors]),
            self.ids + other.ids,
        )

    def add(self, id, label, vector):
        """Adds a correction. One with the same id is replaced."""
        if not id:
            raise ValueError("A correction needs an id")

        vector = check_vector(vector)
        if id in self.ids:
            self.remove(id)

        self.ids.append(str(id))
        self.labels.append(str(label))
        self.vectors = np.concatenate([self.vectors, vector[None]])
        self._directions = None

    def remove(self, id):
        """Removes a correction. Raises KeyError if there is none with the id."""
        if not id or id not in self.ids:
            raise KeyError(id)

        i = self.ids.index(id)
        del self.ids[i]
        del self.labels[i]
        self.vectors = np.delete(self.vectors, i, axis=0)
        self._directions = None

    def rank(self, vector, k=5) -> list[RankedLabel]:
        """
        The k labels that look most like `vector`, best first. Each label is
        judged by its closest example only: the known labels have from 1 to
        hundreds of examples, so in a vote the big ones would win too often.
        """
        similarities = self.directions @ normalize(check_vector(vector))

        ranking = {}
        for i in np.argsort(-similarities, kind="stable"):
            if len(ranking) >= k:
                break
            label = self.labels[i]
            if label not in ranking:
                ranking[label] = RankedLabel(label, similarities[i].item(), self.ids[i])
        return list(ranking.values())


def has_embedding(model) -> bool:
    """Models exported before the embedding was added only classify."""
    return any(output.name == "embedding" for output in model.get_outputs())


def embed(test_image, model):
    """The embedding of one model input from ocr.make_test_image."""
    image = transform(cv2.cvtColor(test_image, cv2.COLOR_GRAY2RGB))
    return model.run(["embedding"], {"input": image.astype(np.float32)})[0][0]


def check_vector(vector):
    """The model returns a batch of one; accept that as well as a flat vector."""
    vector = np.asarray(vector, np.float32)
    if vector.shape == (1, EMBEDDING_SIZE):
        vector = vector[0]
    if vector.shape != (EMBEDDING_SIZE,):
        raise ValueError(
            f"Expected {EMBEDDING_SIZE} numbers, got an array of shape {vector.shape}"
        )
    return vector


def normalize(vectors):
    """Scales vectors to length 1, so that their dot product is the cosine."""
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(lengths, 1e-12)


def write_atomically(path: Path, data: bytes):
    """Writes a file so that a crash can't leave half of it behind."""
    temp = path.with_name(path.name + ".tmp")
    temp.write_bytes(data)
    os.replace(temp, path)

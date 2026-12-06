"""
Remembers the user's corrections, for kNN suggestions and for the dataset.
Everything is kept in the app's data folder:

    corrections.json  the corrections: labels, and where each crop is
    memory.npz        their embeddings; only a cache, made from the crops

A crop is a box on a preprocessed page; it has no file of its own. The pages are
kept by image_store. They can be preprocessed again, which moves the boxes on
them, but the boxes on the raw pages always stay right.
"""

import json
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from embeddings import Embeddings, RankedLabel, embed, has_embedding
from image_store import encode_json, is_missing_or_empty
from ocr import make_test_image
from util import write_atomically

SCHEMA_VERSION = 1

# The label of text that was mistaken for a neume
LYRIC = "lyric"

# How a correction came about
KIND_RELABEL = "relabel"  # the model was wrong
KIND_CONFIRM = "confirm"  # the model was right
KIND_LYRIC = "lyric"  # the model took text for a neume
KIND_RESTORE = "restore"  # text removal dropped a neume

# Boxes on the same raw page that overlap this much are the same sign. The box
# moves a little when the page is preprocessed with other settings.
SAME_SIGN_OVERLAP = 0.5

# Without the known embeddings a sign has nothing but the corrections to be
# compared with, so only suggest one that looks this much like it. Different
# signs on a page are rarely more similar than this.
MIN_SIMILARITY_WITHOUT_KNOWN = 0.7


class CorrectionsMemory:
    """
    Corrections count for `combined` as soon as they are added, but reach the
    disk only with save(). load() goes back to what is on the disk.
    """

    def __init__(self, images, model, model_version, reference_path=None):
        """
        `images` is the ImageStore with the pages. `reference_path` is the file with the
        known embeddings (see scripts/create_reference.py). Without one, or if
        it was made for another model, only the corrections are known.
        """
        self.images = images
        self.root = images.root
        self._use_model(model, model_version, reference_path)
        self.load()

    def set_model(self, model, model_version, reference_path=None):
        """Changes to another model, keeping corrections that aren't saved."""
        old_version = self.model_version
        self._use_model(model, model_version, reference_path)
        if self.model_version != old_version:
            self.rebuild_memory()
        self._combined = None

    def _use_model(self, model, model_version, reference_path):
        if not has_embedding(model):
            raise ValueError("This model has no embedding output")

        self.model = model
        self.model_version = str(model_version)

        self.known = Embeddings(self.model_version)
        if reference_path is not None:
            reference = read_embeddings(reference_path)
            if reference is not None and reference.model_version == self.model_version:
                self.known = reference

    @property
    def combined(self) -> Embeddings:
        """The known embeddings and the corrections. Never saved."""
        if self._combined is None:
            self._combined = self.known + self.memory
        return self._combined

    def load(self):
        """Reads the corrections, dropping any that were not saved."""
        create_missing_files(self.root)

        self.entries = read_corrections(self.root)  # id -> entry
        self.unsaved = False

        cached = read_embeddings(self.root / "memory.npz")
        if cached is None or cached.model_version != self.model_version:
            cached = Embeddings(self.model_version)
        self._build_memory(cached)

    def rebuild_memory(self):
        """Computes every embedding again from the saved pages."""
        self._build_memory(Embeddings(self.model_version))

    def _build_memory(self, cached):
        """
        Makes `memory` match `entries`, computing the embeddings that `cached`
        lacks. Entries whose page is gone stay in `entries`, but can't be used;
        their ids are in `self.without_image`.
        """
        rows = {id: i for i, id in enumerate(cached.ids)}
        ids, labels, vectors = [], [], []
        self.without_image = []

        places = {
            id: self.images.locate(entry["raw"], entry["preprocessed"])
            for id, entry in self.entries.items()
        }
        # By page, to read each page only once
        image_path, image = None, None
        for id, entry in sorted(
            self.entries.items(), key=lambda item: places[item[0]]["image"]
        ):
            if id in rows:
                vector = cached.vectors[rows[id]]
            else:
                if places[id]["image"] != image_path:
                    image_path = places[id]["image"]
                    image = self.images.read(image_path)
                crop = None
                # The sign may be missing from the page now, because of a mask
                if has_ink(image, box_rect(places[id])):
                    crop = make_test_image(image, box_rect(places[id]))
                if crop is None:
                    self.without_image.append(id)
                    continue
                vector = embed(crop, self.model)

            ids.append(id)
            labels.append(entry["label"])
            vectors.append(vector)

        self.memory = Embeddings(
            self.model_version, labels, np.stack(vectors) if vectors else None, ids
        )
        self._combined = None

    def suggest(self, page, rect, current, limit=3) -> list[RankedLabel]:
        """
        Labels that look more like the sign in `rect` than its `current` label
        does, best first. Empty if the current label is the best match.
        """
        crop = make_test_image(page.preprocessed_image, tuple(rect))
        if crop is None:
            return []

        suggestions = []
        for ranked in self.combined.rank(embed(crop, self.model), limit):
            if ranked.label == current:
                break
            if not len(self.known) and ranked.similarity < MIN_SIMILARITY_WITHOUT_KNOWN:
                break
            suggestions.append(ranked)
        return suggestions

    def add_correction(self, page, match, label, restored=False) -> str:
        """
        Remembers that `match` on `page` (a PageAnalysis) is a `label`, and
        returns the correction's id. Correcting the same sign again replaces
        the earlier correction, possibly under a new id.

        The page must be in the image store. `restored` tells that text removal had dropped the sign.
        """
        r = match.bounding_rect
        rect = tuple(int(v) for v in (r.x, r.y, r.w, r.h))
        crop = make_test_image(page.preprocessed_image, rect)
        if crop is None:
            raise ValueError(f"There is nothing to remember in the box {rect}")
        vector = embed(crop, self.model)

        raw_rect = rect_on_raw_page(page, rect)
        raw_path, preprocessed_path = page_images(self.images, page)
        raw = {"image": raw_path, "box": box_dict(raw_rect)}
        preprocessed = {"image": preprocessed_path, "box": box_dict(rect)}

        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        # The same sign gets a new id if its box changed
        id, created = uuid.uuid4().hex, now
        old_id = self._find(raw_path, raw_rect)
        if old_id is not None:
            old = self.entries[old_id]
            created = old["created"]
            restored = restored or old["kind"] == KIND_RESTORE
            if old["preprocessed"] == preprocessed:
                id = old_id
            self.remove_correction(old_id)

        predicted = None
        if match.predicted_label is not None:
            predicted = {
                "label": match.predicted_label,
                "confidence": round(float(match.predicted_confidence), 4),
                "model_version": self.model_version,
            }

        if label == LYRIC:
            kind = KIND_LYRIC
        elif restored:
            kind = KIND_RESTORE
        elif label == match.predicted_label:
            kind = KIND_CONFIRM
        else:
            kind = KIND_RELABEL

        self.entries[id] = {
            "id": id,
            "label": label,
            "kind": kind,
            "predicted": predicted,
            "raw": raw,
            "preprocessed": preprocessed,
            "created": created,
            "updated": now,
        }
        self.memory.add(id, label, vector)
        self._combined = None
        self.unsaved = True
        return id

    def find_correction(self, page, match) -> str | None:
        """The id of the correction made to this sign, if there is one."""
        r = match.bounding_rect
        raw_rect = rect_on_raw_page(page, (r.x, r.y, r.w, r.h))
        return self._find(page_images(self.images, page)[0], raw_rect)

    def remove_correction(self, id):
        """Forgets a correction. The images of its page are left on the disk."""
        del self.entries[id]
        if id in self.memory.ids:
            self.memory.remove(id)
        self._combined = None
        self.unsaved = True

    def save(self):
        """
        Writes the embeddings last. If it is interrupted, they are completed by
        the next load().
        """
        create_missing_files(self.root)
        self.images.refresh()
        for entry in self.entries.values():
            entry["preprocessed"] = self.images.locate(
                entry["raw"], entry["preprocessed"]
            )

        write_atomically(
            self.root / "corrections.json", encode_corrections(self.entries.values())
        )
        self.memory.save(self.root / "memory.npz")
        self.unsaved = False

    def crop(self, id):
        """The correction's crop at its original size, or None."""
        entry = self.entries[id]
        place = self.images.locate(entry["raw"], entry["preprocessed"])
        image = self.images.read(place["image"])
        if image is None:
            return None
        x, y, w, h = box_rect(place)
        return image[y : y + h, x : x + w]

    def _find(self, raw_path, raw_rect):
        best_id, best = None, SAME_SIGN_OVERLAP
        for id, entry in self.entries.items():
            if entry["raw"]["image"] == raw_path:
                shared = overlap(box_rect(entry["raw"]), raw_rect)
                if shared >= best:
                    best_id, best = id, shared
        return best_id


def create_missing_files(root):
    """
    Creates the files that are missing. Never touches a file that
    has something in it. The user may delete any of them at any time, so this
    runs when the app starts and again before every load and save.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    if is_missing_or_empty(root / "corrections.json"):
        write_atomically(root / "corrections.json", encode_corrections([]))
    if is_missing_or_empty(root / "memory.npz"):
        # No model has this version, so the first load() fills it in
        Embeddings("").save(root / "memory.npz")


def encode_corrections(entries) -> bytes:
    return encode_json({"schema_version": SCHEMA_VERSION, "corrections": list(entries)})


def read_corrections(root) -> dict:
    """
    Returns {id: entry}. Raises ValueError if the file can't be read: it can't
    be recomputed, so it must not be mistaken for an empty one and overwritten.
    """
    path = Path(root) / "corrections.json"
    try:
        # utf-8-sig: Notepad may have added a byte order mark
        data = json.loads(path.read_text("utf-8-sig"))
        version = data["schema_version"]
        entries = {entry["id"]: entry for entry in data["corrections"]}
        for entry in entries.values():
            box_rect(entry["raw"]), box_rect(entry["preprocessed"])
            entry["raw"]["image"], entry["preprocessed"]["image"]
            entry["label"], entry["kind"], entry["created"]
    except (ValueError, KeyError, TypeError) as e:
        raise ValueError(f"{path} is damaged: {e!r}") from e

    if version != SCHEMA_VERSION:
        raise ValueError(f"{path} has the unknown schema version {version}")
    return entries


def read_embeddings(path) -> Embeddings | None:
    """The embeddings in a file, or None if it is missing or can't be read."""
    try:
        return Embeddings.load(path)
    except (OSError, EOFError, KeyError, ValueError, zipfile.BadZipFile):
        return None


def page_images(images, page) -> tuple[str, str]:
    """The paths of a page's raw and preprocessed image in the JSON files."""
    if page.image_id is None:
        raise ValueError("The page itself could not be saved")
    entry = images.get(page.image_id)
    for saved in entry["preprocessed"]:
        if saved["page_area"] == page.page_area:
            return entry["raw"], saved["image"]
    raise ValueError("Another instance of the app divided the page differently")


def has_ink(image, rect) -> bool:
    if image is None:
        return False
    x, y, w, h = rect
    return bool(image[y : y + h, x : x + w].any())


def rect_on_raw_page(page, rect) -> tuple:
    """Maps a box on the preprocessed page to the raw page it was made from."""
    x, y, w, h = rect
    corners = np.array(
        [[x, y, 1], [x + w, y, 1], [x, y + h, 1], [x + w, y + h, 1]], float
    ).T
    if page.transform is not None:
        corners = np.linalg.inv(page.transform) @ corners

    height, width = page.source_shape
    xs = np.clip(np.round(corners[0]), 0, width).astype(int)
    ys = np.clip(np.round(corners[1]), 0, height).astype(int)
    x0, y0 = int(xs.min()), int(ys.min())
    return (x0, y0, int(xs.max()) - x0, int(ys.max()) - y0)


def box_dict(rect) -> dict:
    return dict(zip("xywh", rect))


def box_rect(place) -> tuple:
    return tuple(int(place["box"][key]) for key in "xywh")


def overlap(a, b) -> float:
    """The shared area of two boxes as a fraction of their total area."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / (a[2] * a[3] + b[2] * b[3] - w * h)

"""
Remembers the user's corrections, for kNN suggestions and for the dataset.
Everything is kept in the app's data folder:

    corrections.json  the corrections: labels, and where each crop is
    memory.npz        their embeddings; only a cache, made from the crops
    corrections.session.jsonl
                      changes since corrections.json was written, one per line,
                      when they are kept as they are made (keep_session)

save() merges the session into the two files and empties it. The file is read
again then, so what another instance of the app saved meanwhile is kept. If the
merge is interrupted, the session is still there and is merged again: adding a
correction that is there already replaces it, and removing one that is gone does
nothing, so that does no harm.

A crop is a box on a preprocessed page; it has no file of its own. The pages are
kept by image_store. They can be preprocessed again, which moves the boxes on
them, but the boxes on the raw pages always stay right.
"""

import base64
import json
import uuid
import zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PySide6.QtCore import QLockFile

from embeddings import EMBEDDING_SIZE, Embeddings, RankedLabel, embed, has_embedding
from image_store import LOCK_TIMEOUT_MS, StoreError, encode_json, is_missing_or_empty
from ocr import make_test_image
from util import write_atomically

SCHEMA_VERSION = 1

JOURNAL_NAME = "corrections.session.jsonl"
LOCK_NAME = "corrections.json.lock"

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
    Corrections count for `combined` as soon as they are added. With
    `keep_session`, each change is also written to the session file at once, a
    line of a few kilobytes, so none is lost if the app stops; save() merges them
    into the main files. Without it, as in the app, they reach the disk only with
    save(), and load() goes back to what is on the disk.
    """

    def __init__(
        self, images, model, model_version, reference_path=None, keep_session=False
    ):
        """
        `images` is the ImageStore with the pages. `reference_path` is the file with the
        known embeddings (see scripts/create_reference.py). Without one, or if
        it was made for another model, only the corrections are known.
        """
        self.images = images
        self.root = images.root
        self.keep_session = keep_session
        self._use_model(model, model_version, reference_path)
        self.load()

    @property
    def unsaved(self) -> bool:
        """Whether there are changes that save() would write to the main files."""
        return bool(self.pending) or self.session_length > 0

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
        """
        Reads the corrections and the session, dropping changes that are in
        neither.
        """
        create_missing_files(self.root)
        with self._locked():
            entries, vectors, changes = self._read_files()
        apply_changes(entries, vectors, changes, self.model_version)
        self.entries = entries  # id -> entry
        # Changes not in the session file yet (only without keep_session)
        self.pending = []
        self.session_length = len(changes)
        self._build_memory(self._cache(vectors))

    def save(self):
        """
        Merges the session, and the changes made here, into corrections.json and
        memory.npz, which are read again first, and empties the session. Writes
        the embeddings after the corrections: if it is interrupted, they are
        completed by the next load().
        """
        create_missing_files(self.root)
        self.images.refresh()
        with self._locked():
            entries, vectors, changes = self._read_files()
            apply_changes(entries, vectors, changes + self.pending, self.model_version)
            for entry in entries.values():
                entry["preprocessed"] = self.images.locate(
                    entry["raw"], entry["preprocessed"]
                )
            write_atomically(
                self.root / "corrections.json", encode_corrections(entries.values())
            )
            self.entries = entries
            self._build_memory(self._cache(vectors))
            self.memory.save(self.root / "memory.npz")
            write_atomically(self.root / JOURNAL_NAME, b"")
        self.pending = []
        self.session_length = 0

    def _read_files(self):
        """The saved corrections, their cached embeddings by id, and the session."""
        entries = read_corrections(self.root)
        cached = read_embeddings(self.root / "memory.npz")
        vectors = {}
        if cached is not None and cached.model_version == self.model_version:
            vectors = dict(zip(cached.ids, cached.vectors))
        return entries, vectors, read_session(self.root)

    def _cache(self, vectors) -> Embeddings:
        ids = [id for id in self.entries if id in vectors]
        return Embeddings(
            self.model_version,
            [self.entries[id]["label"] for id in ids],
            np.stack([vectors[id] for id in ids]) if ids else None,
            ids,
        )

    def _record(self, change):
        if not self.keep_session:
            self.pending.append(change)
            return
        line = json.dumps(change, ensure_ascii=False, separators=(",", ":"))
        with self._locked():
            with open(self.root / JOURNAL_NAME, "ab+") as f:
                # A line the app was writing when it stopped is unfinished, and
                # would swallow this one
                end = f.seek(0, 2)
                if end:
                    f.seek(end - 1)
                    if f.read(1) != b"\n":
                        line = "\n" + line
                f.write((line + "\n").encode("utf-8"))
        self.session_length += 1

    @contextmanager
    def _locked(self):
        """While another instance of the app may be writing the files."""
        lock = QLockFile(str(self.root / LOCK_NAME))
        if not lock.tryLock(LOCK_TIMEOUT_MS):
            raise StoreError(f"{self.root / 'corrections.json'} is in use")
        try:
            yield
        finally:
            lock.unlock()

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
        self._record(
            {
                "op": "add",
                "entry": self.entries[id],
                "model_version": self.model_version,
                "vector": encode_vector(vector),
            }
        )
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
        self._record({"op": "remove", "id": id})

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


def read_session(root) -> list[dict]:
    """
    The changes in the session file. A line that can't be read, such as the
    last one when the app stopped while writing it, is left out.
    """
    path = Path(root) / JOURNAL_NAME
    if not path.exists():
        return []
    changes = []
    for line in path.read_text("utf-8").splitlines():
        try:
            change = json.loads(line)
            if change["op"] == "add":
                change["entry"]["id"], change["entry"]["label"]
            elif change["op"] != "remove" or not change["id"]:
                raise ValueError(change["op"])
        except (ValueError, KeyError, TypeError):
            continue
        changes.append(change)
    return changes


def apply_changes(entries, vectors, changes, model_version):
    """Makes the session's changes to {id: entry} and {id: embedding}."""
    for change in changes:
        if change["op"] == "add":
            entry = change["entry"]
            entries[entry["id"]] = entry
            vectors.pop(entry["id"], None)
            vector = decode_vector(change.get("vector"))
            if vector is not None and change.get("model_version") == model_version:
                vectors[entry["id"]] = vector
        else:
            entries.pop(change["id"], None)
            vectors.pop(change["id"], None)


def encode_vector(vector) -> str:
    return base64.b64encode(np.asarray(vector, "<f4").tobytes()).decode("ascii")


def decode_vector(text):
    """The embedding, or None if there is none or it can't be read."""
    if not isinstance(text, str):
        return None
    try:
        vector = np.frombuffer(base64.b64decode(text), "<f4")
    except ValueError:
        return None
    return vector if vector.shape == (EMBEDDING_SIZE,) else None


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

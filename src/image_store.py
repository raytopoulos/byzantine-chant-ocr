"""
The images the app works with, each under a number that never changes or is
given out twice. Everything is kept in the app's data folder:

    images.json                    which image has which id, and its file name
    sources/raw/{id}.png           the image as it was loaded, in greyscale
    sources/preprocessed/{id}.png  the page as OCR sees it, with white ink
    sources/masks/{id}.png         the mask painted for that, if there was one

A two-page spread becomes two pages: {id}_left.png and {id}_right.png.

An image has only one preprocessed version, the last one. corrections.json and
lyrics.json have boxes on it, so those are moved when it is replaced.
"""

import hashlib
import json
import re
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QLockFile

from util import write_atomically

SCHEMA_VERSION = 1
FILE_NAME = "images.json"

FOLDERS = ("raw", "preprocessed", "masks")

# How long to wait while another instance of the app is writing
LOCK_TIMEOUT_MS = 20_000

# Before there were ids, images were named after their file and their hash
OLD_NAME = re.compile(r".*_([0-9a-f]{12})\.png")


class StoreError(Exception):
    """The images can't be read or written as a whole."""


class UnknownImage(StoreError):
    """There is no image with this id."""


class ImageStore:
    """
    `entries` maps ids to what images.json says about them. The app may run more
    than once at a time, so the file is read again before every change.
    """

    def __init__(self, root):
        self.root = Path(root)
        self.entries = {}
        self._next_id = 1
        with self._locked():
            self._adopt_files()

    # ---- images --------------------------------------------------------

    def add(self, image, path=None, page=None) -> tuple[dict, bool]:
        """
        Saves a loaded image. Returns its entry, and whether it was known: that
        is so if an image with the same file name (and `page`, for a PDF) is the
        same as this one. If it is different, this one gets an id of its own.

        `path` may also be just a name, or None for an image that has no file.
        """
        hash = image_hash(image)
        filename = None if path is None else Path(path).name
        place = {
            "filename": filename,
            "path": str(path) if path and Path(path).is_absolute() else None,
            "page": page,
        }

        with self._locked():
            if filename is not None:
                entry = self._find(image, hash, filename, page)
                if entry is not None:
                    if not (self.root / entry["raw"]).exists():
                        self._write_image(entry["raw"], image)
                    if place["path"] is None:
                        place["path"] = entry["path"]
                    # An image without a file name may have got one now
                    if any(entry[key] != value for key, value in place.items()):
                        entry.update(place)
                        self._write()
                    return entry, True

            entry = self._new_entry(self._next_id, image, hash)
            entry.update(place)
            # The image first, so that the JSON never mentions a missing one
            self._write_image(entry["raw"], image)
            self.entries[entry["id"]] = entry
            self._next_id += 1
            self._write()
            return entry, False

    def save_preprocessed(self, id, pages, mask=None):
        """
        Replaces the preprocessed version of an image. `pages` has a tuple for
        each page: (page area, or None for the whole image; binary page;
        transform from the raw image). `mask` is the one it was made with (see
        page_mask), at the size of the raw image; it is only kept for the record.
        """
        with self._locked():
            entry = self.get(id)
            old = entry["preprocessed"]
            new = []
            for area, binary, transform in pages:
                name = f"{id}.png" if area is None else f"{id}_{area}.png"
                page = {
                    "image": f"sources/preprocessed/{name}",
                    "page_area": area,
                    "width": binary.shape[1],
                    "height": binary.shape[0],
                    "transform": np.asarray(transform, float).tolist(),
                    "updated": now(),
                }
                self._write_image(page["image"], binary)
                new.append(page)

            mask_path = f"sources/masks/{id}.png"
            if mask is not None and mask.any():
                self._write_image(mask_path, mask)
                entry["mask"] = mask_path
            else:
                (self.root / mask_path).unlink(missing_ok=True)
                entry["mask"] = None

            entry["preprocessed"] = new
            self._write()

            kept = {page["image"] for page in new}
            for page in old:
                if page["image"] not in kept:
                    (self.root / page["image"]).unlink(missing_ok=True)

            # Usually only the pixels changed, after a brush stroke for example
            def places(pages):
                return [(page["image"], page["transform"]) for page in pages]

            if places(old) != places(new):
                self._move_boxes(entry)

    def refresh(self):
        """Finds out what another instance of the app has done."""
        with self._locked():
            pass

    def get(self, id) -> dict:
        if id not in self.entries:
            raise UnknownImage(f"There is no image with the id {id}")
        return self.entries[id]

    def read(self, path):
        """The image at a path from the JSON, or None if it can't be read."""
        return read_image(self.root / path)

    def exists(self, path) -> bool:
        return (self.root / path).exists()

    def available(self) -> list[dict]:
        """The entries whose raw image is there, by id."""
        return [e for _, e in sorted(self.entries.items()) if self.exists(e["raw"])]

    # ---- boxes ---------------------------------------------------------

    def locate(self, raw, preprocessed) -> dict:
        """
        Where a box is now. `raw` and `preprocessed` are its places on the two
        images, as in corrections.json: {"image", "box"}. The raw image never
        changes, so a place on that is always right. Returns the new
        `preprocessed`, which is the old one if nothing better is known.
        """
        for entry in list(self.entries.values()):
            if entry["raw"] == raw["image"]:
                for page in entry["preprocessed"]:
                    box = move_box(raw["box"], preprocessed, page)
                    if box is not None:
                        return {"image": page["image"], "box": box}
        return preprocessed

    def _move_boxes(self, entry):
        """Updates the files that have boxes on the preprocessed image."""

        def corrections(data):
            for correction in data["corrections"]:
                if correction["raw"]["image"] == entry["raw"]:
                    correction["preprocessed"] = self.locate(
                        correction["raw"], correction["preprocessed"]
                    )

        def lyrics(data):
            for lyric_page in data["pages"]:
                for page in entry["preprocessed"]:
                    if (lyric_page["raw"]["image"], lyric_page["page_area"]) != (
                        entry["raw"],
                        page["page_area"],
                    ):
                        continue
                    old_image = lyric_page["preprocessed"]["image"]
                    for letter in lyric_page["letters"]:
                        old = {"image": old_image, "box": letter["preprocessed_box"]}
                        box = move_box(letter["raw_box"], old, page)
                        if box is not None:
                            letter["preprocessed_box"] = box
                    lyric_page["preprocessed"]["image"] = page["image"]

        self._edit_json("corrections.json", corrections)
        self._edit_json("lyrics.json", lyrics)

    def _edit_json(self, name, change) -> bool:
        """
        Returns whether the file is right now. A damaged one is left alone; its
        own module tells the user about it.
        """
        path = self.root / name
        if is_missing_or_empty(path):
            return True
        try:
            # utf-8-sig: Notepad may have added a byte order mark
            before = path.read_text("utf-8-sig")
            data = json.loads(before)
            change(data)
        except (ValueError, KeyError, TypeError) as e:
            print(f"{path} could not be updated: {e!r}", file=sys.stderr)
            return False
        after = encode_json(data)
        if after != before.encode("utf-8"):
            write_atomically(path, after)
        return True

    # ---- images.json ---------------------------------------------------

    @contextmanager
    def _locked(self):
        for folder in FOLDERS:
            (self.root / "sources" / folder).mkdir(parents=True, exist_ok=True)
        lock = QLockFile(str(self.root / (FILE_NAME + ".lock")))
        if not lock.tryLock(LOCK_TIMEOUT_MS):
            raise StoreError(f"{self.root / FILE_NAME} is in use, or can't be written")
        try:
            self._read()
            yield
        finally:
            lock.unlock()

    def _read(self):
        path = self.root / FILE_NAME
        next_id, entries = 1, {}
        if not is_missing_or_empty(path):
            try:
                data = json.loads(path.read_text("utf-8-sig"))
                version, next_id = data["schema_version"], int(data["next_id"])
                for entry in data["images"]:
                    if not isinstance(entry["id"], int) or entry["id"] in entries:
                        raise ValueError(f"the id {entry['id']!r} is not unique")
                    entry["raw"], entry["hash"], entry["width"], entry["height"]
                    entry["filename"], entry["path"], entry["page"]
                    for page in entry["preprocessed"]:
                        page["image"], page["page_area"], page["transform"]
                        page["width"], page["height"]
                    entry.setdefault("mask", None)  # older files have none
                    entries[entry["id"]] = entry
            except (ValueError, KeyError, TypeError) as e:
                raise StoreError(f"{path} is damaged: {e!r}") from e
            if version != SCHEMA_VERSION:
                raise StoreError(f"{path} has the unknown schema version {version}")

        # Also if the JSON was deleted or put back from a copy, the number of a
        # file that is there must not be given out again
        used = list(entries)
        for folder in FOLDERS:
            for file in (self.root / "sources" / folder).glob("*.png"):
                number = re.match(r"(\d+)(_left|_right)?\.png$", file.name, re.ASCII)
                if number:
                    used.append(int(number[1]))
        self.entries = entries
        self._next_id = max([next_id - 1, *used]) + 1

    def _write(self):
        data = {
            "schema_version": SCHEMA_VERSION,
            "next_id": self._next_id,
            "images": [entry for _, entry in sorted(self.entries.items())],
        }
        write_atomically(self.root / FILE_NAME, encode_json(data))

    def _find(self, image, hash, filename, page) -> dict | None:
        def is_same(entry):
            if entry["hash"] != hash:
                return False
            saved = self.read(entry["raw"])
            return saved is None or np.array_equal(saved, image)

        entries = list(self.entries.values())
        named = [e for e in entries if (e["filename"], e["page"]) == (filename, page)]
        nameless = [e for e in entries if e["filename"] is None]
        return next((e for e in named + nameless if is_same(e)), None)

    def _new_entry(self, id, image, hash) -> dict:
        return {
            "id": id,
            "filename": None,
            "path": None,
            "page": None,
            "raw": f"sources/raw/{id}.png",
            "width": image.shape[1],
            "height": image.shape[0],
            "hash": hash,
            "loaded": now(),
            "preprocessed": [],
            "mask": None,
        }

    def _write_image(self, path, image):
        write_atomically(self.root / path, encode_png(image))

    def _adopt_files(self):
        """
        Gives an entry to raw images without one: those from before there were
        ids, which are renamed too, and all of them if the JSON was deleted.
        They have no file name until a file with the same image is loaded.
        """
        changed = False
        renamed = {}
        for file in sorted((self.root / "sources" / "raw").glob("*.png")):
            old_name = OLD_NAME.fullmatch(file.name)
            if old_name:
                # It is there already if this was interrupted the last time
                id = next(
                    (i for i, e in self.entries.items() if e["hash"] == old_name[1]),
                    None,
                )
            elif re.fullmatch(r"[1-9]\d*", file.stem, re.ASCII):
                id = int(file.stem)
            else:
                continue

            if id not in self.entries:
                image = read_image(file)
                if image is None:
                    continue
                if id is None:
                    id = self._next_id
                    self._next_id += 1
                    self._write_image(f"sources/raw/{id}.png", image)
                self.entries[id] = self._new_entry(id, image, image_hash(image))
                changed = True
            if old_name:
                renamed[f"sources/raw/{file.name}"] = self.entries[id]["raw"]

        if changed or is_missing_or_empty(self.root / FILE_NAME):
            self._write()
        if not renamed:
            return

        def rename(data):
            for item in data.get("corrections", []) + data.get("pages", []):
                image = item["raw"]["image"]
                item["raw"]["image"] = renamed.get(image, image)

        # Both, even if the first one is damaged
        results = [
            self._edit_json("corrections.json", rename),
            self._edit_json("lyrics.json", rename),
        ]
        if all(results):
            for path in renamed:
                (self.root / path).unlink(missing_ok=True)


def move_box(raw_box, preprocessed, page) -> dict | None:
    """
    A box's place on `page`, an entry of "preprocessed" in images.json, or None
    if it isn't on it. `preprocessed` is where it was on an earlier version.
    """
    x, y, w, h = (raw_box[key] for key in "xywh")
    old = preprocessed["box"]
    transform = np.array(page["transform"], float)
    cx, cy, _ = transform @ (x + w / 2, y + h / 2, 1)
    if not (0 <= cx < page["width"] and 0 <= cy < page["height"]):
        return None

    # The old size is better than that of the raw box, which had to be larger to
    # hold the turned box. But half of a spread can have another scale.
    width, height = old["w"], old["h"]
    scale = np.sqrt(abs(np.linalg.det(transform[:2, :2])))
    ratio = (w + h) * scale / (width + height)
    if not 0.7 < ratio < 1.4:
        width, height = width * ratio, height * ratio

    left, top = max(0, round(cx - width / 2)), max(0, round(cy - height / 2))
    if (
        preprocessed["image"] == page["image"]
        and (width, height) == (old["w"], old["h"])
        and abs(left - old["x"]) <= 2
        and abs(top - old["y"]) <= 2
    ):
        return old  # only rounded differently
    return {
        "x": left,
        "y": top,
        "w": max(1, min(round(width), page["width"] - left)),
        "h": max(1, min(round(height), page["height"] - top)),
    }


# ---- files -----------------------------------------------------------------


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_missing_or_empty(path) -> bool:
    return not path.exists() or path.stat().st_size == 0


def encode_json(data) -> bytes:
    return (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def image_hash(image) -> str:
    digest = hashlib.sha256(str(image.shape).encode())
    digest.update(np.ascontiguousarray(image))
    return digest.hexdigest()[:12]


def encode_png(image) -> bytes:
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Could not encode the page as PNG")
    return data.tobytes()


def decode_image(data):
    """Reads the contents of an image file as greyscale, or returns None."""
    if not len(data):
        return None
    try:
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    except cv2.error:  # too large, for example
        return None


def read_image(path):
    """
    Reads an image file as greyscale, or returns None. Unlike cv2.imread, this
    also works with non-ASCII paths (e.g. Greek folder names) on Windows.
    """
    try:
        return decode_image(Path(path).read_bytes())
    except OSError:
        return None

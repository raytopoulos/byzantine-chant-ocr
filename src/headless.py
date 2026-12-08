"""
The app without its window, driven by another program over stdin and stdout.
It answers one message after another until it is told to stop. Images are loaded
once and then called by their ids, see image_store. The whole protocol is in
docs/headless-protocol.md.

Every message, in both directions, is a 12-byte header, then JSON (UTF-8), then
binary data. Either of the two can be empty. Numbers are little-endian:

    offset  size  field
    0       1     type     what the message is, see Request and Response
    1       1     reserved always 0
    2       2     id       chosen by the client; the answer has the same one
    4       4     size of the JSON
    8       4     size of the binary data
"""

import json
import os
import struct
import sys
import traceback
from enum import IntEnum
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from image_store import (
    ImageStore,
    StoreError,
    UnknownImage,
    decode_image,
    read_image,
)

PROTOCOL_VERSION = 1

HEADER = struct.Struct("<BBHII")

# Anything larger is not a message but a client that lost count
MAX_JSON_SIZE = 64 * 1024 * 1024
MAX_DATA_SIZE = 1024 * 1024 * 1024

# What preprocessing makes of larger images, see util.downsize
MAX_PAGE_SIZE = 2550 * 3300


# The version of GET_RESULT's document, for clients that keep it
RESULT_SCHEMA_VERSION = 1


class Request(IntEnum):
    """From the client. All are below 0x80."""

    HELLO = 0x01
    PING = 0x02
    SHUTDOWN = 0x03
    LOAD_MODEL = 0x10
    UPDATE_MODEL = 0x11
    LOAD_IMAGE = 0x20
    REQUEST_IMAGE = 0x21
    PREPROCESS = 0x30
    RECOGNIZE = 0x31
    GROUP = 0x32
    GET_RESULT = 0x50
    SET_ITEM = 0x40
    GET_SUGGESTIONS = 0x41
    SAVE_MEMORY = 0x51


class Response(IntEnum):
    """To the client."""

    OK = 0x80
    ERROR = 0x81


class Message(NamedTuple):
    type: int
    id: int
    json: dict | None  # None if it could not be read
    data: bytes | bytearray = b""


class RequestError(Exception):
    """A request that can't be done. `code` is for the client's code to check."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class ProtocolError(Exception):
    """The stream makes no sense anymore, so the next message can't be found."""


# ---- messages --------------------------------------------------------------


def read_message(stream) -> Message | None:
    """Waits for the next message. Returns None if the client closed the pipe."""
    header = stream.read(HEADER.size)
    if not header:
        return None
    if len(header) < HEADER.size:
        raise ProtocolError("The stream ended inside a header")

    type, reserved, id, json_size, data_size = HEADER.unpack(header)
    if reserved != 0 or json_size > MAX_JSON_SIZE or data_size > MAX_DATA_SIZE:
        raise ProtocolError(f"Not a message header: {header.hex(' ')}")

    # Both are read before the JSON is looked at, so that a mistake in it
    # doesn't lose the start of the next message
    text = read_exactly(stream, json_size)
    data = read_exactly(stream, data_size)
    try:
        content = json.loads(text) if text else {}
    except ValueError:  # UnicodeDecodeError too
        content = None
    return Message(type, id, content, data)


def read_exactly(stream, size) -> bytearray:
    buffer = bytearray(size)
    if stream.readinto(buffer) < size:
        raise ProtocolError("The stream ended inside a message")
    return buffer


def write_message(stream, message: Message):
    text = b""
    if message.json:
        text = json.dumps(
            message.json, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
    stream.write(HEADER.pack(message.type, 0, message.id, len(text), len(message.data)))
    stream.write(text)
    stream.write(message.data)
    stream.flush()


# ---- the loop --------------------------------------------------------------


class Session:
    """
    What is kept between messages. Each request has a method that gets its
    Message and returns the (JSON, data) of the answer, or raises RequestError.
    """

    def __init__(self, app_version, data_dir):
        self.app_version = app_version
        self.data_dir = data_dir
        self._images = None
        self.model = None  # (onnx model, metadata, known embeddings)
        # (model, metadata) paths of the model to use; None for the latest
        self.model_files = None
        self.memory = None  # CorrectionsMemory, for autofill
        self.tesseract = None
        # The last recognized pages, by (id, page area), for the requests that
        # change them
        self.pages = {}
        self.running = True
        self.handlers = {
            Request.HELLO: self.hello,
            Request.PING: self.ping,
            Request.SHUTDOWN: self.shutdown,
            Request.LOAD_MODEL: self.load_model_request,
            Request.UPDATE_MODEL: self.update_model,
            Request.LOAD_IMAGE: self.load_image,
            Request.REQUEST_IMAGE: self.request_image,
            Request.PREPROCESS: self.preprocess,
            Request.RECOGNIZE: self.recognize,
            Request.GROUP: self.group,
            Request.GET_RESULT: self.get_result,
            Request.SET_ITEM: self.set_item,
            Request.GET_SUGGESTIONS: self.get_suggestions,
            Request.SAVE_MEMORY: self.save_memory,
        }

    def open_images(self) -> ImageStore:
        if self._images is None:
            self._images = ImageStore(self.data_dir)
        else:
            self._images.refresh()
        return self._images

    def answer(self, request: Message) -> Message:
        try:
            handler = self.handlers.get(request.type)
            if handler is None:
                raise RequestError(
                    "unknown_request", f"There is no request 0x{request.type:02x}"
                )
            if not isinstance(request.json, dict):
                raise RequestError("bad_json", "The JSON is not a valid object")
            content, data = handler(request)
            return Message(Response.OK, request.id, content, data)
        except RequestError as e:
            error = {"code": e.code, "message": str(e)}
        except UnknownImage as e:
            error = {"code": "unknown_id", "message": str(e)}
        except StoreError as e:
            error = {"code": "storage", "message": str(e)}
        except Exception as e:
            traceback.print_exc()
            error = {"code": "internal", "message": f"{type(e).__name__}: {e}"}
        return Message(Response.ERROR, request.id, error)

    def hello(self, request):
        """The client should send this first, to see if they can talk."""
        wanted = request.json.get("protocol")
        if wanted != PROTOCOL_VERSION:
            raise RequestError(
                "wrong_protocol",
                f"This app speaks protocol {PROTOCOL_VERSION}, not {wanted}",
            )
        content = {
            "protocol": PROTOCOL_VERSION,
            "app_version": self.app_version,
            "requests": [int(type) for type in self.handlers],
        }
        return content, b""

    def ping(self, request):
        """Sends everything back, to test a client."""
        return request.json, request.data

    def shutdown(self, request):
        self.running = False
        return self.save_on_exit(), b""

    def save_on_exit(self) -> dict:
        """Merges the corrections of this session, which are safe anyway."""
        if self.memory is None or not self.memory.unsaved:
            return {}
        try:
            self.memory.save()
            return {"saved": True}
        except Exception as e:
            print(f"The corrections were not merged: {e}", file=sys.stderr)
            return {"saved": False, "message": str(e)}

    def load_image(self, request):
        """Gets one image, or the paths of many files, and returns their ids."""
        paths = request.json.get("paths")
        if paths is None:
            image = decode_image(request.data)
            if image is None:
                raise RequestError(
                    "bad_image", "There are no paths, and the data is not an image"
                )
            name = request.json.get("filename")
            if name is not None and not (isinstance(name, str) and name):
                raise RequestError("bad_request", "filename must be a text")
            images = self.open_images()
            entry, known = images.add(image, name)
            loaded = {**describe(images, entry), "known": known}
            return {"images": [loaded], "failed": []}, b""

        if request.data:
            raise RequestError("bad_request", "Send either paths or an image, not both")
        if not is_list_of(paths, str):
            raise RequestError("bad_request", "paths must be a list of file names")
        page_nums = request.json.get("pages")
        if page_nums is not None and not is_list_of(page_nums, int):
            raise RequestError("bad_request", "pages must be a list of page numbers")

        images = self.open_images()
        loaded, failed = [], []
        for path in paths:
            try:
                # One at a time: the pages of a PDF may not fit in the memory
                for image, page in read_file(path, page_nums):
                    entry, known = images.add(image, path, page)
                    loaded.append({**describe(images, entry), "known": known})
            except RequestError as e:
                failed.append({"path": path, "code": e.code, "message": str(e)})
        return {"images": loaded, "failed": failed}, b""

    def request_image(self, request):
        """Lists the images there are, or returns the ones with the given ids."""
        images = self.open_images()
        if request.json.get("list") is True:
            return {"images": [describe(images, e) for e in images.available()]}, b""

        versions = read_versions(request.json.get("version", "raw"))

        wanted = []  # (what the answer says about it, path, is the ink white)
        for id in read_ids(request.json):
            entry = images.get(id)
            if "raw" in versions:
                wanted.append(
                    (describe_pixels(id, "raw", None, entry), entry["raw"], False)
                )
            if "preprocessed" in versions:
                pages = entry["preprocessed"]
                if versions == ["preprocessed"]:
                    pages = preprocessed_pages(entry)
                for page in pages:
                    wanted.append((describe_page(id, page), page["image"], True))
            # An image without a mask is left out: having none is normal
            if "mask" in versions and has_mask(images, entry):
                wanted.append(
                    (describe_pixels(id, "mask", None, entry), entry["mask"], False)
                )
        check_size(sum(about["size"] for about, *_ in wanted))

        pixels = []
        for about, path, is_ink_white in wanted:
            image = read_saved(images, path, about)
            pixels.append(cv2.bitwise_not(image) if is_ink_white else image)
        return join_pixels([about for about, *_ in wanted], pixels)

    def preprocess(self, request):
        """Makes the black-and-white pages of some images, and returns them."""
        # Not at the top: it loads the model's libraries, and clients written in
        # Python only need the messages from this file
        from ocr import apply_crop, preprocess_image_with_transform
        from page_mask import apply_page_mask

        values = request.json.get("options", {})
        crop = read_crop(values.get("crop") if isinstance(values, dict) else None)
        if isinstance(values, dict):
            values = {k: v for k, v in values.items() if k != "crop"}
        options = read_preprocess_options(values)
        start = request.json.get("from", "raw")
        if start not in ("raw", "preprocessed"):
            raise RequestError("bad_request", "from must be raw or preprocessed")

        images = self.open_images()
        # Nothing is changed if one of them can't be done
        entries = [images.get(id) for id in read_ids(request.json)]
        check_size(sum(min(e["width"] * e["height"], MAX_PAGE_SIZE) for e in entries))
        if start == "preprocessed":
            for entry in entries:
                preprocessed_pages(entry)
        masks = read_masks(request.json.get("masks", []), request.data, entries)

        abouts, pixels = [], []
        for entry in entries:
            mask = masks.get(entry["id"])
            if start == "raw":
                # In this order in the app too
                raw = read_saved(images, entry["raw"], entry)
                source, faint = apply_page_mask(apply_crop(raw, crop), mask)
                sources = [(None, source, faint, np.eye(3))]
            else:
                sources = []
                for page in entry["preprocessed"]:
                    # The ink is white in those, and black in a page to be read
                    source = cv2.bitwise_not(read_saved(images, page["image"], page))
                    transform = np.array(page["transform"])
                    source = crop_page(source, transform, crop, entry)
                    source = ignore_on_page(source, transform, mask)
                    # Faint strokes can't come back: the page is binary already
                    sources.append((page["page_area"], source, None, transform))

            pages, angles = [], []
            for area, source, faint, before in sources:
                binary, transform, angle = preprocess_image_with_transform(
                    source, options, faint
                )
                pages.append((area, binary, transform @ before))
                angles.append(None if angle is None else float(angle))
            images.save_preprocessed(entry["id"], pages, mask)
            # Their items are not on the new page
            self.pages = {k: v for k, v in self.pages.items() if k[0] != entry["id"]}

            saved = images.get(entry["id"])["preprocessed"]
            for page, (_, binary, _), angle in zip(saved, pages, angles):
                abouts.append(
                    {**describe_page(entry["id"], page), "deskew_angle": angle}
                )
                pixels.append(cv2.bitwise_not(binary))
        return join_pixels(abouts, pixels)

    def recognize(self, request):
        """Finds the signs on preprocessed pages, and tells what they are."""
        import autofill
        from analysis_models import PageAnalysis
        from ocr import analyse_page, recognize_page

        use_lyrics = read_flag(request.json, "lyrics")
        use_memory = read_flag(request.json, "autofill")
        images = self.open_images()
        entries = [images.get(id) for id in read_ids(request.json)]
        for entry in entries:
            preprocessed_pages(entry)
        reader = self.load_tesseract() if use_lyrics else None
        model, metadata, _ = self.load_model()
        memory = self.open_memory() if use_memory else None

        pages = []
        for entry in entries:
            for saved in entry["preprocessed"]:
                page = PageAnalysis()
                page.image_id = entry["id"]
                page.page_area = saved["page_area"]
                page.original_page_num = entry["page"]
                page.transform = np.array(saved["transform"])
                page.source_shape = (entry["height"], entry["width"])
                analyse_page(page, read_saved(images, saved["image"], saved))
                recognize_page(page, model, metadata)
                page.recognized = True
                page.item_numbers = {}
                page.read_lyrics = reader is not None
                page.model_version = str(metadata.model_version)
                pages.append(page)

        autofill.refresh(pages, memory)
        if reader is not None:
            self.read_lyrics(pages)

        for page in pages:
            number_items(page)
            self.pages[page.image_id, page.page_area] = page
        return {
            "pages": [describe_recognized(page) for page in pages],
            "labels": describe_labels(metadata),
        }, b""

    def group(self, request):
        """Puts the signs of recognized pages together into notes, with their
        lyrics."""
        answer = []
        for page in self.grouped_pages(request.json):
            answer.append(describe_groups(page))
        return {"pages": answer}, b""

    def get_result(self, request):
        """Everything known of recognized pages, as one JSON document: what a
        .byzocr file had, for the client to keep or import."""
        pages = []
        for page in self.grouped_pages(request.json):
            groups = describe_groups(page)
            pages.append(
                {
                    **describe_recognized(page),
                    "page": page.original_page_num,
                    "model_version": page.model_version,
                    "segmentation": describe_segmentation(page.segmentation),
                    "groups": groups["groups"],
                    "other_text": groups["other_text"],
                }
            )
        return {
            "schema_version": RESULT_SCHEMA_VERSION,
            "app_version": self.app_version,
            "pages": pages,
        }, b""

    def grouped_pages(self, content) -> list:
        """The recognized pages of the ids in a request, grouped with its
        options."""
        from interpretation import interpret_page_analysis
        from interpretation_options import InterpretationOptions

        options = InterpretationOptions()
        for name, attribute in (
            ("min_confidence", "min_confidence_threshold"),
            ("martyria_confidence", "martyria_confidence_threshold"),
        ):
            if name in content:
                value = content[name]
                if not is_number(value) or not 0 <= value <= 1:
                    raise RequestError(
                        "bad_request", f"{name} must be a number from 0 to 1"
                    )
                setattr(options, attribute, float(value))

        images = self.open_images()
        pages = []
        for id in read_ids(content):
            for saved in preprocessed_pages(images.get(id)):
                page = self.pages.get((id, saved["page_area"]))
                if page is None:
                    raise RequestError(
                        "not_recognized", f"Image {id} has not been recognized"
                    )
                pages.append(page)

        for page in pages:
            number_items(page)
            interpret_page_analysis(page, options)
        return pages

    def set_item(self, request):
        """Corrects one item, as choosing in the app's list does."""
        import autofill
        import page_edits
        from corrections_memory import LYRIC
        from neanes_labels import extra_labels
        from ocr import classify

        content = request.json
        page, number = self.find_item(content)
        action = content.get("action")
        if action not in ACTIONS:
            raise RequestError("bad_request", "action must be " + ", ".join(ACTIONS))
        model, metadata, _ = self.load_model()
        label = content.get("label")
        if action == "label":
            labels = set(metadata.classes)
            for more in extra_labels(metadata.classes).values():
                labels.update(more)
            if label not in labels:
                raise RequestError("unknown_label", f"There is no label {label!r}")
        remember = content.get("remember", True)
        if not is_bool(remember):
            raise RequestError("bad_request", "remember must be true or false")
        use_memory = read_flag(content, "autofill")
        reader = self.load_tesseract() if read_flag(content, "lyrics") else None
        # Before anything changes, so that an error leaves the page as it was
        memory = self.open_memory() if remember or use_memory else None

        def predict(image):
            return classify(image, model, metadata.classes)

        before = {item["item"]: item for item in describe_items(page)}
        signs, regions = number_items(page)
        # (match, label or "ignore", restored) for the memory
        corrections = []
        if number in signs:
            match = signs[number]
            if action == "label":
                corrections.append((match, label, False))
                page_edits.set_label(match, label)
            elif action == "confirm":
                page_edits.confirm(match)
                if match.label is None:
                    raise RequestError(
                        "no_label", "The model has no label to confirm; send one"
                    )
                corrections.append((match, match.label, False))
            elif action == "ignore":
                corrections.append((match, IGNORE, False))
                page_edits.ignore(match)
            else:
                corrections.append((match, LYRIC, False))
                page_edits.mark_as_lyric(page, match)
        elif action != "lyric":  # a removed region is lyric text already
            rect, reasons = regions[number]
            # Unless the user, or autofill, made it text
            restored = not {page_edits.REASON_USER, page_edits.REASON_MEMORY} & set(
                reasons
            )
            if action == "label":
                match = page_edits.restore_region(page, rect, label, predict)
            else:
                guess = page_edits.predict_region(page, rect, predict)
                match = page_edits.restore_region(
                    page, rect, guess and guess[0], predict
                )
            if match is None:
                raise RequestError(
                    "no_label", "The model has no label for this box; send one"
                )
            if action == "ignore":
                page_edits.ignore(match)
                corrections.append((match, IGNORE, False))
            else:
                corrections.append((match, match.label, restored))
        number_items(page)

        answer = {"remembered": False}
        if remember:
            try:
                for match, choice, restored in corrections:
                    if choice == IGNORE:
                        # It says nothing about what the sign is, except that an
                        # earlier correction of it was wrong
                        id = memory.find_correction(page, match)
                        if id is not None:
                            memory.remove_correction(id)
                    else:
                        memory.add_correction(page, match, choice, restored)
                answer["remembered"] = bool(corrections)
            except Exception as e:
                answer["memory_error"] = str(e)

        if use_memory:
            autofill.refresh([page], memory)
        if reader is not None:
            self.read_lyrics([page])
            page.read_lyrics = True
        number_items(page)

        answer["changed"] = [
            {"id": page.image_id, "page_area": page.page_area, **item}
            for item in describe_items(page)
            if before.get(item["item"]) != item
        ]
        return answer, b""

    def get_suggestions(self, request):
        """The labels the corrections memory would put first in a list."""
        import page_edits
        from corrections_memory import LYRIC
        from ocr import classify

        content = request.json
        page, number = self.find_item(content)
        limit = content.get("limit", 3)
        if not is_int(limit) or not 1 <= limit <= 50:
            raise RequestError("bad_request", "limit must be a number from 1 to 50")
        memory = self.open_memory()

        signs, regions = number_items(page)
        answer = {}
        if number in signs:
            match = signs[number]
            rect = page_edits.rect_of(match)
            current = (
                IGNORE if match.user_ignored or match.label is None else match.label
            )
        else:
            rect, current = regions[number][0], LYRIC
            model, metadata, _ = self.load_model()
            guess = page_edits.predict_region(
                page, rect, lambda image: classify(image, model, metadata.classes)
            )
            answer["predicted"] = guess and {
                "label": guess[0],
                "confidence": round(float(guess[1]), 4),
            }
        answer["current"] = current
        answer["suggestions"] = [
            {
                "label": ranked.label,
                "similarity": round(float(ranked.similarity), 4),
                "from_user": bool(ranked.id),
            }
            for ranked in memory.suggest(page, rect, current, limit)
        ]
        return answer, b""

    def save_memory(self, request):
        """
        Merges the corrections of this session into the memory's main files,
        and writes the lyrics that were read to lyrics.json.
        """
        import lyrics
        from corrections_memory import JOURNAL_NAME, read_session

        answer = {"corrections": 0, "merged": 0, "letters": 0}
        # A session left from before is merged when the memory is opened
        session = Path(self.data_dir) / JOURNAL_NAME
        if self.memory is None and session.exists() and session.stat().st_size:
            answer["merged"] = len(read_session(self.data_dir))
            self.open_memory()
            answer["corrections"] = len(self.memory.entries)
        elif self.memory is not None:
            answer["merged"] = self.memory.session_length
            if self.memory.unsaved:  # nothing is written for nothing
                self.memory.save()
            answer["corrections"] = len(self.memory.entries)
        pages = [p for p in self.pages.values() if p.read_lyrics]
        if pages:
            images = self.open_images()
            answer["letters"] = lyrics.save(images, pages, self.load_tesseract())
        return answer, b""

    def find_item(self, content):
        """The recognized page and the item number a request is about."""
        id, number = content.get("id"), content.get("item")
        if not is_int(id) or not is_int(number):
            raise RequestError("bad_request", "id and item must be numbers")
        pages = [p for (i, _), p in self.pages.items() if i == id]
        if not pages:
            self.open_images().get(id)  # unknown_id if there is no such image
            raise RequestError("not_recognized", f"Image {id} has not been recognized")
        if "page_area" in content:
            pages = [p for p in pages if p.page_area == content["page_area"]]
            if not pages:
                raise RequestError("bad_request", "There is no such page_area")
        elif len(pages) > 1:
            raise RequestError("bad_request", "page_area is needed for a spread")
        page = pages[0]
        signs, regions = number_items(page)
        if number not in signs and number not in regions:
            raise RequestError("unknown_item", f"Image {id} has no item {number}")
        return page, number

    def read_lyrics(self, pages):
        """Reads the syllables that changed, as the app does after an edit."""
        import lyrics

        reader = self.load_tesseract()
        syllables = [(p, boxes) for p in pages for boxes in lyrics.update(p)]
        for (page, boxes), readings in zip(syllables, lyrics.read(syllables, reader)):
            page.lyric_readings[boxes] = readings
        for page in pages:
            lyrics.update(page)

    def load_model_request(self, request):
        """Changes to another model, or back to the latest one."""
        content = request.json
        paths = [content.get(name) for name in ("model", "metadata")]
        if paths == [None, None]:
            files = None
        elif not all(isinstance(p, str) and os.path.isabs(p) for p in paths):
            raise RequestError(
                "bad_request",
                "model and metadata are both absolute paths, or both left out",
            )
        else:
            for path in paths:
                if not os.path.isfile(path):
                    raise RequestError("missing_file", f"There is no file {path}")
            files = tuple(paths)
        self.use_model(files, self.read_model(files))
        return self.describe_model(), b""

    def update_model(self, request):
        """Downloads the latest model if there is a newer one."""
        from model_downloader import (
            download_latest_model,
            fetch_latest_info,
            release_version,
        )
        from model_metadata import load_metadata

        force = read_flag(request.json, "force")
        folder = self.latest_folder()
        try:
            info = fetch_latest_info()
        except Exception as e:
            raise RequestError("network", f"The latest release can't be found: {e}")
        version = release_version(info["latest_release"])
        try:
            current = load_metadata(str(folder / "metadata.json")).model_version
        except Exception:
            current = None  # missing or damaged: downloaded again
        answer = {"release": info["latest_release"], "updated": False}
        if force or str(current) != version or not self.latest_files_exist():
            print(f"Downloading {info['latest_release']}…", file=sys.stderr)
            try:
                download_latest_model(folder, info)
            except Exception as e:
                raise RequestError("network", f"The model can't be downloaded: {e}")
            answer["updated"] = True
            if self.model_files is None and self.model is not None:
                # The one in use was the latest, so the new one is used now
                self.use_model(None, self.read_model(None))
        answer["in_use"] = self.describe_model() if self.model is not None else None
        return answer, b""

    def latest_folder(self) -> Path:
        return Path(self.data_dir) / "models" / "latest"

    def latest_files_exist(self) -> bool:
        folder = self.latest_folder()
        return all(
            (folder / name).is_file()
            for name in ("current_model.onnx", "metadata.json")
        )

    def load_model(self):
        """The model in use; the first time, the latest one, downloaded if needed."""
        if self.model is None:
            self.model = self.read_model(self.model_files)
        return self.model

    def read_model(self, files):
        """(model, metadata, known embeddings) from files, or the latest model."""
        from model import load_onnx_model
        from model_downloader import download_latest_model
        from model_metadata import load_metadata

        try:
            if files is None:
                folder = self.latest_folder()
                if not self.latest_files_exist():
                    print("Downloading the model…", file=sys.stderr)
                    download_latest_model(folder)
                files = (folder / "current_model.onnx", folder / "metadata.json")
            model_path, metadata_path = (Path(f) for f in files)
            return (
                load_onnx_model(str(model_path)),
                load_metadata(str(metadata_path)),
                model_path.parent / "reference.npz",
            )
        except Exception as e:
            raise RequestError("model", f"The model can't be loaded: {e}")

    def use_model(self, files, loaded):
        """
        Uses another model. The corrections of this session are merged first,
        and the memory is opened again with the new model when it is needed.
        """
        if self.memory is not None:
            if self.memory.unsaved:
                self.memory.save()
            self.memory = None
        self.model, self.model_files = loaded, files

    def describe_model(self) -> dict:
        from embeddings import has_embedding

        model, metadata, reference = self.model
        return {
            "model_version": str(metadata.model_version),
            "latest": self.model_files is None,
            "model": None if self.model_files is None else self.model_files[0],
            # Without it, the corrections memory can't be used
            "embedding": has_embedding(model),
            "labels": describe_labels(metadata),
        }

    def open_memory(self):
        from corrections_memory import CorrectionsMemory

        model, metadata, reference = self.load_model()
        try:
            if self.memory is None:
                self.memory = CorrectionsMemory(
                    self.open_images(),
                    model,
                    metadata.model_version,
                    reference,
                    keep_session=True,
                )
                # Left from a session that stopped before it was merged
                if self.memory.unsaved:
                    self.memory.save()
        except StoreError:
            raise
        except Exception as e:
            raise RequestError("memory", f"The corrections can't be used: {e}")
        return self.memory

    def load_tesseract(self):
        from tesseract import TesseractMissing, load_tesseract

        if self.tesseract is None:
            try:
                self.tesseract = load_tesseract()
            except TesseractMissing as e:
                raise RequestError("no_tesseract", str(e))
        return self.tesseract


# ---- answers about pages ---------------------------------------------------


def number_items(page) -> tuple[dict, dict]:
    """
    Gives each box of a page its item number, which it keeps: a sign removed as
    lyric text keeps it, and so does a region that is made a sign again. New
    boxes get the next one. Returns {number: match} and {number: (rect, reasons)},
    and sets `item` on each match.
    """
    numbers = page.item_numbers
    seen = {}

    def number(rect):
        rect = tuple(int(v) for v in rect)
        # Two boxes can be the same; they are told apart by their order
        key = (rect, seen.get(rect, 0))
        seen[rect] = key[1] + 1
        return numbers.setdefault(key, len(numbers))

    signs = {}
    for match in page.matches:
        r = match.bounding_rect
        match.item = number((r.x, r.y, r.w, r.h))
        signs[match.item] = match
    reasons = {}
    for rect, reason in page.removed_regions:
        found = reasons.setdefault(tuple(int(v) for v in rect), [])
        if reason not in found:
            found.append(reason)
    regions = {number(rect): (rect, found) for rect, found in reasons.items()}
    return signs, regions


def describe_recognized(page) -> dict:
    """A page as RECOGNIZE returns it: its lines, and its items."""
    segmentation = page.segmentation
    return {
        "id": page.image_id,
        "page_area": page.page_area,
        "width": int(page.preprocessed_image.shape[1]),
        "height": int(page.preprocessed_image.shape[0]),
        "baselines": [int(y) for y in segmentation.baselines or []],
        "textlines": [int(y) for y in segmentation.textlines or []],
        "items": describe_items(page),
    }


def describe_segmentation(segmentation) -> dict:
    """The sizes GET_RESULT gives of a page, in pixels of the preprocessed
    image."""

    def number(value):
        return None if value is None else round(float(value), 2)

    return {
        "oligon_width": number(segmentation.oligon_width),
        "oligon_height": number(segmentation.oligon_height),
        "avg_text_height": number(segmentation.avg_text_height),
        "avg_baseline_gap": number(segmentation.avg_baseline_gap),
    }


def describe_items(page) -> list[dict]:
    """The items of a page: its signs in reading order, then the removed regions."""
    from page_edits import REASON_MEMORY, REASON_USER

    signs, regions = number_items(page)
    items = []
    for number, match in signs.items():
        r = match.bounding_rect
        item = {
            "item": number,
            "box": [int(r.x), int(r.y), int(r.w), int(r.h)],
            "kind": "ignored" if match.user_ignored else "sign",
            "label": match.label,
            "confidence": round(float(match.confidence), 4),
            "set_by": "model",
            "line": match.line,
            "predicted": None,
        }
        if match.predicted_label is not None:
            item["predicted"] = {
                "label": match.predicted_label,
                "confidence": round(float(match.predicted_confidence), 4),
            }
        if match.user_set:
            item["set_by"] = "user"
        elif match.memory_similarity is not None:
            item["set_by"] = "memory"
            item["similarity"] = round(float(match.memory_similarity), 4)
        items.append(item)

    for number, (box, reasons) in regions.items():
        item = {
            "item": number,
            "box": list(box),
            "kind": "lyric",
            "set_by": (
                "user"
                if REASON_USER in reasons
                else "memory" if REASON_MEMORY in reasons else "model"
            ),
            "reasons": reasons,
        }
        reading = page.lyrics.get(box)
        if reading is not None:
            item["text"] = reading.text
            item["confidence"] = round(float(reading.confidence), 4)
            if reading.initial is not None:
                item["initial"] = describe_initial(reading.initial)
        items.append(item)
    return items


# ---- answers about images --------------------------------------------------


def describe_labels(metadata) -> dict:
    """The labels a sign can be given, as in the app's list, and the Neanes
    sign each of the model's classes is."""
    from neanes_labels import NEANES_LABELS, extra_labels, neanes_ids

    return {
        "model": sorted(metadata.classes),
        "neanes": extra_labels(metadata.classes),
        "neanes_ids": neanes_ids(metadata.classes),
        "groups": NEANES_LABELS,
    }


def describe_groups(page) -> dict:
    """
    A page as GROUP returns it: its title, then the notes, martyriae and tempo
    signs with their lyrics, and drop caps before the notes they start.
    """
    from lyric_placement import extent, place_lyrics

    elements = page.interpreted_groups
    placement = place_lyrics(page, elements)
    _, regions = number_items(page)
    numbers = {tuple(int(v) for v in rect): n for n, (rect, _) in regions.items()}

    def describe_text(boxes, lines=None):
        """Items, box and what was read of some lyric boxes."""
        boxes = sorted(tuple(int(v) for v in b) for b in boxes)
        x, y, w, h = extent(boxes)
        text = {
            "items": [numbers[b] for b in boxes if b in numbers],
            "box": [int(x), int(y), int(w), int(h)],
        }
        readings = [page.lyrics[b] for b in boxes if b in page.lyrics]
        if readings:
            if lines is None:
                text["text"] = "".join(r.text for r in readings)
            else:
                text["text"] = NEWLINE.join(
                    " ".join(read_syllable(page, s) for s in line) for line in lines
                )
            text["confidence"] = round(float(min(r.confidence for r in readings)), 4)
        return text

    groups = []
    if placement.title:
        boxes = [b for line in placement.title for s in line for b in s]
        groups.append({"type": "title", **describe_text(boxes, placement.title)})
    for index, element in enumerate(elements):
        if index in placement.drop_caps:
            box = placement.drop_caps[index]
            drop_cap = {"type": "drop_cap", **describe_text([box])}
            reading = page.lyrics.get(tuple(box))
            if reading is not None and reading.initial is not None:
                drop_cap["initial"] = describe_initial(reading.initial)
            groups.append(drop_cap)
        group = describe_group(element)
        if index in placement.syllables:
            group["lyrics"] = describe_text(placement.syllables[index])
        if index in placement.melisma:
            group["melisma"] = True
        groups.append(group)
    for number, group in enumerate(groups):
        group["group"] = number
    # The number first, as it is easier to read
    groups = [{"group": g.pop("group"), **g} for g in groups]

    return {
        "id": page.image_id,
        "page_area": page.page_area,
        "groups": groups,
        "other_text": [describe_text(s) for s in placement.unplaced],
    }


def read_syllable(page, syllable) -> str:
    return "".join(page.lyrics[b].text for b in sorted(syllable) if b in page.lyrics)


def describe_initial(initial) -> dict:
    return {
        name: vote and {"text": vote[0], "confidence": round(vote[1], 4)}
        for name, vote in (("greek", initial.greek), ("english", initial.english))
    }


def describe_group(element) -> dict:
    """A note, martyria or tempo sign as GROUP returns it, with the items it was
    made of."""
    content = element.to_dict()
    content.pop("id", None)
    content.pop("components", None)

    group = element.ocr_neume_group
    base = group.base
    joined = [g.base for g in element.joined_groups]
    vareia = getattr(element, "vareia_group", None)
    support = list(group.support)
    if vareia is not None:
        support += vareia.support
    taken = {m.item for m in [base, *joined]} | (
        {vareia.base.item} if vareia else set()
    )
    support = [
        m for m in dict((m.item, m) for m in support).values() if m.item not in taken
    ]

    matches = [base, *joined, *support] + ([vareia.base] if vareia else [])
    left = min(m.bounding_rect.x for m in matches)
    top = min(m.bounding_rect.y for m in matches)
    right = max(m.bounding_rect.x + m.bounding_rect.w for m in matches)
    bottom = max(m.bounding_rect.y + m.bounding_rect.h for m in matches)

    items = {"base": base.item}
    if joined:
        items["joined"] = [m.item for m in joined]
    if support:
        items["support"] = sorted(m.item for m in support)
    if vareia is not None:
        items["vareia"] = vareia.base.item
    return {
        **content,
        "box": [int(left), int(top), int(right - left), int(bottom - top)],
        "items": items,
    }


def describe(images, entry) -> dict:
    return {
        "id": entry["id"],
        "filename": entry["filename"],
        "path": entry["path"],
        "page": entry["page"],
        "width": entry["width"],
        "height": entry["height"],
        "preprocessed": bool(entry["preprocessed"])
        and all(images.exists(page["image"]) for page in entry["preprocessed"]),
        "mask": has_mask(images, entry),
    }


def has_mask(images, entry) -> bool:
    return entry["mask"] is not None and images.exists(entry["mask"])


def describe_pixels(id, version, page_area, size) -> dict:
    width, height = size["width"], size["height"]
    return {
        "id": id,
        "version": version,
        "page_area": page_area,
        "width": width,
        "height": height,
        "format": "gray8",
        "size": width * height,
    }


def describe_page(id, page) -> dict:
    about = describe_pixels(id, "preprocessed", page["page_area"], page)
    about["transform"] = page["transform"]
    return about


def join_pixels(abouts, pixels):
    """The answer with many images: their pixels, one after another."""
    offset = 0
    for about in abouts:
        about["offset"] = offset
        offset += about["size"]
    return {"images": abouts}, b"".join(image.tobytes() for image in pixels)


def check_size(size):
    if size > MAX_DATA_SIZE:
        raise RequestError("too_large", "Too many images for one answer")


def preprocessed_pages(entry) -> list[dict]:
    if not entry["preprocessed"]:
        raise RequestError(
            "not_preprocessed", f"Image {entry['id']} has not been preprocessed"
        )
    return entry["preprocessed"]


def read_saved(images, path, size):
    """Reads an image of the store, which the user may have deleted or changed."""
    image = images.read(path)
    if image is None or image.shape != (size["height"], size["width"]):
        raise RequestError("missing_file", f"{path} is missing or was changed")
    return image


# ---- what comes with a request ---------------------------------------------


def read_file(path, page_nums):
    """Yields (image, page number) for a file. Only PDFs have page numbers."""
    if not Path(path).is_absolute():
        # The client and the app may be in different folders
        raise RequestError("bad_path", "The path is not absolute")
    if not Path(path).is_file():
        raise RequestError("bad_path", "There is no such file")

    if not path.lower().endswith(".pdf"):
        image = read_image(path)
        if image is None:
            raise RequestError("bad_image", "The file is not an image that can be read")
        yield image, None
        return

    import pymupdf

    from ocr import render_pdf_page

    try:
        doc = pymupdf.open(path)
        count = len(doc)
    except Exception as e:
        raise RequestError("bad_image", f"The PDF can't be read: {e}")
    with doc:
        if page_nums is None:
            page_nums = range(1, count + 1)
        outside = [n for n in page_nums if not 1 <= n <= count]
        if outside:
            raise RequestError("bad_page", f"The PDF has {count} pages, not {outside}")
        for number in page_nums:
            yield render_pdf_page(doc, number - 1), number


VERSIONS = ("raw", "preprocessed", "mask")


def read_versions(value) -> list[str]:
    """A version, or a list of them. "both" is raw and preprocessed."""
    if value == "both":
        value = ["raw", "preprocessed"]
    if isinstance(value, str):
        value = [value]
    if not (is_list_of(value, str) and value and set(value) <= set(VERSIONS)):
        raise RequestError(
            "bad_request",
            "version must be raw, preprocessed, mask, both, or a list of them",
        )
    return list(dict.fromkeys(value))


def read_flag(content, name) -> bool:
    value = content.get(name, False)
    if not isinstance(value, bool):
        raise RequestError("bad_request", f"{name} must be true or false")
    return value


def read_ids(content) -> list[int]:
    ids = content.get("ids")
    if not is_list_of(ids, int) or not ids:
        raise RequestError("bad_request", "ids must be a list of numbers")
    return list(dict.fromkeys(ids))  # each only once


def is_list_of(values, type) -> bool:
    return isinstance(values, list) and all(
        isinstance(v, type) and not isinstance(v, bool) for v in values
    )


def read_preprocess_options(values):
    """Makes PreprocessOptions of the JSON. Methods that aren't in it are off."""
    from ocr import PreprocessOptions

    if not isinstance(values, dict):
        raise RequestError("bad_options", "The options are not an object")

    options = PreprocessOptions()
    options.deskew = options.despeckle = options.close = False

    # name -> (attribute, is it valid, what it should be)
    known = {
        "deskew": ("deskew", is_bool, "true or false"),
        "deskew_max_angle": (
            "deskew_max_angle",
            lambda v: is_int(v) and 1 <= v <= 90,
            "a whole number from 1 to 90",
        ),
        "despeckle": ("despeckle", is_bool, "true or false"),
        "despeckle_size": (
            "despeckle_kernel_size",
            lambda v: is_int(v) and 3 <= v <= 99 and v % 2 == 1,
            "an odd number from 3 to 99",
        ),
        "close": ("close", is_bool, "true or false"),
        "close_size": (
            "close_kernel_size",
            lambda v: is_int(v) and 2 <= v <= 99,
            "a whole number from 2 to 99",
        ),
    }
    for name, value in values.items():
        if name not in known:
            raise RequestError("bad_options", f"There is no option {name!r}")
        attribute, is_valid, expected = known[name]
        if not is_valid(value):
            raise RequestError("bad_options", f"{name} must be {expected}")
        setattr(options, attribute, value)
    return options


def read_crop(value):
    """[left, top, right, bottom] as fractions of the raw image, or None."""
    if value is None:
        return None
    if not (
        isinstance(value, list)
        and len(value) == 4
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)
    ):
        raise RequestError("bad_options", "crop must be [left, top, right, bottom]")
    left, top, right, bottom = value
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise RequestError(
            "bad_options", "crop must be fractions from 0 to 1, left before right"
        )
    return tuple(float(v) for v in value)


def crop_page(page, transform, crop, raw_size):
    """
    Like ocr.apply_crop, on a page that was preprocessed before: the crop box is
    on the raw image, so it is turned as the page was. Outside it is paper.
    """
    if crop is None:
        return page
    width, height = raw_size["width"], raw_size["height"]
    left, top, right, bottom = crop
    inside = np.zeros((height, width), np.uint8)
    x0, x1 = int(round(left * width)), int(round(right * width))
    y0, y1 = int(round(top * height)), int(round(bottom * height))
    inside[y0:y1, x0:x1] = 255
    inside = cv2.warpAffine(
        inside,
        transform[:2],
        (page.shape[1], page.shape[0]),
        flags=cv2.INTER_NEAREST,
    )
    page = page.copy()
    page[inside == 0] = 255
    return page


def read_masks(about, data, entries) -> dict:
    """
    The masks sent with PREPROCESS, by id, at the size of their raw images.
    `about` is the list of {id, offset, size} in the JSON.
    """
    from page_mask import MASK_IGNORE, fit_mask

    sizes = {entry["id"]: (entry["height"], entry["width"]) for entry in entries}
    if not isinstance(about, list):
        raise RequestError("bad_mask", "masks must be a list")
    masks = {}
    for item in about:
        if not (
            isinstance(item, dict)
            and is_list_of([item.get(k) for k in ("id", "offset", "size")], int)
        ):
            raise RequestError("bad_mask", "Each mask needs an id, offset and size")
        id, offset, size = item["id"], item["offset"], item["size"]
        if id not in sizes:
            raise RequestError("bad_mask", f"Image {id} is not in ids")
        if id in masks:
            raise RequestError("bad_mask", f"There are two masks for image {id}")
        if offset < 0 or size <= 0 or offset + size > len(data):
            raise RequestError("bad_mask", f"The mask of image {id} is not in the data")

        mask = None
        try:
            mask = cv2.imdecode(
                np.frombuffer(data, np.uint8, size, offset), cv2.IMREAD_UNCHANGED
            )
        except cv2.error:
            pass
        if mask is None or mask.ndim != 2 or mask.dtype != np.uint8:
            raise RequestError(
                "bad_mask", f"The mask of image {id} is not a greyscale 8-bit PNG"
            )
        if mask.max() > MASK_IGNORE:
            raise RequestError(
                "bad_mask", f"The mask of image {id} has values other than 0, 1, 2"
            )
        masks[id] = fit_mask(mask, sizes[id])
    return masks


def ignore_on_page(page, transform, mask):
    """Makes the ignored areas of a mask on the raw image paper on a page."""
    from page_mask import MASK_IGNORE

    if mask is None:
        return page
    ignore = (mask == MASK_IGNORE).astype(np.uint8)
    ignore = cv2.warpAffine(
        ignore, transform[:2], (page.shape[1], page.shape[0]), flags=cv2.INTER_NEAREST
    )
    page = page.copy()
    page[ignore > 0] = 255
    return page


def is_bool(value):
    return isinstance(value, bool)


# SET_ITEM's actions. "ignore" is also the memory's word for an ignored sign.
ACTIONS = ("label", "confirm", "ignore", "lyric")
IGNORE = "ignore"

# Between the lines of a title
NEWLINE = chr(10)


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def serve(session: Session, requests, responses) -> int:
    """Answers messages until SHUTDOWN or the end. Returns the exit code."""
    while session.running:
        try:
            request = read_message(requests)
        except ProtocolError as e:
            print(f"Protocol error: {e}", file=sys.stderr)
            error = {"code": "protocol", "message": str(e)}
            write_message(responses, Message(Response.ERROR, 0, error))
            return 1
        if request is None:
            session.save_on_exit()  # the client is gone without a SHUTDOWN
            break
        write_message(responses, session.answer(request))
    return 0


def run(app_version, data_dir) -> int:
    if sys.stdin is None or sys.stdin.isatty():
        print(
            "Without an input file (-i), --headless is for other programs, which "
            "talk to it over stdin and stdout.",
            file=sys.stderr,
        )
        return 1

    requests, responses = take_over_stdio()
    session = Session(app_version, data_dir)
    try:
        session.open_images()
    except (StoreError, OSError) as e:
        # The requests that need them will say so too
        print(f"The images can't be used: {e}", file=sys.stderr)
    try:
        return serve(session, requests, responses)
    except OSError as e:
        # The client is gone, so nobody is waiting for the answer
        print(f"The connection was lost: {e}", file=sys.stderr)
        return 1


def take_over_stdio():
    """
    Returns stdin and stdout as binary streams that nothing else can use. A
    print() anywhere, or a program started by a library, would corrupt them:
    from now on those write to stderr and read nothing.
    """
    requests = os.fdopen(os.dup(0), "rb")
    responses = os.fdopen(os.dup(1), "wb")
    if sys.platform == "win32":
        import msvcrt

        for stream in (requests, responses):
            msvcrt.setmode(stream.fileno(), os.O_BINARY)

    nothing = os.open(os.devnull, os.O_RDWR)
    os.dup2(nothing, 0)
    if sys.stderr is None:
        # The built app has no console, and the client may not want stderr
        os.dup2(nothing, 2)
        sys.stderr = open(os.devnull, "w")
    os.dup2(2, 1)
    os.close(nothing)
    sys.stdin = open(os.devnull)
    sys.stdout = sys.stderr
    return requests, responses

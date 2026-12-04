"""
Reads the lyrics with Tesseract: the regions that text removal, or the user,
took out of a page. Each region is the box of one letter, or of an accent.

Tesseract reads letters much better among their neighbours than alone, so it
gets a syllable at a time, and its letters are then matched with the boxes.
The large initials (archigrammata) are read on their own, in Greek and English.

The result is kept in lyrics.json in the app's data folder, by page:

    raw, preprocessed   the images of the page, shared with corrections.json
    letters             their boxes on both images, with the text read in them
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from corrections_memory import (
    box_dict,
    encode_png,
    image_hash,
    is_missing_or_empty,
    page_name,
    rect_on_raw_page,
)
from embeddings import write_atomically
from page_edits import REASON_USER
from tesseract import Initial
from text_removal import REASON_MELISMA

SCHEMA_VERSION = 1
FILE_NAME = "lyrics.json"

# All in text heights
MIN_LETTER_HEIGHT = 0.5  # anything lower is an accent or punctuation
MAX_LETTER_HEIGHT = 2.5  # anything higher is an initial, or not text at all
MAX_LETTER_WIDTH = 6  # letters may touch
MAX_LETTER_GAP = 1.0  # between the letters of a syllable
MAX_ACCENT_DISTANCE = 0.6  # from its letter

MAX_INITIAL_HEIGHT = 15
MIN_INITIAL_WIDTH = 1.0
MAX_INITIAL_WIDTH = 2.0  # in heights of the initial
MAX_INITIAL_GAP = 3.0  # to the neumes or lyrics on its right

MARGIN = 10  # white pixels around a syllable

# For match_letters: what it costs if a box or a character has no partner...
COST_EMPTY = 1.0
COST_EMPTY_MARK = 0.1  # accents may stand beside their letter
COST_EXTRA = 1.0
COST_EXTRA_IN_WIDE = 0.4
TOUCHING_LETTERS_WIDTH = 1.5  # in text heights
# ...if a letter is given to a mark, or the other way round, and if a character
# is a text height away from its box
COST_WRONG_KIND = 0.5
COST_OFF = 0.15


class Reading(NamedTuple):
    text: str
    confidence: float  # of the least certain letter
    initial: Initial | None = None  # more about it, if it is one


# ---- reading ---------------------------------------------------------------


def update(page) -> list[tuple]:
    """
    Sets `page.lyrics` (box -> Reading) from what has been read so far. Returns
    the syllables, each a tuple of boxes, that still have to be read. An initial
    is a syllable of one box.
    """
    regions = {
        tuple(r) for r, reason in page.removed_regions if reason != REASON_MELISMA
    }
    if page.lyric_syllables is None or page.lyric_syllables[0] != regions:
        syllables = find_syllables(regions, page.segmentation)
        syllables += [(rect,) for rect in find_initials(page, regions)]
        page.lyric_syllables = (regions, syllables)

    page.lyrics = {}
    missing = []
    for syllable in page.lyric_syllables[1]:
        if syllable in page.lyric_readings:
            page.lyrics.update(page.lyric_readings[syllable])
        else:
            missing.append(syllable)
    return missing


def find_syllables(regions, segmentation) -> list[tuple]:
    """Groups the boxes of letters that stand together, with their accents."""
    height = segmentation.avg_text_height if segmentation is not None else None
    if not height:
        return []

    letters, accents = [], []
    for rect in sorted(regions):
        _, _, w, h = rect
        if h > MAX_LETTER_HEIGHT * height or w > MAX_LETTER_WIDTH * height:
            continue
        (letters if h >= MIN_LETTER_HEIGHT * height else accents).append(rect)

    # Sorted by x, so a letter can only join what is already there
    syllables = []
    for letter in letters:
        near = [
            s
            for s in syllables
            if any(
                letter[0] - (other[0] + other[2]) < MAX_LETTER_GAP * height
                and same_line(letter, other)
                for other in s
            )
        ]
        syllables = [s for s in syllables if not any(s is n for n in near)]
        syllables.append([rect for s in near for rect in s] + [letter])

    with_accents = [list(s) for s in syllables]
    for accent in accents:
        nearest, best = None, MAX_ACCENT_DISTANCE * height
        for i, syllable in enumerate(syllables):
            for letter in syllable:
                d = distance(accent, letter)
                if d < best:
                    nearest, best = i, d
        if nearest is not None:
            with_accents[nearest].append(accent)

    return [tuple(sorted(s)) for s in with_accents]


def is_initial_shaped(rect, height) -> bool:
    _, _, w, h = rect
    return (
        MAX_LETTER_HEIGHT * height < h <= MAX_INITIAL_HEIGHT * height
        and MIN_INITIAL_WIDTH * height <= w <= MAX_INITIAL_WIDTH * h
    )


def find_initials(page, regions) -> list[tuple]:
    """
    The large letters among the regions. Scan edges and binding holes can have
    the same size, but they don't stand right before a line. What the user
    marked as text is believed to be an initial anywhere.
    """
    height = page.segmentation.avg_text_height if page.segmentation else None
    if not height:
        return []

    marked = {tuple(r) for r, reason in page.removed_regions if reason == REASON_USER}
    others = regions | {
        (r.x, r.y, r.w, r.h) for r in (m.bounding_rect for m in page.matches)
    }
    others = [r for r in others if r[3] >= MIN_LETTER_HEIGHT * height / 2]

    def stands_before_a_line(rect):
        x, y, w, h = rect
        return any(
            0 <= o[0] - (x + w) + height / 2 <= MAX_INITIAL_GAP * height
            and y <= o[1] + o[3] / 2 <= y + h
            and o[3] < h / 2
            for o in others
        )

    return sorted(
        rect
        for rect in regions
        if is_initial_shaped(rect, height)
        and (rect in marked or stands_before_a_line(rect))
    )


def read(syllables, reader) -> list[dict]:
    """
    Reads syllables, given as (page, boxes), with a tesseract.Tesseract. Returns
    the Readings of each by box, to be kept in `page.lyric_readings`.
    """
    initial = [
        is_initial_shaped(boxes[0], page.segmentation.avg_text_height)
        for page, boxes in syllables
    ]
    images = [syllable_image(page, boxes) for page, boxes in syllables]
    words = iter(reader.read_words([i for i, big in zip(images, initial) if not big]))
    initials = iter(reader.read_initials([i for i, big in zip(images, initial) if big]))

    results = []
    for (page, boxes), big in zip(syllables, initial):
        if not big:
            results.append(match_letters(page, boxes, next(words)))
            continue
        letter = next(initials)
        results.append(
            {}
            if letter is None
            else {boxes[0]: Reading(letter.text, letter.confidence, letter)}
        )
    return results


def same_line(a, b) -> bool:
    shared = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return shared >= 0.4 * min(a[3], b[3])


def distance(a, b) -> float:
    dx = max(a[0] - (b[0] + b[2]), b[0] - (a[0] + a[2]), 0)
    dy = max(a[1] - (b[1] + b[3]), b[1] - (a[1] + a[3]), 0)
    return (dx * dx + dy * dy) ** 0.5


def syllable_image(page, syllable) -> np.ndarray:
    """The syllable in black on white, without anything else that is near it."""
    left, top = syllable[0][0], min(r[1] for r in syllable)
    right = max(x + w for x, _, w, _ in syllable)
    bottom = max(y + h for _, y, _, h in syllable)

    image = np.full((bottom - top, right - left), 255, np.uint8)
    for x, y, w, h in syllable:
        ink = page.preprocessed_image[y : y + h, x : x + w]
        image[y - top : y - top + h, x - left : x - left + w] = 255 - ink
    return cv2.copyMakeBorder(
        image, MARGIN, MARGIN, MARGIN, MARGIN, cv2.BORDER_CONSTANT, value=255
    )


def match_letters(page, syllable, characters) -> dict:
    """
    Which box each of Tesseract's characters is in: box -> Reading. It reads
    them in the right order, but where it says they are can be a whole letter
    off. So they are dealt out to the boxes in order, one each if possible, and
    the positions only decide which box is left out or gets two.
    """
    height = page.segmentation.avg_text_height
    boxes = boxes_in_order(syllable, height)
    left = syllable[0][0] - MARGIN

    def cost(box, start, end):
        """Of giving the characters from start up to end to this box."""
        x, _, w, h = box
        mark = h < MIN_LETTER_HEIGHT * height
        if start == end:
            return COST_EMPTY_MARK if mark else COST_EMPTY
        # Letters that touch are one box
        wide = w > TOUCHING_LETTERS_WIDTH * height
        total = (end - start - 1) * (COST_EXTRA_IN_WIDE if wide else COST_EXTRA)
        for c in characters[start:end]:
            off = (c.left + c.right) / 2 + left - (x + w / 2)
            total += COST_OFF * abs(off) / height
            if mark == any(letter.isalnum() for letter in c.text):
                total += COST_WRONG_KIND
        return total

    # best[n]: the cheapest way to give the first n characters to the boxes so
    # far, as (cost, where the characters of each box end)
    best = {0: (0.0, ())}
    for box in boxes:
        best = {
            end: min(
                (total + cost(box, start, end), ends + (end,))
                for start, (total, ends) in best.items()
                if start <= end
            )
            for end in range(len(characters) + 1)
        }

    found, start = {}, 0
    for box, end in zip(boxes, best[len(characters)][1]):
        if end > start:
            cs = characters[start:end]
            found[box] = Reading(
                "".join(c.text for c in cs), min(c.confidence for c in cs)
            )
        start = end
    return found


def boxes_in_order(syllable, height) -> list[tuple]:
    """
    The boxes that have characters of their own: the letters, and marks that
    stand beside them, like a full stop. Not accents, or parts of a letter.
    """
    letters = [r for r in syllable if r[3] >= MIN_LETTER_HEIGHT * height]
    letters = [r for r in letters if not any(is_inside(r, o) for o in letters)]
    marks = [
        r
        for r in syllable
        if r[3] < MIN_LETTER_HEIGHT * height
        and not any(r[0] < o[0] + o[2] and o[0] < r[0] + r[2] for o in letters)
    ]
    return sorted(letters + marks, key=lambda r: r[0] + r[2] / 2)


def is_inside(a, b) -> bool:
    return (
        a != b
        and b[0] <= a[0]
        and b[1] <= a[1]
        and a[0] + a[2] <= b[0] + b[2]
        and a[1] + a[3] <= b[1] + b[3]
    )


# ---- lyrics.json -----------------------------------------------------------


def create_missing_file(root):
    path = Path(root) / FILE_NAME
    if is_missing_or_empty(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        write_atomically(path, encode([]))


def encode(pages) -> bytes:
    data = {"schema_version": SCHEMA_VERSION, "pages": pages}
    return (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def read_file(root) -> list[dict]:
    """Raises ValueError if the file can't be read, so it isn't overwritten."""
    path = Path(root) / FILE_NAME
    try:
        # utf-8-sig: Notepad may have added a byte order mark
        data = json.loads(path.read_text("utf-8-sig"))
        version, pages = data["schema_version"], data["pages"]
        for page in pages:
            page_key(page)
    except (ValueError, KeyError, TypeError) as e:
        raise ValueError(f"{path} is damaged: {e!r}") from e
    if version != SCHEMA_VERSION:
        raise ValueError(f"{path} has the unknown schema version {version}")
    return pages


def page_key(entry):
    return entry["raw"]["image"], entry["page_area"]


def save(root, pages, sources, source_path, reader) -> int:
    """
    Writes the lyrics of `pages` to lyrics.json, replacing what it had for the
    same pages, and the images that aren't saved yet. `sources` has the raw
    pages by index. Returns how many letters were written.
    """
    root = Path(root)
    create_missing_file(root)
    entries = {page_key(entry): entry for entry in read_file(root)}

    count = 0
    for page in pages:
        raw_image = sources[page.source_index]
        name = page_name(source_path, page.original_page_num)
        raw_path = save_image(root, "raw", name, raw_image)
        if page.page_area is not None:
            name += f"_{page.page_area}"
        entry = {
            "raw": {"image": raw_path},
            "preprocessed": {
                "image": save_image(root, "preprocessed", name, page.preprocessed_image)
            },
            "page_area": page.page_area,
            "tesseract": {"version": reader.version, "languages": reader.languages},
            "updated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "letters": [
                letter_entry(page, rect, reading, raw_image.shape)
                for rect, reading in in_reading_order(page)
            ],
        }
        entries[page_key(entry)] = entry
        count += len(entry["letters"])

    write_atomically(root / FILE_NAME, encode(list(entries.values())))
    return count


def letter_entry(page, rect, reading, raw_shape) -> dict:
    entry = {
        "text": reading.text,
        "confidence": round(reading.confidence, 4),
        "raw_box": box_dict(rect_on_raw_page(page, rect, raw_shape)),
        "preprocessed_box": box_dict([int(v) for v in rect]),
    }
    if reading.initial is not None:
        entry["initial"] = {
            name: vote and {"text": vote[0], "confidence": round(vote[1], 4)}
            for name, vote in (
                ("greek", reading.initial.greek),
                ("english", reading.initial.english),
            )
        }
    return entry


def describe(reading) -> str:
    text = f"{reading.text} {reading.confidence:.0%}"
    if reading.initial is not None:
        votes = [
            f"{name}: {vote[0]} {vote[1]:.0%}"
            for name, vote in (
                ("Greek", reading.initial.greek),
                ("English", reading.initial.english),
            )
            if vote is not None
        ]
        text += f" (initial; {', '.join(votes)})"
    return text


def in_reading_order(page) -> list[tuple]:
    """The (box, Reading) pairs of a page, line by line."""
    lines = []
    for box in sorted(page.lyrics, key=lambda r: r[1] + r[3] / 2):
        middle = box[1] + box[3] / 2
        if lines and middle - last < page.segmentation.avg_text_height / 2:
            lines[-1].append(box)
        else:
            lines.append([box])
        last = middle
    return [(box, page.lyrics[box]) for line in lines for box in sorted(line)]


def save_image(root, folder, name, image) -> str:
    """Saves the image unless it is there already; returns its path in `root`."""
    ending = f"_{image_hash(image)}.png"
    for file in (root / "sources" / folder).glob("*" + ending):
        return f"sources/{folder}/{file.name}"
    path = f"sources/{folder}/{name}{ending}"
    (root / path).parent.mkdir(parents=True, exist_ok=True)
    write_atomically(root / path, encode_png(image))
    return path

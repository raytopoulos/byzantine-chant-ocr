"""
Optional access to Tesseract, the text recognition program, for the lyrics.

It takes two installs: the pytesseract package, and Tesseract itself, which
pytesseract runs.
"""

import html
import os
import re
import shutil
import sys
import tempfile
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

DOWNLOAD_URL = "https://github.com/UB-Mannheim/tesseract/wiki"

# Modern and ancient Greek. Together they read printed lyrics better than
# either of them alone.
LANGUAGES = ("ell", "grc")

# Large initials (archigrammata) are often drawn like medieval Latin letters,
# so they are read as English too
ENGLISH = "eng"

# Each image is one word. Tesseract's other modes miss more short syllables.
SINGLE_WORD = 8
SINGLE_CHARACTER = 10

# No single reading of an initial can be trusted, so each is read at all these
# heights, in both modes and in every language, and the readings vote. English
# counts for less: it can't tell Γ from T or Λ from A. This gets 92% of the Greek
# capitals right in 15 fonts, also when narrowed or hollowed out, against 89%
# without English and 57% with only English.
INITIAL_HEIGHTS = (30, 40, 60, 100)
INITIAL_MODES = (SINGLE_WORD, SINGLE_CHARACTER)
ENGLISH_WEIGHT = 0.5
INITIAL_MARGIN = 12

# Letter shapes that are read as symbols of their own
SAME_LETTERS = str.maketrans("ϱµϑϕϖϰϐ", "ρμθφπκβ")

# The Greek capitals that Latin capitals look like, medieval ones included
GREEK_FOR_LATIN = dict(zip("ABCEHIKLMNOPQTUVWXYZ0", "ΑΒΣΕΗΙΚΛΜΝΟΡΘΤΥΥΩΧΥΖΟ"))

CHARACTER = re.compile(
    r"class='ocrx_cinfo' title='x_bboxes (\d+) \d+ (\d+) \d+; x_conf ([\d.]+)'>"
    r"(.*?)</span>"
)


class TesseractMissing(Exception):
    """The message is meant for the user."""


class Character(NamedTuple):
    text: str
    confidence: float  # 0 to 1
    left: int
    right: int


class Initial(NamedTuple):
    """
    A capital letter, and the share of the votes it got. `greek` and `english`
    are what each would say alone, as (letter, share), or None.
    """

    text: str
    confidence: float
    greek: tuple | None
    english: tuple | None


class Tesseract:
    def __init__(self, pytesseract, version, languages, has_english=False):
        self.pytesseract = pytesseract
        self.version = str(version)
        self.greek = list(languages)
        self.languages = "+".join(languages)
        self.has_english = has_english

    def read_initials(self, images) -> list[Initial | None]:
        """Reads greyscale images of one large capital each."""
        if not images:
            return []
        scaled = [
            scale_initial(i, height) for i in images for height in INITIAL_HEIGHTS
        ]
        greek = [defaultdict(float) for _ in images]
        english = [defaultdict(float) for _ in images]
        for language in self.greek + [ENGLISH] * self.has_english:
            votes = english if language == ENGLISH else greek
            for mode in INITIAL_MODES:
                words = self.read_words(scaled, language, mode)
                for i, word in enumerate(words):
                    letter = capital(word)
                    if letter is not None:
                        confidence = min(c.confidence for c in word)
                        votes[i // len(INITIAL_HEIGHTS)][letter] += confidence

        # The most votes there can be
        per_language = len(INITIAL_HEIGHTS) * len(INITIAL_MODES)
        most_greek = per_language * len(self.greek)
        most = most_greek + per_language * ENGLISH_WEIGHT * self.has_english

        initials = []
        for greek_votes, english_votes in zip(greek, english):
            # Only Greek capitals can win, whatever was read
            votes = defaultdict(float)
            for letter, count in greek_votes.items():
                if "Α" <= letter <= "Ω":
                    votes[letter] += count
            for letter, count in english_votes.items():
                if letter in GREEK_FOR_LATIN:
                    votes[GREEK_FOR_LATIN[letter]] += count * ENGLISH_WEIGHT
            winner = most_voted(votes, most)
            initials.append(
                None
                if winner is None
                else Initial(
                    *winner,
                    most_voted(greek_votes, most_greek),
                    most_voted(english_votes, per_language),
                )
            )
        return initials

    def read_words(
        self, images, languages=None, mode=SINGLE_WORD
    ) -> list[list[Character]]:
        """Reads greyscale images of one word each, in a single run."""
        from PIL import Image

        if not images:
            return []
        first, *rest = [Image.fromarray(image) for image in images]
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "words.tif")
            first.save(path, save_all=True, append_images=rest)
            output = self.pytesseract.image_to_pdf_or_hocr(
                path,
                lang=languages or self.languages,
                config=f"--psm {mode} --dpi 300 -c hocr_char_boxes=1",
                extension="hocr",
            ).decode("utf-8")

        pages = output.split("<div class='ocr_page'")[1:]
        if len(pages) != len(images):
            raise RuntimeError(
                f"Tesseract read {len(pages)} of {len(images)} images of lyrics"
            )
        return [
            [
                Character(
                    html.unescape(text).translate(SAME_LETTERS),
                    float(confidence) / 100,
                    int(left),
                    int(right),
                )
                for left, right, confidence, text in CHARACTER.findall(page)
            ]
            for page in pages
        ]


def scale_initial(image, height) -> np.ndarray:
    width = max(1, round(image.shape[1] * height / image.shape[0]))
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    m = INITIAL_MARGIN
    return cv2.copyMakeBorder(image, m, m, m, m, cv2.BORDER_CONSTANT, value=255)


def capital(word) -> str | None:
    """The one letter that was read, as a capital without accents."""
    text = unicodedata.normalize("NFD", "".join(c.text for c in word))
    text = "".join(c for c in text if unicodedata.category(c)[0] in "LN").upper()
    return text if len(text) == 1 else None


def most_voted(votes, most) -> tuple | None:
    if not votes:
        return None
    letter = max(votes, key=votes.get)
    return letter, votes[letter] / most


def load_tesseract() -> Tesseract:
    """
    Returns Tesseract, ready to use, or raises TesseractMissing. Can be called
    again after installing what was missing.
    """
    try:
        import pytesseract
    except ImportError as e:
        raise TesseractMissing(
            f"The Python package pytesseract can't be loaded:\n{e}\n\n"
            "Install it with: pip install pytesseract"
        ) from e

    path = find_tesseract()
    if path is None:
        message = (
            "Tesseract itself is not installed, or it can't be found. "
            "The pytesseract package is only a wrapper for it."
        )
        if sys.platform == "win32":
            message += f"\n\nYou can get the Windows installer at:\n{DOWNLOAD_URL}"
        raise TesseractMissing(message)

    pytesseract.pytesseract.tesseract_cmd = path
    try:
        version = pytesseract.get_tesseract_version()
        installed = pytesseract.get_languages()
    # It raises SystemExit if the version is too old
    except (Exception, SystemExit) as e:
        raise TesseractMissing(f"Tesseract was found but can't be used:\n{e}") from e

    languages = [language for language in LANGUAGES if language in installed]
    if not languages:
        raise TesseractMissing(
            "Tesseract is installed without Greek. Add ell.traineddata (modern) "
            "and grc.traineddata (ancient Greek) to its tessdata folder."
        )
    return Tesseract(pytesseract, version, languages, ENGLISH in installed)


def find_tesseract() -> str | None:
    path = shutil.which("tesseract")
    if path is not None or sys.platform != "win32":
        return path

    # The Windows installer doesn't add it to PATH
    for variable, folder in (
        ("ProgramFiles", "Tesseract-OCR"),
        ("ProgramFiles(x86)", "Tesseract-OCR"),
        ("LOCALAPPDATA", "Programs/Tesseract-OCR"),
        ("LOCALAPPDATA", "Tesseract-OCR"),
    ):
        base = os.environ.get(variable)
        if base and (exe := Path(base, folder, "tesseract.exe")).is_file():
            return str(exe)
    return None

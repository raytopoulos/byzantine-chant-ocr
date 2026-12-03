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
from pathlib import Path
from typing import NamedTuple

DOWNLOAD_URL = "https://github.com/UB-Mannheim/tesseract/wiki"

# Modern and ancient Greek. Together they read printed lyrics better than
# either of them alone.
LANGUAGES = ("ell", "grc")

# Each image is one word. Tesseract's other modes miss more short syllables.
SINGLE_WORD = 8

# Letter shapes that are read as symbols of their own
SAME_LETTERS = str.maketrans("ϱµϑϕϖϰϐ", "ρμθφπκβ")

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


class Tesseract:
    def __init__(self, pytesseract, version, languages):
        self.pytesseract = pytesseract
        self.version = str(version)
        self.languages = "+".join(languages)

    def read_words(self, images) -> list[list[Character]]:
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
                lang=self.languages,
                config=f"--psm {SINGLE_WORD} --dpi 300 -c hocr_char_boxes=1",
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
    return Tesseract(pytesseract, version, languages)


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

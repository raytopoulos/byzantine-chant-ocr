import os
from pathlib import Path

import requests

OWNER = "raytopoulos"
REPO = "byzantine-chant-ocr"
BRANCH = "master"

# URL of the JSON file in the repo that names the latest release
LATEST_JSON_URL = (
    f"https://raw.githubusercontent.com/{OWNER}/{REPO}/{BRANCH}/dist/model/latest.json"
)

# Seconds to wait for the server to answer, or between two pieces of a download
TIMEOUT = 60


def fetch_latest_info() -> dict:
    """dist/model/latest.json: the latest release and the URLs of its assets."""
    response = requests.get(LATEST_JSON_URL, timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


def release_version(tag: str) -> str:
    """The model version of a release tag: "model/v0.0.4" -> "0.0.4"."""
    return tag.rsplit("/", 1)[-1].removeprefix("v")


def download_latest_model(out_dir: Path, latest_info: dict | None = None):
    """
    Downloads the latest model assets based on dist/model/latest.json in the repo.
    Saves current_model.onnx and metadata.json into out_dir. Both are
    downloaded before either is replaced, so a failed download leaves the old
    model as it was.

    Returns:
        str: The tag of the latest release.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if latest_info is None:
        latest_info = fetch_latest_info()

    files = {
        out_dir / "current_model.onnx": latest_info["assets"]["model"],
        out_dir / "metadata.json": latest_info["assets"]["metadata"],
    }
    parts = {}
    try:
        for path, url in files.items():
            part = path.with_name(path.name + ".part")
            parts[path] = part
            r = requests.get(url, timeout=TIMEOUT)
            r.raise_for_status()
            part.write_bytes(r.content)
        for path, part in parts.items():
            os.replace(part, path)
    finally:
        for part in parts.values():
            part.unlink(missing_ok=True)

    return latest_info["latest_release"]

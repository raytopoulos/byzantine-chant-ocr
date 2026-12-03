"""
Hand corrections to a recognized page, made in the editor before saving.

Detections (ContourMatch) can be relabelled, confirmed, ignored, or marked as
lyric text, which moves them to the page's removed regions. A removed region
can be turned back into a detection. Notes are rebuilt from the detections
when the analysis is saved, so these edits end up in the output.

`predict(test_image) -> (label, confidence)` runs the model on one region.
"""

import cv2
import numpy as np

from analysis_models import Circle, ContourMatch, PageAnalysis, Rect
from corrections_memory import overlap
from ocr import assign_lines_to_matches, make_test_image, sort_matches

REASON_USER = "marked as lyric by you"
REASON_MEMORY = "looks like lyric text you corrected"

# Boxes that overlap this much, before and after a page was reprocessed, are
# the same sign
SAME_SIGN_OVERLAP = 0.7


def rect_of(match: ContourMatch) -> tuple:
    r = match.bounding_rect
    return (r.x, r.y, r.w, r.h)


def renumber(page: PageAnalysis):
    for i, m in enumerate(page.matches):
        m.id = i


def set_label(match: ContourMatch, label: str):
    """Sets the label by hand; a hand-set label counts as 100% confident."""
    match.label = label
    match.confidence = 1.0
    match.user_set = True
    match.user_ignored = False
    match.memory_similarity = None


def confirm(match: ContourMatch):
    """'I'm sure': keeps the current (or predicted) label at 100%."""
    label = match.label or match.predicted_label
    if label is not None:
        set_label(match, label)


def ignore(match: ContourMatch):
    """Keeps the detection out of the notes without calling it text."""
    match.label = None
    match.confidence = 0
    match.user_set = True
    match.user_ignored = True
    match.memory_similarity = None


def mark_as_lyric(page: PageAnalysis, match: ContourMatch) -> tuple:
    """Removes a detection as lyric text. Returns its rect."""
    return remove_as_lyric(page, match, REASON_USER)


def remove_as_lyric(page: PageAnalysis, match: ContourMatch, reason) -> tuple:
    rect = rect_of(match)
    page.matches.remove(match)
    page.removed_regions.append((rect, reason))

    if page.image_with_text_removed is not None:
        x, y, w, h = rect
        cv2.rectangle(
            page.image_with_text_removed, (x, y), (x + w, y + h), 0, cv2.FILLED
        )

    renumber(page)
    return rect


def predict_region(page: PageAnalysis, rect, predict):
    """The model's (label, confidence) for a removed region, or None."""
    if predict is None or page.preprocessed_image is None:
        return None
    test_image = make_test_image(page.preprocessed_image, tuple(rect))
    if test_image is None:
        return None
    return predict(test_image)


def restore_region(page: PageAnalysis, rect, label=None, predict=None):
    """
    Turns a removed region back into a detection. It gets `label`, or the
    model's prediction if `label` is None, at 100% confidence. Returns the new
    ContourMatch, or None if there is no label to give it.
    """
    rect = tuple(rect)
    x, y, w, h = rect

    match = ContourMatch()
    match.bounding_rect = Rect(rect)
    match.bounding_circle = Circle(((x + w / 2, y + h / 2), (w * w + h * h) ** 0.5 / 2))
    match.test_image = make_test_image(page.preprocessed_image, rect)

    if match.test_image is not None and predict is not None:
        match.predicted_label, match.predicted_confidence = predict(match.test_image)

    label = label or match.predicted_label
    if label is None:
        return None
    set_label(match, label)

    put_back(page, match)
    return match


def put_back(page: PageAnalysis, match: ContourMatch):
    """Makes a detection of a removed region."""
    rect = rect_of(match)
    x, y, w, h = rect
    page.removed_regions = [
        (r, reason) for r, reason in page.removed_regions if tuple(r) != rect
    ]

    # Put the pixels back so the "Text removed" view shows the neume again
    if page.image_with_text_removed is not None:
        page.image_with_text_removed[y : y + h + 1, x : x + w + 1] = (
            page.preprocessed_image[y : y + h + 1, x : x + w + 1]
        )

    if page.segmentation is not None:
        assign_lines_to_matches([match], page.segmentation.baselines)

    page.matches.append(match)
    sort_matches(page.matches)
    renumber(page)


def carry_over(old_pages: list[PageAnalysis], new_pages: list[PageAnalysis]):
    """
    Takes the corrections along when an input page is reprocessed, e.g. after
    a mask was painted on it. The new pages aren't recognized yet, so they are
    kept in `carried_edits` until apply_carried.
    """
    if len(old_pages) != len(new_pages):
        return
    for old, new in zip(old_pages, new_pages):
        # Preprocessing may have scaled or rotated the page differently
        to_new = new.transform @ np.linalg.inv(old.transform)
        new.carried_edits = [
            (move_rect(rect, to_new), label, kind)
            for rect, label, kind in old.carried_edits + edits(old)
        ]


def edits(page: PageAnalysis) -> list[tuple]:
    """The corrections on a page as (rect, label, "label"/"ignore"/"lyric")."""
    result = [
        (rect_of(m), m.label, "ignore" if m.user_ignored else "label")
        for m in page.matches
        if m.user_set
    ]
    result += [
        (tuple(rect), None, "lyric")
        for rect, reason in page.removed_regions
        if reason == REASON_USER
    ]
    return result


def move_rect(rect, transform) -> tuple:
    x, y, w, h = rect
    corners = np.array([[x, y, 1], [x + w, y, 1], [x, y + h, 1], [x + w, y + h, 1]])
    moved = (corners @ transform.T)[:, :2]
    (left, top), (right, bottom) = moved.min(axis=0), moved.max(axis=0)
    return (left, top, right - left, bottom - top)


def apply_carried(page: PageAnalysis, predict):
    """
    Makes the carried corrections again, now that the page is recognized.
    Signs that changed shape or are gone, e.g. masked, are skipped.
    """
    for rect, label, kind in page.carried_edits:
        match = max(page.matches, key=lambda m: overlap(rect_of(m), rect), default=None)
        if match is None or overlap(rect_of(match), rect) < SAME_SIGN_OVERLAP:
            if kind == "lyric":
                continue
            # It may have been brought back from the removed regions
            regions = [tuple(r) for r, _ in page.removed_regions]
            region = max(regions, key=lambda r: overlap(r, rect), default=None)
            if region is None or overlap(region, rect) < SAME_SIGN_OVERLAP:
                continue
            match = restore_region(page, region, label, predict=predict)
            if match is None:
                continue

        if kind == "lyric":
            mark_as_lyric(page, match)
        elif kind == "ignore":
            ignore(match)
        else:
            set_label(match, label)
    page.carried_edits = []

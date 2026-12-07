"""
Fills in labels from the corrections memory without asking: a sign that looks
more like one of the user's corrections than like any known sign gets the label
of that correction, and one that looks like corrected lyric text is removed. If
the correction has the label the model gave anyway, as after "I'm sure", the
sign is made 100% sure instead.

Only what the model labelled is filled in. What the user set is left alone, and
so is what text removal removed. Filled-in labels are not corrections, so they
are never remembered: the memory would learn from its own mistakes.
"""

import numpy as np

import page_edits
from corrections_memory import LYRIC, CorrectionsMemory
from embeddings import normalize

# How much a sign must look like a correction. Tried by treating classes of a
# real page as unknown and correcting a few signs of them: no fill was wrong
# from here on, and a higher value only found fewer signs.
MIN_SIMILARITY = 0.65

# Without the known signs to compare with, only the corrected signs themselves
# (when a page is opened again) are safe to fill in.
MIN_SIMILARITY_WITHOUT_KNOWN = 0.95

# A sign the model was this sure of is kept anyway, so confirming it changes
# nothing: it is left as the model's (detection_viewer.HIGH_CONFIDENCE)
CONFIRMED_BELOW = 0.9


def refresh(pages, memory: CorrectionsMemory | None) -> int:
    """
    Makes the filled-in labels match the memory, undoing those that no longer
    apply; with None, undoes them all. Returns how many are filled in now.
    """
    count = 0
    for page in pages:
        undo_page(page)
        if memory is not None:
            count += fill_page(page, memory)
    return count


def undo_page(page):
    for match in page.matches:
        if match.memory_similarity is not None:
            match.label = match.predicted_label
            match.confidence = match.predicted_confidence
            match.memory_similarity = None

    for match in page.filled_lyrics:
        rect = page_edits.rect_of(match)
        # Not if the user has turned it back into a neume since
        if (rect, page_edits.REASON_MEMORY) in page.removed_regions:
            page_edits.put_back(page, match)
    page.filled_lyrics = []


def fill_page(page, memory: CorrectionsMemory) -> int:
    # The page may have been recognized with another model
    if not len(memory.memory) or page.embedding_version != memory.model_version:
        return 0

    matches = [
        m
        for m in page.matches
        if m.embedding is not None and not m.user_set and not m.user_ignored
    ]
    if not matches:
        return 0

    signs = normalize(np.stack([m.embedding for m in matches]))
    similarities = signs @ memory.memory.directions.T
    best_rows = similarities.argmax(axis=1)
    best = similarities.max(axis=1)

    threshold = MIN_SIMILARITY if len(memory.known) else MIN_SIMILARITY_WITHOUT_KNOWN
    # Few signs get this far, so few are compared with all the known ones
    candidates = np.flatnonzero(best >= threshold)
    if len(memory.known) and len(candidates):
        known = signs[candidates] @ memory.known.directions.T
        candidates = candidates[best[candidates] > known.max(axis=1)]

    count = 0
    for i in candidates:
        match, label = matches[i], memory.memory.labels[best_rows[i]]
        if label == match.predicted_label:
            # An "I'm sure": the label is right, but the model wasn't sure of
            # it, so the notes may have left it out
            if match.predicted_confidence < CONFIRMED_BELOW:
                match.confidence = 1.0
                match.memory_similarity = best[i].item()
                count += 1
            continue
        if label == LYRIC:
            page_edits.remove_as_lyric(page, match, page_edits.REASON_MEMORY)
            page.filled_lyrics.append(match)
        else:
            match.label = label
            match.confidence = 1.0
            match.memory_similarity = best[i].item()
        count += 1
    return count

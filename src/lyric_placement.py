"""
Puts the lyrics of a page with its notes, by where they stand:

- a syllable belongs to the note line whose baseline is the nearest above it,
  and there to one note: the syllables and the notes of a line are matched in
  their order, each syllable to the note it stands under;
- a large initial (archigramma) is the start of the first note's lyrics, but
  Neanes keeps it apart, as a drop cap before that note;
- the text above the first notes of a page is its title;
- a note over a melisma underscore, with no syllable of its own, continues the
  syllable before it.

Only the boxes are used, so this works before the lyrics are read too.
"""

from typing import NamedTuple

import lyrics
from text_removal import REASON_MELISMA

# What it costs to leave a syllable without a note, in oligon widths: farther
# than that from any note it isn't one of its syllables
UNPLACED_COST = 3.0

# In text heights: the letters of a word are at most 0.3 apart, words at least
# 0.6 (measured on a printed page)
WORD_GAP = 0.4

# How far below its baseline a lyric can be, in text heights, if the distance
# between the lines isn't known
MAX_LYRIC_DEPTH = 5


class Placement(NamedTuple):
    # Element index -> its syllable, a tuple of boxes
    syllables: dict
    # Element index -> the drop cap before it, one box
    drop_caps: dict
    # The boxes above the first notes, by line, each line from left to right
    title: list
    # Indexes of the notes that continue a melisma
    melisma: set
    # Syllables that are under no note
    unplaced: list


def place_lyrics(page, elements) -> Placement:
    """
    `elements` are the page's interpreted groups, in reading order. Uses
    `page.lyric_syllables`, which lyrics.update makes.
    """
    segmentation = page.segmentation
    lyrics.update(page)
    regions, syllables = page.lyric_syllables
    initials = set(lyrics.find_initials(page, regions))
    syllables = [s for s in syllables if not (len(s) == 1 and s[0] in initials)]
    melismas = [
        tuple(r) for r, reason in page.removed_regions if reason == REASON_MELISMA
    ]

    placement = Placement({}, {}, [], set(), [])
    if not elements or not segmentation or not segmentation.baselines:
        placement.title.extend(by_line(syllables))
        return placement

    baselines = segmentation.baselines
    top = min(box(e)[1] for e in elements)
    # Only text over the notes: not scan edges or a binding beside them
    x0 = min(box(e)[0] for e in elements)
    x1 = max(box(e)[0] + box(e)[2] for e in elements)
    above = [s for s in syllables if bottom(s) <= top or middle(s) < baselines[0]]
    in_title = [s for s in above if x0 < left(s) + span(s) and left(s) < x1]
    # Text removal finds a few words standing close as one syllable. A note has
    # one syllable, and the words of a title are written apart.
    height = segmentation.avg_text_height or 1
    placement.title.extend(
        by_line([word for s in in_title for word in split_words(s, height)])
    )

    syllables = [
        piece for s in syllables if s not in above for piece in split_words(s, height)
    ]

    notes_by_line = {}
    for index, element in enumerate(elements):
        if element_type(element) == "note":
            notes_by_line.setdefault(element.ocr_neume_group.line, []).append(index)

    # Text farther below the last line, such as a page number, is no lyric
    gap = segmentation.avg_baseline_gap or MAX_LYRIC_DEPTH * height
    under_line = {}
    for syllable in syllables:
        line = max(i for i, y in enumerate(baselines) if y <= middle(syllable))
        if middle(syllable) - baselines[line] > gap:
            placement.unplaced.append(syllable)
            continue
        under_line.setdefault(line, []).append(syllable)

    width = segmentation.oligon_width or 1
    for line, line_syllables in under_line.items():
        notes = notes_by_line.get(line, [])
        line_syllables.sort(key=lambda s: left(s))
        matched = match(line_syllables, [elements[i] for i in notes], width)
        for syllable, note in zip(line_syllables, matched):
            if note is None:
                placement.unplaced.append(syllable)
            else:
                placement.syllables[notes[note]] = syllable

    for line, notes in notes_by_line.items():
        for index in notes:
            if index in placement.syllables:
                continue
            x = center_x(base_box(elements[index]))
            if under_next_line(melismas, x, line, baselines):
                placement.melisma.add(index)

    for initial in sorted(initials):
        index = first_note_beside(initial, elements, baselines)
        if index is not None:
            placement.drop_caps[index] = initial
    return placement


def match(syllables, notes, width) -> list:
    """
    The note (an index into `notes`) of each syllable, or None. Both are in
    their order on the line, and a later syllable never gets an earlier note,
    so the order is kept even where a syllable is closer to another one's note.
    """
    n, m = len(syllables), len(notes)
    if not n:
        return []
    if not m:
        return [None] * n

    def cost(i, j):
        note = base_box(notes[j])
        syllable = syllables[i]
        # A long syllable starts under its note: compare its start, as wide as
        # the note, with the note
        anchor = left(syllable) + min(span(syllable), note[2]) / 2
        return abs(anchor - center_x(note)) / width

    # best[i][j]: the cost of the first i syllables with the first j notes
    inf = float("inf")
    best = [[inf] * (m + 1) for _ in range(n + 1)]
    step = [[None] * (m + 1) for _ in range(n + 1)]
    for j in range(m + 1):
        best[0][j] = 0
    for i in range(1, n + 1):
        for j in range(0, m + 1):
            options = [(best[i - 1][j] + UNPLACED_COST, "skip syllable")]
            if j:
                options.append((best[i][j - 1], "skip note"))
                options.append((best[i - 1][j - 1] + cost(i - 1, j - 1), "pair"))
            best[i][j], step[i][j] = min(options, key=lambda o: o[0])

    result = [None] * n
    i, j = n, m
    while i:
        kind = step[i][j]
        if kind == "pair":
            result[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif kind == "skip note":
            j -= 1
        else:
            i -= 1
    return result


def split_words(syllable, height) -> list[tuple]:
    """
    Splits a syllable where its letters are a word gap apart. Accents go with
    the nearest letter.
    """
    letters = sorted(r for r in syllable if r[3] >= lyrics.MIN_LETTER_HEIGHT * height)
    if not letters:
        return [syllable]
    words, end = [], None
    for letter in letters:
        if end is None or letter[0] - end >= WORD_GAP * height:
            words.append([])
        words[-1].append(letter)
        end = max(end or 0, letter[0] + letter[2])
    if len(words) == 1:
        return [syllable]
    for mark in syllable:
        if mark not in letters:
            nearest = min(words, key=lambda w: min(lyrics.distance(mark, r) for r in w))
            nearest.append(mark)
    return [tuple(sorted(w)) for w in words]


def first_note_beside(initial, elements, baselines):
    """The first note of the line the initial stands at, or below it."""
    x, y, w, h = initial
    for index, element in enumerate(elements):
        if element_type(element) != "note":
            continue
        base = baselines[element.ocr_neume_group.line]
        if base >= y and box(element)[0] >= x + w / 2:
            return index
    return None


def under_next_line(melismas, x, line, baselines) -> bool:
    """Whether an underscore under x is above the next note line."""
    limit = baselines[line + 1] if line + 1 < len(baselines) else float("inf")
    return any(
        r[0] <= x <= r[0] + r[2] and baselines[line] < r[1] < limit for r in melismas
    )


def by_line(syllables) -> list:
    """Syllables in lines, top to bottom, each from left to right."""
    lines = []
    for syllable in sorted(syllables, key=middle):
        if lines and lyrics.same_line(extent(lines[-1][-1]), extent(syllable)):
            lines[-1].append(syllable)
        else:
            lines.append([syllable])
    return [sorted(line, key=left) for line in lines]


# ---- boxes ------------------------------------------------------------------


def element_type(element) -> str:
    return element.to_dict()["type"]


def base_box(element):
    r = element.ocr_neume_group.base.bounding_rect
    return (r.x, r.y, r.w, r.h)


def box(element):
    """Around the base and support of a group."""
    group = element.ocr_neume_group
    rects = [m.bounding_rect for m in [group.base, *group.support]]
    x0 = min(r.x for r in rects)
    y0 = min(r.y for r in rects)
    x1 = max(r.x + r.w for r in rects)
    y1 = max(r.y + r.h for r in rects)
    return (x0, y0, x1 - x0, y1 - y0)


def extent(syllable):
    x0 = min(r[0] for r in syllable)
    y0 = min(r[1] for r in syllable)
    x1 = max(r[0] + r[2] for r in syllable)
    y1 = max(r[1] + r[3] for r in syllable)
    return (x0, y0, x1 - x0, y1 - y0)


def left(syllable):
    return extent(syllable)[0]


def span(syllable):
    return extent(syllable)[2]


def bottom(syllable):
    e = extent(syllable)
    return e[1] + e[3]


def middle(syllable):
    e = extent(syllable)
    return e[1] + e[3] / 2


def center_x(rect):
    return rect[0] + rect[2] / 2

import cv2
import numpy as np
import pymupdf
import yaml

import util
from analysis_models import Analysis, Circle, ContourMatch, PageAnalysis, Rect
from embeddings import has_embedding
from interpretation import interpret_page_analysis
from interpretation_options import InterpretationOptions
from model import transform
from page_mask import apply_page_mask
from segmentation import segment
from text_removal import remove_text


class PreprocessOptions:
    def __init__(self):
        self.deskew = True
        self.deskew_max_angle = 5
        self.deskew_initial_delta = 1
        self.despeckle = True
        self.despeckle_kernel_size = 3
        self.close = True
        self.close_kernel_size = 2
        # "otsu" (one global threshold) or "adaptive" (local threshold)
        self.binarization = "otsu"
        self.adaptive_block_size = 51
        self.adaptive_c = 15


def save_analysis(analysis, filepath="output.yaml"):
    with open(filepath, "w") as outfile:
        yaml.safe_dump(
            analysis.to_dict(), outfile, sort_keys=False, default_flow_style=False
        )


def write_analysis_to_stream(analysis):
    stream = yaml.safe_dump(
        analysis.to_dict(), sort_keys=False, default_flow_style=False
    )

    return stream


def process_pdf(
    filepath,
    page_range,
    model,
    metadata,
    preprocess_options=PreprocessOptions(),
    split_lr=False,
    interpretation_options=None,
    crop=None,
    masks=None,
):
    """
    `masks` optionally maps a zero-based page number to a hand-painted mask
    for that page (see page_mask).
    """
    analysis = Analysis()
    analysis.model_metadata = metadata

    page_index = 0

    for page_num, image in load_pdf_sources(filepath, page_range):
        pages = preprocess_source(
            image,
            page_num,
            preprocess_options,
            split_lr=split_lr,
            crop=crop,
            mask=(masks or {}).get(page_num),
            original_page_num=page_num + 1,
        )

        for page in pages:
            page.id = page_index
            page_index = page_index + 1
            recognize_page(page, model, metadata, interpretation_options)
            analysis.pages.append(page)

    return analysis


def process_image(
    image,
    model,
    metadata,
    preprocess_options=PreprocessOptions(),
    split_lr=False,
    interpretation_options=None,
    crop=None,
    mask=None,
):
    """`mask` is an optional hand-painted mask for the image (see page_mask)."""
    analysis = Analysis()
    analysis.model_metadata = metadata

    pages = preprocess_source(
        image, 0, preprocess_options, split_lr=split_lr, crop=crop, mask=mask
    )

    for i, page in enumerate(pages):
        page.id = i
        recognize_page(page, model, metadata, interpretation_options)
        analysis.pages.append(page)

    return analysis


def render_pdf_page(doc, page_num, dpi=300):
    """Renders a PDF page as a greyscale image (300 DPI for OCR quality)."""
    pix = doc.load_page(page_num).get_pixmap(dpi=dpi)

    # convert to numpy format so opencv can understand it
    image = np.frombuffer(pix.samples, dtype=np.uint8)
    image = image.reshape((pix.height, pix.width, pix.n))

    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def load_pdf_sources(filepath, page_range):
    """Yields (zero-based page number, greyscale image) for each page in range."""
    doc = pymupdf.open(filepath)

    for page_num in page_range:
        if page_num < 0 or page_num >= len(doc):
            print(f"Page {page_num} is out of range. Skipping.")
            continue
        yield page_num, render_pdf_page(doc, page_num)


def preprocess_source(
    image,
    source_index,
    preprocess_options,
    split_lr=False,
    crop=None,
    mask=None,
    original_page_num=None,
    deskew_angles=None,
):
    """
    Runs everything before recognition on one source page (a PDF page or an
    image): crop, masks, the two-page split, preprocessing, segmentation, text
    removal and contour extraction. Returns one PageAnalysis per page (two for
    a spread), without labels yet; see recognize_page.

    Each page records `source_index`, `source_shape` and `transform`, a 3x3
    matrix from source-image coordinates to preprocessed-page coordinates, so
    masks painted on either can be mapped onto the other.

    `deskew_angles` (one per resulting page) reuses angles found earlier
    instead of searching again, which is most of the preprocessing time.
    """
    image = apply_crop(image, crop)
    image, faint = apply_page_mask(image, mask)

    inner_pages, faint_masks, page_areas, offsets = split_pages(image, faint, split_lr)

    pages = []

    for i, img in enumerate(inner_pages):
        angle = None
        if deskew_angles is not None and i < len(deskew_angles):
            angle = deskew_angles[i]

        page = prepare_image(img, preprocess_options, faint_masks[i], angle)
        page.source_index = source_index
        page.source_shape = image.shape[:2]
        page.original_page_num = original_page_num

        # The inner page starts `offsets[i]` pixels into the source
        shift = np.array([[1, 0, -offsets[i]], [0, 1, 0], [0, 0, 1]], dtype=float)
        page.transform = page.transform @ shift

        if len(page_areas) > 0:
            page.page_area = page_areas[i]

        pages.append(page)

    return pages


def recognize_page(page, model, metadata, interpretation_options=None):
    """Classifies a preprocessed page's contours and interprets them as notes."""
    if interpretation_options is None:
        interpretation_options = InterpretationOptions()

    recognize_contours(page.matches, model, metadata.classes)
    page.embedding_version = str(metadata.model_version)
    interpret_page_analysis(page, interpretation_options)


def split_pages(image, faint, split_lr):
    """
    Returns ([images], [faint masks], [page areas], [x offsets]); a two-page
    spread is split into its left and right halves, along with its mask.
    """
    if not split_lr:
        return [image], [faint], [], [0]

    half = image.shape[1] // 2
    halves = [image[:, :half], image[:, half:]]
    if faint is None:
        faint_halves = [None, None]
    else:
        faint_halves = [faint[:, :half], faint[:, half:]]
    return halves, faint_halves, ["left", "right"], [0, half]


def apply_crop(image, crop):
    """
    Blanks out everything outside `crop`, given as fractions of the page
    (left, top, right, bottom), e.g. (0.05, 0.05, 0.95, 0.95). The image keeps
    its size, so coordinates in the analysis still refer to the whole page.
    """
    if crop is None:
        return image

    h, w = image.shape[:2]
    left, top, right, bottom = crop
    x0, x1 = int(round(left * w)), int(round(right * w))
    y0, y1 = int(round(top * h)), int(round(bottom * h))

    inside = image[y0:y1, x0:x1]
    if inside.size == 0:
        return image

    # Fill with the page's own paper tone, not pure white. Binarization picks
    # one global (Otsu) threshold, so a pure-white border on a photo with grey
    # paper would make the whole crop count as ink. Paper covers most of a
    # page, so the median of the crop is a good estimate of its tone.
    paper = np.median(inside)

    masked = np.full_like(image, paper)
    masked[y0:y1, x0:x1] = inside
    return masked


def preprocess_image(image, preprocess_options=PreprocessOptions(), faint=None):
    return preprocess_image_with_transform(image, preprocess_options, faint)[0]


def preprocess_image_with_transform(
    image, preprocess_options=PreprocessOptions(), faint=None, deskew_angle=None
):
    """
    Returns (binary page, transform, deskew angle). `transform` is a 3x3
    matrix from `image` coordinates to binary-page coordinates.

    `faint` is an optional 0/255 mask, the size of `image`, of areas where
    faint strokes should be kept (local thresholding on top of the global one).
    `deskew_angle` skips the search for the angle and uses this one.
    """
    h0, w0 = image.shape[:2]
    resized = util.downsize(image)

    sx = resized.shape[1] / w0
    sy = resized.shape[0] / h0
    transform = np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1]], dtype=float)

    if faint is not None:
        faint = cv2.resize(
            faint,
            (resized.shape[1], resized.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    angle = None

    if preprocess_options.deskew:
        if deskew_angle is None:
            angle, resized = util.deskew(
                resized,
                limit=preprocess_options.deskew_max_angle,
                delta=preprocess_options.deskew_initial_delta,
            )
        else:
            angle = deskew_angle
            resized = util.rotate_image(resized, angle)

        M = util.rotation_matrix(resized, angle)
        transform = np.vstack([M, [0, 0, 1]]) @ transform

        if faint is not None:
            # Rotate the mask exactly as the page was rotated
            h, w = faint.shape
            faint = cv2.warpAffine(faint, M, (w, h), flags=cv2.INTER_NEAREST)

    binary = util.to_binary(resized)

    if preprocess_options.binarization == "adaptive" or faint is not None:
        # Keep everything the global threshold finds (so thick strokes stay
        # solid) and add faint strokes that are only darker than their
        # surroundings, which the global threshold drops on photos.
        local = util.to_binary_adaptive(
            resized,
            block_size=preprocess_options.adaptive_block_size,
            c=preprocess_options.adaptive_c,
        )
        if preprocess_options.binarization != "adaptive":
            local = cv2.bitwise_and(local, faint)
        binary = cv2.bitwise_or(binary, local)

    if preprocess_options.despeckle:
        binary = cv2.medianBlur(binary, preprocess_options.despeckle_kernel_size)

    if preprocess_options.close:
        kernel = np.ones(
            (
                preprocess_options.close_kernel_size,
                preprocess_options.close_kernel_size,
            ),
            np.uint8,
        )
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    return binary, transform, angle


def prepare_image(image, preprocess_options, faint=None, deskew_angle=None):
    page = PageAnalysis()

    binary, page.transform, page.deskew_angle = preprocess_image_with_transform(
        image, preprocess_options, faint, deskew_angle
    )
    analyse_page(page, binary)
    return page


def analyse_page(page, binary):
    """
    Everything after preprocessing and before recognition, on a binary page
    (white ink): segmentation, text removal and the contours to recognize.
    """
    page.preprocessed_image = binary
    page.segmentation = segment(binary)
    page.image_with_text_removed = remove_text(
        binary, page.segmentation, removed=page.removed_regions
    )
    page.matches = prepare_matches_from_contours(
        page.image_with_text_removed,
        max_contour_width=page.segmentation.oligon_width * 1.5,
        max_contour_height=page.segmentation.oligon_width * 1.5,
    )
    assign_lines_to_matches(page.matches, page.segmentation.baselines)
    sort_matches(page.matches)

    for i, m in enumerate(page.matches):
        m.id = i


def prepare_matches_from_contours(
    image,
    target_size=224,
    min_contour_width=5,
    max_contour_width=120,
    min_contour_height=5,
    max_contour_height=120,
):
    contours = util.find_contours(image)

    contour_matches = []

    # calculate bounding rectangles and enclosing circles for the contours
    for c in contours:
        match = ContourMatch()

        # calculate bounding rectangles and enclosing circles for the contours
        rect = cv2.boundingRect(c)
        match.bounding_rect = Rect(rect)
        match.bounding_circle = Circle(cv2.minEnclosingCircle(c))

        x, y, w, h = rect

        # If the contour is big enough for us to care about, process it
        if (
            w >= min_contour_width
            and w <= max_contour_width
            and h >= min_contour_height
            and h <= max_contour_height
        ):
            match.test_image = make_test_image(image, rect, target_size)

        contour_matches.append(match)

    return contour_matches


def make_test_image(image, rect, target_size=224):
    """
    Crops `rect` (x, y, w, h) from a binary page and scales it, keeping its
    aspect ratio, into a black square of `target_size`: the model's input.
    Returns None if the region is empty.
    """
    x, y, w, h = rect
    if w <= 0 or h <= 0:
        return None

    roi = image[y : y + h, x : x + w]

    scale = target_size / max(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)

    if new_w <= 0 or new_h <= 0:
        return None

    resized = cv2.resize(roi, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    tH, tW = resized.shape
    dX = int(max(0, target_size - tW) / 2.0)
    dY = int(max(0, target_size - tH) / 2.0)
    # pad the image and force dimensions
    padded = cv2.copyMakeBorder(
        resized,
        top=dY,
        bottom=dY,
        left=dX,
        right=dX,
        borderType=cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )
    return cv2.resize(padded, (target_size, target_size), interpolation=cv2.INTER_CUBIC)


def assign_lines_to_matches(matches, baselines):
    if len(baselines) == 0:
        return

    for m in matches:
        m.line = -1

        # First look for a baseline that overlaps the contour
        for i, b in enumerate(baselines):
            # If the baseline is inside the bounding box, we've found the line number
            if m.bounding_rect.y <= b and b <= m.bounding_rect.y + m.bounding_rect.h:
                m.line = i
                break

        # If we assigned a line, move to the next contour
        if m.line != -1:
            continue

        # The neume is between two base lines.
        for i, b in enumerate(baselines):
            # The neume is either part of this baseline or the previous
            if m.bounding_circle.y <= b:
                if i == 0:
                    m.line = i
                    break

                bp = baselines[i - 1]

                # TODO if center is equidistant to each baseline, use entire bounding box
                # to break the tie
                if b - m.bounding_circle.y < m.bounding_circle.y - bp:
                    m.line = i
                    break
                else:
                    m.line = i - 1
                    break

        # If we assigned a line, move to the next contour
        if m.line != -1:
            continue

        # This neume must be part of the last baseline
        if m.bounding_circle.y > baselines[len(baselines) - 1]:
            m.line = len(baselines) - 1


def sort_matches(matches):
    matches.sort(key=lambda p: (p.line, p.bounding_rect.x))


def classify(test_image, model, classes):
    """Returns (label, confidence) for one model input from make_test_image."""
    return classify_and_embed(test_image, model, classes, False)[:2]


def classify_and_embed(test_image, model, classes, with_embedding=True):
    """Returns (label, confidence, embedding or None)."""
    img = cv2.cvtColor(test_image, cv2.COLOR_GRAY2RGB)

    img = transform(img)

    names = ["output", "embedding"] if with_embedding else ["output"]
    output = model.run(names, {"input": img.astype(np.float32)})

    probabilities = np.exp(output[0][0]) / np.sum(np.exp(output[0][0]))  # Softmax
    class_id = np.argmax(probabilities)

    embedding = output[1][0] if with_embedding else None
    return classes[class_id], probabilities[class_id].item(), embedding


def recognize_contours(matches, model, classes):
    with_embedding = has_embedding(model)

    for m in matches:
        if m.test_image is None or m.test_image.size == 0:
            continue

        m.label, m.confidence, m.embedding = classify_and_embed(
            m.test_image, model, classes, with_embedding
        )

        # What the model said, kept when the label is corrected by hand
        m.predicted_label = m.label
        m.predicted_confidence = m.confidence

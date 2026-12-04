"""
The page preview panel shown on the right side of the main window. It follows
the three steps of the main window:

1. Input: the pages as loaded, with the crop box.
2. Preprocessed: the binary pages, with the text removal (red) and baselines.
3. Results: the same pages with the recognized detections. Clicking a box or
   a removed region selects it, so it can be corrected (see page_edits).

Masks can be painted in every step (see page_mask): "faint strokes" areas get
local thresholding, "ignore" areas are erased before OCR. Masks are stored per
input page and mapped between the views with each page's transform, since
preprocessing scales and deskews. Painting on the results makes the main window
go back to step 2, since the page has to be recognized again.
"""

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QIcon,
    QImage,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QShortcut,
    QTransform,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsLineItem,
    QGraphicsPathItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

import page_edits
from analysis_models import ContourMatch, PageAnalysis
from lyrics import describe
from page_mask import MASK_FAINT, MASK_IGNORE, MASK_NONE

HIGH_CONFIDENCE = 0.9

# Kept detections are green (confident) or orange (kept, but less sure);
# detections that grouping drops for low confidence are magenta.
COLOR_HIGH = QColor(0, 160, 60)
COLOR_KEPT = QColor(230, 130, 0)
COLOR_IGNORED = QColor(200, 0, 170)
COLOR_USER = QColor(20, 90, 255)
COLOR_MEMORY = QColor(0, 150, 190)
COLOR_SELECTION = QColor(255, 200, 0)
COLOR_UNCLASSIFIED = QColor(140, 140, 140)
COLOR_REMOVED = QColor(230, 20, 20)
COLOR_REMOVED_FILL = QColor(230, 20, 20, 55)
COLOR_BASELINE = QColor(40, 110, 230, 140)
COLOR_TEXTLINE = QColor(0, 150, 150, 160)
COLOR_CROP = QColor(255, 150, 0)
COLOR_CROP_SHADE = QColor(0, 0, 0, 110)
COLOR_MASK_FAINT = QColor(30, 120, 255, 110)
COLOR_MASK_IGNORE = QColor(70, 70, 70, 190)

MASK_COLORS = {
    MASK_NONE: QColor(0, 0, 0, 0),
    MASK_FAINT: COLOR_MASK_FAINT,
    MASK_IGNORE: COLOR_MASK_IGNORE,
}

UNDO_LIMIT = 20

FULL_PAGE = (0.0, 0.0, 1.0, 1.0)

# The entries of the background list
BACKGROUND_PREPROCESSED = 0
BACKGROUND_TEXT_REMOVED = 1

VIEW_INPUT = 0
VIEW_PREPROCESSED = 1
VIEW_RESULTS = 2

VIEW_NAMES = {
    VIEW_INPUT: "1 · Input",
    VIEW_PREPROCESSED: "2 · Preprocessed",
    VIEW_RESULTS: "3 · Results",
}

# Choices for a selected item besides a neume label
CHOICE_LYRIC = "lyric"
CHOICE_IGNORE = "ignore"


def page_title(page: PageAnalysis, index: int) -> str:
    title = (
        f"Page {page.original_page_num}"
        if page.original_page_num is not None
        else f"Image {index + 1}"
    )
    if page.page_area is not None:
        title += f" ({page.page_area})"
    return title


def to_pixmap(grey: np.ndarray, invert=True) -> QPixmap:
    """
    Converts a greyscale page into a pixmap. By default the image is inverted,
    since binary pages in the pipeline are white ink on black.
    """
    data = np.ascontiguousarray(255 - grey if invert else grey, dtype=np.uint8)
    h, w = data.shape
    image = QImage(data.data, w, h, data.strides[0], QImage.Format_Grayscale8)
    # copy() so the QImage owns its buffer once `data` goes out of scope
    return QPixmap.fromImage(image.copy())


def mask_to_qimage(mask: np.ndarray) -> QImage:
    """Colors a page mask for display (transparent where nothing is masked)."""
    lut = np.zeros((256, 4), dtype=np.uint8)
    for value, color in MASK_COLORS.items():
        a = color.alpha()
        # premultiplied RGBA
        lut[value] = (
            color.red() * a // 255,
            color.green() * a // 255,
            color.blue() * a // 255,
            a,
        )
    rgba = np.ascontiguousarray(lut[mask])
    h, w = mask.shape
    image = QImage(rgba.data, w, h, w * 4, QImage.Format_RGBA8888_Premultiplied)
    # Painting is fastest on ARGB32_Premultiplied; converting also copies
    return image.convertToFormat(QImage.Format_ARGB32_Premultiplied)


class MaskItem(QGraphicsItem):
    """Draws a page mask overlay; repaints only the exposed part."""

    def __init__(self, image: QImage):
        super().__init__()
        self.image = image
        self.setFlag(QGraphicsItem.ItemUsesExtendedStyleOption)
        self.setAcceptedMouseButtons(Qt.NoButton)
        self.setZValue(5)

    def boundingRect(self):
        return QRectF(self.image.rect())

    def paint(self, painter, option, widget=None):
        r = option.exposedRect
        painter.drawImage(r, self.image, r)


def color_icon(color: QColor) -> QIcon:
    pixmap = QPixmap(16, 16)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    # Leaves a gap before the text
    painter.fillRect(0, 2, 12, 12, QColor(color.red(), color.green(), color.blue()))
    painter.end()
    return QIcon(pixmap)


def clamp(value, low, high):
    return max(low, min(value, high))


class ZoomableView(QGraphicsView):
    def __init__(self, scene):
        super().__init__(scene)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setRenderHint(QPainter.Antialiasing)
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setBackgroundBrush(QBrush(QColor(60, 60, 60)))
        # Keep the page fitted while the panel resizes, until the user zooms
        self.auto_fit = True
        self.on_zoom = None
        # on_mouse(kind, scene_pos, button) -> True if it handled the event;
        # kind is "press", "move" or "release". Used for the mask brush.
        self.on_mouse = None
        self.viewport().setMouseTracking(True)

    def _mouse(self, kind, event):
        if self.on_mouse is None:
            return False
        pos = self.mapToScene(event.position().toPoint())
        return self.on_mouse(kind, pos, event.button())

    def mousePressEvent(self, event):
        if self._mouse("press", event):
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._mouse("move", event):
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._mouse("release", event):
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def leaveEvent(self, event):
        if self.on_mouse is not None:
            self.on_mouse("leave", None, Qt.NoButton)
        super().leaveEvent(event)

    def wheelEvent(self, event):
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self.scale(factor, factor)
        self.auto_fit = False
        self._zoomed()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.auto_fit:
            self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)
            self._zoomed()

    def fit(self):
        self.auto_fit = True
        self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)
        self._zoomed()

    def _zoomed(self):
        if self.on_zoom is not None:
            self.on_zoom()


class CropItem(QGraphicsRectItem):
    """
    A rectangle that can be resized by dragging its edges or corners, and moved
    by dragging its inside. While zoomed in, dragging the inside pans the page
    instead. It always stays within `bounds`.
    """

    HANDLE_PX = 8  # grab distance from an edge, in screen pixels
    HANDLE_SIZE_PX = 9  # the drawn squares
    MIN_SIZE = 20  # in scene (image) pixels

    def __init__(self, rect: QRectF, bounds: QRectF, on_change):
        super().__init__(rect)
        self.bounds = bounds
        self.on_change = on_change
        self._drag = None
        self._margin = 1.0

        pen = QPen(COLOR_CROP, 2)
        pen.setCosmetic(True)
        self.setPen(pen)
        self.setAcceptHoverEvents(True)
        self.setZValue(10)

    def refresh_margin(self):
        views = self.scene().views() if self.scene() else []
        scale = views[0].transform().m11() if views else 1.0
        self.prepareGeometryChange()
        self._margin = self.HANDLE_PX / (scale or 1.0)

    def boundingRect(self):
        m = self._margin
        return self.rect().adjusted(-m, -m, m, m)

    def shape(self):
        path = QPainterPath()
        path.addRect(self.boundingRect())
        return path

    def paint(self, painter, option, widget=None):
        super().paint(painter, option, widget)
        size = self._margin * self.HANDLE_SIZE_PX / self.HANDLE_PX
        r = self.rect()
        for x in (r.left(), r.center().x(), r.right()):
            for y in (r.top(), r.center().y(), r.bottom()):
                if QPointF(x, y) != r.center():
                    painter.fillRect(
                        QRectF(x - size / 2, y - size / 2, size, size), COLOR_CROP
                    )

    def _can_pan(self):
        return any(
            bar.maximum() > bar.minimum()
            for view in self.scene().views()
            for bar in (view.horizontalScrollBar(), view.verticalScrollBar())
        )

    def _edges(self, pos):
        r, m = self.rect(), self._margin
        return (
            abs(pos.x() - r.left()) <= m,
            abs(pos.y() - r.top()) <= m,
            abs(pos.x() - r.right()) <= m,
            abs(pos.y() - r.bottom()) <= m,
        )

    def hoverMoveEvent(self, event):
        left, top, right, bottom = self._edges(event.pos())
        if (left and top) or (right and bottom):
            cursor = Qt.SizeFDiagCursor
        elif (right and top) or (left and bottom):
            cursor = Qt.SizeBDiagCursor
        elif left or right:
            cursor = Qt.SizeHorCursor
        elif top or bottom:
            cursor = Qt.SizeVerCursor
        elif self._can_pan():
            cursor = Qt.OpenHandCursor
        elif self.rect() != self.bounds:
            cursor = Qt.SizeAllCursor
        else:
            cursor = Qt.ArrowCursor  # the whole page, nowhere to move
        self.setCursor(cursor)
        self.setToolTip(
            "Everything outside this box is ignored by the OCR."
            if left or top or right or bottom
            else ""
        )
        super().hoverMoveEvent(event)

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            event.ignore()
            return
        edges = self._edges(event.pos())
        if not any(edges) and self._can_pan():
            event.ignore()  # the view pans
            return
        self._drag = (edges, event.scenePos(), QRectF(self.rect()))
        event.accept()

    def mouseMoveEvent(self, event):
        if self._drag is None:
            return

        (left, top, right, bottom), start, r0 = self._drag
        dx = event.scenePos().x() - start.x()
        dy = event.scenePos().y() - start.y()
        b, size = self.bounds, self.MIN_SIZE
        r = QRectF(r0)

        if not (left or top or right or bottom):
            # Move the whole rectangle, keeping it inside the page
            r.moveLeft(clamp(r0.left() + dx, b.left(), b.right() - r0.width()))
            r.moveTop(clamp(r0.top() + dy, b.top(), b.bottom() - r0.height()))
        else:
            if left:
                r.setLeft(clamp(r0.left() + dx, b.left(), r0.right() - size))
            if right:
                r.setRight(clamp(r0.right() + dx, r0.left() + size, b.right()))
            if top:
                r.setTop(clamp(r0.top() + dy, b.top(), r0.bottom() - size))
            if bottom:
                r.setBottom(clamp(r0.bottom() + dy, r0.top() + size, b.bottom()))

        self.prepareGeometryChange()
        self.setRect(r)
        self.on_change(r)

    def mouseReleaseEvent(self, event):
        self._drag = None
        event.accept()


class Selection:
    """
    What is selected on the results view: a detection (`match`) or a removed
    region (`rect` and the `reasons` it was removed for).
    """

    def __init__(self, page, match=None, rect=None, reasons=None):
        self.page = page
        self.match = match
        self.rect = rect
        self.reasons = reasons or []
        # The model's (label, confidence) for a removed region, if computed
        self.prediction = None

    @property
    def is_region(self):
        return self.match is None

    def bounds(self) -> tuple:
        if self.match is not None:
            r = self.match.bounding_rect
            return (r.x, r.y, r.w, r.h)
        return self.rect


def dropped_by_text_removal(sel: Selection) -> bool:
    """False if the user, or autofill, marked the region as text."""
    return not {page_edits.REASON_USER, page_edits.REASON_MEMORY} & set(sel.reasons)


class DetectionViewer(QWidget):
    def __init__(self):
        super().__init__()

        # Step 1, input
        self.source_titles: list[str] = []
        self.source_loader = None
        self._source_cache = (None, None)  # (index, image)

        # Steps 2 and 3, preprocessed and recognized pages
        self.pages: list[PageAnalysis] = []
        self.min_confidence = 0.0
        self.results_crop = None

        # Crop, as fractions of the page: (left, top, right, bottom)
        self.crop_fractions = FULL_PAGE
        self.crop_item = None
        self.crop_shade = None

        # Hand-painted masks per input page index. A mask may be at the
        # preview's resolution or the OCR's; `_mask_map` maps its pixels to
        # the scene of the current view, so it can be painted on either view.
        self.masks: dict[int, np.ndarray] = {}
        self.mask_item = None
        self.brush_cursor = None
        self._mask_index = None
        self._mask_new_shape = None  # shape for a new mask on this view
        self._mask_map = None  # 3x3, mask pixels -> scene
        self._stroke = None  # (last scene point, mask value) while painting
        self._undo: list[tuple[int, np.ndarray | None]] = []

        # Results: selection and editing
        self.selection: Selection | None = None
        self.predict = None  # predict(test_image) -> (label, confidence)
        self._press = None  # scene point of a left press, to tell a click

        # Callbacks for the main window
        self.on_masks_changed = None  # (source index, view mode)
        self.on_selection_changed = None  # (Selection or None)
        self.on_edited = None  # ()
        # A sign was given a label by hand, CHOICE_LYRIC and CHOICE_IGNORE
        # included: (page, match, choice, whether text removal had dropped it)
        self.on_corrected = None

        self.view_mode = None
        self._page_index = {VIEW_INPUT: 0, VIEW_PREPROCESSED: 0, VIEW_RESULTS: 0}

        self.lblView = QLabel()
        self.lblView.setStyleSheet("font-weight: bold")

        self.cmbPage = QComboBox()
        self.cmbPage.setMinimumContentsLength(14)
        self.cmbPage.currentIndexChanged.connect(self._on_page_changed)

        self.cmbBackground = QComboBox()
        self.cmbBackground.addItems(["Preprocessed", "Text removed"])
        self.cmbBackground.setToolTip(
            "Preprocessed: the page after crop/masks/deskew/despeckle/close.\n"
            "Text removed: what the neume detector actually sees."
        )
        self.cmbBackground.currentIndexChanged.connect(self._on_regions_toggled)

        self.chkBoxes = QCheckBox("Show boxes")
        self.chkBoxes.setToolTip(
            "Boxes around the neumes, and in red around what text removal took\n"
            "out before recognition. Hover a red box to see which rule did it.\n"
            'The red boxes are hidden while "Text removed" is shown.'
        )
        self.chkLabels = QCheckBox("Labels")
        self.chkLines = QCheckBox("Baselines")
        self.chkUnclassified = QCheckBox("Unclassified")
        self.chkUnclassified.setToolTip(
            "Contours that were too small or too large to send to the model"
        )
        self.checkboxes = (
            self.chkBoxes,
            self.chkLabels,
            self.chkLines,
            self.chkUnclassified,
        )
        for chk in (self.chkBoxes, self.chkLabels, self.chkLines):
            chk.setChecked(True)
        for chk in (self.chkLabels, self.chkLines, self.chkUnclassified):
            chk.toggled.connect(lambda *_: self.render_page())
        self.chkBoxes.toggled.connect(self._on_regions_toggled)

        self.lblBrush = QLabel("Mask brush:")
        self.btnFaint = self._make_brush_button(
            "Faint strokes",
            "Paint over thin or faint strokes, and glyphs that break apart,\n"
            "to keep them: the area is also thresholded locally.",
            COLOR_MASK_FAINT,
        )
        self.btnIgnore = self._make_brush_button(
            "Ignore",
            "Paint over stains and artifacts to erase them before OCR.",
            COLOR_MASK_IGNORE,
        )
        self.btnErase = self._make_brush_button(
            "Erase",
            "Remove what you painted. With the other brushes, the right\n"
            "mouse button does the same.",
        )
        self.brush_values = {
            self.btnFaint: MASK_FAINT,
            self.btnIgnore: MASK_IGNORE,
            self.btnErase: MASK_NONE,
        }
        for button in self.brush_values:
            button.toggled.connect(self._on_brush_changed)
            button.clicked.connect(self._release_other_brushes)
        QShortcut(QKeySequence(Qt.Key_Escape), self, activated=self.put_brush_away)
        self.spnBrush = QSpinBox()
        self.spnBrush.setRange(4, 400)
        self.spnBrush.setValue(40)
        self.spnBrush.setSuffix(" px")
        self.spnBrush.setToolTip("Brush diameter, in screen pixels")
        self.spnBrush.valueChanged.connect(lambda *_: self._update_brush_cursor())
        self.btnUndoMask = QPushButton("Undo")
        self.btnUndoMask.setToolTip("Undo the last brush stroke (Ctrl+Z)")
        self.btnUndoMask.clicked.connect(self.undo_mask)
        self.undo_shortcut = QShortcut(
            QKeySequence.Undo, self, activated=self.undo_mask
        )
        self.btnClearMask = QPushButton("Clear Page")
        self.btnClearMask.setToolTip("Remove the mask from this page")
        self.btnClearMask.clicked.connect(self.clear_page_mask)
        self.lblMaskInfo = QLabel()

        self.btnFit = QPushButton("Fit")
        self.btnFit.clicked.connect(lambda: self.view.fit())

        self.lblLegend = QLabel()
        self.lblStatus = QLabel()

        toolbar = QHBoxLayout()
        toolbar.addWidget(self.lblView)
        toolbar.addWidget(self.cmbPage)
        toolbar.addWidget(self.cmbBackground)
        for chk in self.checkboxes:
            toolbar.addWidget(chk)
        toolbar.addStretch()
        toolbar.addWidget(self.btnFit)

        self.maskbar = QWidget()
        maskbar = QHBoxLayout(self.maskbar)
        maskbar.setContentsMargins(0, 0, 0, 0)
        maskbar.addWidget(self.lblBrush)
        for button in self.brush_values:
            maskbar.addWidget(button)
        maskbar.addWidget(self.spnBrush)
        maskbar.addWidget(self.btnUndoMask)
        maskbar.addWidget(self.btnClearMask)
        maskbar.addWidget(self.lblMaskInfo)
        maskbar.addStretch()

        footer = QHBoxLayout()
        footer.addWidget(self.lblLegend)
        footer.addStretch()
        footer.addWidget(self.lblStatus)

        self.scene = QGraphicsScene()
        self.view = ZoomableView(self.scene)
        self.view.on_zoom = self._on_zoom
        self.view.on_mouse = self._on_view_mouse

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(toolbar)
        layout.addWidget(self.maskbar)
        layout.addWidget(self.view)
        layout.addLayout(footer)

        self.clear()

    @staticmethod
    def _make_brush_button(text, tooltip, color=None) -> QPushButton:
        button = QPushButton(text)
        button.setCheckable(True)
        button.setToolTip(
            f"{tooltip}\n\nClick again, or press Esc, to put the brush away."
        )
        if color is not None:
            button.setIcon(color_icon(color))
        return button

    # ---- public API ----------------------------------------------------

    def clear(self, message="Select an input file to preview it here."):
        self.source_titles = []
        self.source_loader = None
        self._source_cache = (None, None)
        self.masks = {}
        self._undo = []
        self.pages = []
        self.view_mode = None
        self._set_selection(None)
        self._clear_scene()
        self._set_page_items([])
        self._update_controls()
        self.lblStatus.setText(message)

    def show_source(self, titles: list[str], loader, initial_index: int = 0):
        """
        Loads new input. `loader(index)` must return a greyscale image (dark
        ink on a light background) for the page at `index`. Any previous
        crop, masks and results are discarded.
        """
        self.crop_fractions = FULL_PAGE
        self.source_titles = titles
        self.source_loader = loader
        self._source_cache = (None, None)
        self.masks = {}
        self._undo = []
        self.pages = []
        self._page_index = {
            VIEW_INPUT: initial_index,
            VIEW_PREPROCESSED: 0,
            VIEW_RESULTS: 0,
        }
        self.set_view(VIEW_INPUT)

    def show_pages(self, pages: list[PageAnalysis], mode, crop=None, stay=False):
        """
        Shows preprocessed pages (VIEW_PREPROCESSED) or recognized ones
        (VIEW_RESULTS). `crop` is the crop the pages were made with. `stay`
        keeps the page and zoom of the other of these two views.
        """
        same_pages = [id(p) for p in pages] == [id(p) for p in self.pages]
        self.pages = list(pages)
        self.results_crop = crop
        if not same_pages:
            self._set_selection(None)
        self.set_view(mode, stay)

    def replace_pages(self, source_index: int, new_pages: list[PageAnalysis]):
        """
        Swaps in freshly reprocessed pages for one input page, keeping the
        zoom and the page shown.
        """
        old = [i for i, p in enumerate(self.pages) if p.source_index == source_index]
        if not old:
            return
        if self.selection is not None and self.selection.page in [
            self.pages[i] for i in old
        ]:
            self._set_selection(None)
        first = old[0]
        self.pages[first : old[-1] + 1] = new_pages
        if self.view_mode in (VIEW_PREPROCESSED, VIEW_RESULTS):
            self.render_page()

    def set_view(self, mode, stay=False):
        if stay:
            self._page_index[mode] = max(self.cmbPage.currentIndex(), 0)
        self.view_mode = mode
        self.lblView.setText(VIEW_NAMES.get(mode, ""))

        if mode == VIEW_INPUT:
            titles = self.source_titles
        else:
            titles = [page_title(p, i) for i, p in enumerate(self.pages)]
        self._set_page_items(titles, self._page_index[mode])
        if mode != VIEW_RESULTS:
            self._set_selection(None)
        self._update_controls()
        self.render_page(fit=not stay)

    def set_min_confidence(self, min_confidence: float):
        """
        Redraws the results as if grouping had used `min_confidence`, without
        rerunning the OCR. The zoom and scroll position are kept.
        """
        if min_confidence == self.min_confidence:
            return
        self.min_confidence = min_confidence
        if self.view_mode == VIEW_RESULTS and self.pages:
            self.render_page()
            self._notify_selection()

    def select_source_page(self, index: int):
        self._page_index[VIEW_INPUT] = index
        if self.view_mode == VIEW_INPUT and 0 <= index < self.cmbPage.count():
            self.cmbPage.setCurrentIndex(index)

    def crop(self):
        """
        The crop as fractions (left, top, right, bottom), or None if the box is
        around the whole page.
        """
        return None if self.crop_fractions == FULL_PAGE else self.crop_fractions

    def page_masks(self) -> dict:
        """
        The painted masks that are not empty, by input page index. They can be
        at any resolution; page_mask.fit_mask scales them to the OCR image.
        """
        return {i: m.copy() for i, m in self.masks.items() if m.any()}

    def page_mask(self, index: int):
        mask = self.masks.get(index)
        return mask.copy() if mask is not None and mask.any() else None

    def _masked_pages(self) -> list[int]:
        return sorted(i for i, m in self.masks.items() if m.any())

    def undo_mask(self):
        if not self._undo or self._stroke is not None:
            return
        index, previous = self._undo.pop()
        if previous is None:
            self.masks.pop(index, None)
        else:
            self.masks[index] = previous
        if self._mask_index == index:
            self._refresh_mask_item()
        self._update_mask_info()
        self._masks_changed(index)

    def clear_page_mask(self):
        index = self._mask_index
        if index is None or index not in self.masks:
            return
        self._undo.append((index, self.masks.pop(index)))
        del self._undo[:-UNDO_LIMIT]
        self._refresh_mask_item()
        self._update_mask_info()
        self._masks_changed(index)

    def _masks_changed(self, index):
        if self.on_masks_changed is not None:
            self.on_masks_changed(index, self.view_mode)

    # ---- editing (results) ---------------------------------------------

    def apply_choice(self, choice: str):
        """
        Changes the selected item: CHOICE_LYRIC removes it as lyric text,
        CHOICE_IGNORE keeps it out of the notes, anything else is a label.
        """
        sel = self.selection
        if sel is None:
            return
        page = sel.page

        if sel.is_region:
            if choice in (CHOICE_LYRIC, CHOICE_IGNORE):
                if choice == CHOICE_IGNORE:
                    match = page_edits.restore_region(
                        page, sel.rect, sel.prediction[0] if sel.prediction else None
                    )
                    if match is None:
                        return
                    page_edits.ignore(match)
                    self._corrected(page, match, choice)
                    new = Selection(page, match=match)
                else:
                    return  # already removed
            else:
                match = page_edits.restore_region(
                    page, sel.rect, choice, predict=self.predict
                )
                if match is None:
                    return
                self._corrected(page, match, choice, dropped_by_text_removal(sel))
                new = Selection(page, match=match)
        else:
            match = sel.match
            self._corrected(page, match, choice)
            if choice == CHOICE_LYRIC:
                rect = page_edits.mark_as_lyric(page, match)
                new = Selection(page, rect=rect, reasons=[page_edits.REASON_USER])
                if match.predicted_label is not None:
                    new.prediction = (match.predicted_label, match.predicted_confidence)
            elif choice == CHOICE_IGNORE:
                page_edits.ignore(match)
                new = sel
            else:
                page_edits.set_label(match, choice)
                new = sel

        self._after_edit(new)

    def confirm_selection(self):
        """'I'm sure': accept the model's label for the selection at 100%."""
        sel = self.selection
        if sel is None:
            return
        if sel.is_region:
            match = page_edits.restore_region(
                sel.page,
                sel.rect,
                sel.prediction[0] if sel.prediction else None,
                predict=self.predict,
            )
            if match is None:
                return
            self._corrected(sel.page, match, match.label, dropped_by_text_removal(sel))
            self._after_edit(Selection(sel.page, match=match))
        else:
            page_edits.confirm(sel.match)
            if sel.match.label is not None:
                self._corrected(sel.page, sel.match, sel.match.label)
            self._after_edit(sel)

    def needs_confirmation(self, sel: Selection | None = None) -> bool:
        """True if 'I'm sure' would change something: low confidence or removed."""
        sel = sel or self.selection
        if sel is None:
            return False
        if sel.is_region:
            return sel.prediction is not None
        m = sel.match
        if m.user_ignored:
            return m.predicted_label is not None
        if m.memory_similarity is not None:
            return True
        return m.label is not None and m.confidence < 1.0 and self.is_ignored(m)

    def _corrected(self, page, match, choice, restored=False):
        if self.on_corrected is not None:
            self.on_corrected(page, match, choice, restored)

    def _after_edit(self, new_selection):
        self.selection = new_selection
        self.render_page()
        self._notify_selection()
        if self.on_edited is not None:
            self.on_edited()

    def _set_selection(self, sel):
        self.selection = sel
        self._notify_selection()

    def matches_changed(self):
        """Redraws after labels were changed from outside, e.g. by autofill."""
        sel = self.selection
        if sel is not None:
            if sel.is_region:
                found = tuple(sel.rect) in self.group_removed_regions(sel.page)
            else:
                found = any(m is sel.match for m in sel.page.matches)
            if not found:
                self.selection = None
        if self.view_mode == VIEW_RESULTS and self.pages:
            self.render_page()
        self._notify_selection()

    def lyrics_changed(self):
        """Redraws after the text in the removed regions was read."""
        if self.view_mode == VIEW_RESULTS and self.pages and self._stroke is None:
            status = self.lblStatus.text()
            self.render_page()
            self.lblStatus.setText(status)
            self._notify_selection()

    def _notify_selection(self):
        if self.on_selection_changed is not None:
            self.on_selection_changed(self.selection)

    def _select_at(self, pos: QPointF):
        """Selects the smallest detection or removed region under `pos`."""
        if not self.pages or self.view_mode != VIEW_RESULTS:
            return
        page = self._current_page()
        x, y = pos.x(), pos.y()
        slack = 3 / (self.view.transform().m11() or 1.0)  # 3 screen px

        def contains(rect):
            rx, ry, rw, rh = rect
            return (
                rx - slack <= x <= rx + rw + slack
                and ry - slack <= y <= ry + rh + slack
            )

        candidates = []
        for m in page.matches:
            if not self._match_visible(m):
                continue
            r = m.bounding_rect
            if contains((r.x, r.y, r.w, r.h)):
                candidates.append((r.w * r.h, Selection(page, match=m)))
        if self._regions_shown():
            for rect, reasons in self.group_removed_regions(page).items():
                if contains(rect):
                    candidates.append(
                        (rect[2] * rect[3], Selection(page, rect=rect, reasons=reasons))
                    )

        if not candidates:
            self._set_selection(None)
            self.render_page()
            return

        candidates.sort(key=lambda c: c[0])
        sel = candidates[0][1]
        if sel.is_region:
            sel.prediction = page_edits.predict_region(page, sel.rect, self.predict)
        self.selection = sel
        self.render_page()
        self._notify_selection()

    def _regions_shown(self) -> bool:
        """Whether what text removal took out has boxes, and can be clicked."""
        return (
            self.chkBoxes.isChecked()
            and self.cmbBackground.currentIndex() != BACKGROUND_TEXT_REMOVED
        )

    def _on_regions_toggled(self, *_):
        if (
            self.selection is not None
            and self.selection.is_region
            and not self._regions_shown()
        ):
            self._set_selection(None)
        self.render_page()

    # ---- page and control state ----------------------------------------

    def _current_page(self) -> PageAnalysis:
        return self.pages[clamp(self.cmbPage.currentIndex(), 0, len(self.pages) - 1)]

    def _on_page_changed(self, index):
        if self.view_mode is not None:
            self._page_index[self.view_mode] = max(index, 0)
        self._set_selection(None)
        self.render_page(fit=True)

    def _set_page_items(self, titles, index=0):
        self.cmbPage.blockSignals(True)
        self.cmbPage.clear()
        self.cmbPage.addItems(titles)
        if titles:
            self.cmbPage.setCurrentIndex(clamp(index, 0, len(titles) - 1))
        self.cmbPage.blockSignals(False)

    def _update_controls(self):
        mode = self.view_mode
        processed = mode in (VIEW_PREPROCESSED, VIEW_RESULTS)
        results = mode == VIEW_RESULTS
        self.cmbPage.setEnabled(self.cmbPage.count() > 0)
        self.cmbBackground.setEnabled(processed)
        for chk in (self.chkBoxes, self.chkLines):
            chk.setEnabled(processed)
        for chk in (self.chkLabels, self.chkUnclassified):
            chk.setEnabled(results)
        self.lblLegend.setVisible(processed)
        self.btnFit.setEnabled(mode is not None)
        self.maskbar.setVisible(mode is not None)
        # On the results, Ctrl+Z would look like it undoes a correction
        self.undo_shortcut.setEnabled(not results)
        self._on_brush_changed()

    # ---- rendering -----------------------------------------------------

    def _clear_scene(self):
        self.crop_item = None
        self.crop_shade = None
        self.mask_item = None
        self.brush_cursor = None
        self._mask_index = None
        self._mask_map = None
        self._stroke = None
        self.scene.clear()

    def _on_zoom(self):
        if self.crop_item is not None:
            self.crop_item.refresh_margin()
        self._update_brush_cursor()

    def render_page(self, fit=False):
        self._clear_scene()

        if self.view_mode == VIEW_INPUT:
            self.render_source_page()
        elif self.view_mode == VIEW_PREPROCESSED and self.pages:
            self.render_preprocessed_page()
        elif self.view_mode == VIEW_RESULTS and self.pages:
            self.render_analysis_page()

        if fit:
            self.view.fit()
        else:
            self._on_zoom()

    def _load_source(self, index):
        cached_index, cached_image = self._source_cache
        if cached_index != index:
            cached_image = self.source_loader(index)
            self._source_cache = (index, cached_image)
        return cached_image

    def render_source_page(self):
        index = max(self.cmbPage.currentIndex(), 0)
        try:
            image = self._load_source(index)
        except Exception as e:
            self.lblStatus.setText(f"Could not load page: {e}")
            return

        if image is None:
            self.lblStatus.setText("Could not load the image.")
            return

        pixmap = to_pixmap(image, invert=False)
        self.scene.addPixmap(pixmap)
        bounds = QRectF(pixmap.rect())
        self.scene.setSceneRect(bounds)

        # Masks map onto the preview by scaling (they may be at OCR size)
        self._setup_mask(index, image.shape[:2], scene_from_source=None)

        self._add_crop_item(bounds)
        self._update_mask_info()

    def _draw_page_background(self, page: PageAnalysis):
        background = (
            page.image_with_text_removed
            if self.cmbBackground.currentIndex() == BACKGROUND_TEXT_REMOVED
            and page.image_with_text_removed is not None
            else page.preprocessed_image
        )
        pixmap = to_pixmap(background)
        self.scene.addPixmap(pixmap)
        self.scene.setSceneRect(QRectF(pixmap.rect()))
        return pixmap

    def render_preprocessed_page(self):
        page = self._current_page()
        pixmap = self._draw_page_background(page)

        if self.chkLines.isChecked() and page.segmentation is not None:
            self.draw_lines(page, pixmap.width())

        removed = self.group_removed_regions(page)
        if self._regions_shown():
            self.draw_removed(removed)

        self._setup_page_mask(page)

        self.lblLegend.setText(
            f'<span style="color:{COLOR_MASK_FAINT.name()}">■</span> faint strokes '
            f'<span style="color:{COLOR_MASK_IGNORE.name()}">■</span> ignore '
            f'<span style="color:{COLOR_REMOVED.name()}">■</span> removed as text '
            f'<span style="color:{COLOR_BASELINE.name()}">—</span> baseline '
            f'<span style="color:{COLOR_TEXTLINE.name()}">—</span> text line'
        )
        self.lblStatus.setText(
            f"{len(page.matches)} shapes found, {len(removed)} removed as text. "
            "Paint masks to fix the page, then press Run OCR."
        )
        self._update_mask_info()

    def render_analysis_page(self):
        page = self._current_page()
        pixmap = self._draw_page_background(page)

        # Outline the crop used for this run. Skipped for two-page spreads,
        # where the crop was applied to the whole spread, not to this half.
        if self.results_crop is not None and page.page_area is None:
            left, top, right, bottom = self.results_crop
            w, h = pixmap.width(), pixmap.height()
            pen = QPen(COLOR_CROP, 1.5, Qt.DashLine)
            pen.setCosmetic(True)
            self.scene.addRect(
                QRectF(left * w, top * h, (right - left) * w, (bottom - top) * h),
                pen,
            )

        if self.chkLines.isChecked() and page.segmentation is not None:
            self.draw_lines(page, pixmap.width())

        removed = self.group_removed_regions(page)
        if self._regions_shown():
            self.draw_removed(removed, page.lyrics)
        if (
            self.chkLabels.isChecked()
            and self.cmbBackground.currentIndex() != BACKGROUND_TEXT_REMOVED
        ):
            for (x, y, _, _), reading in page.lyrics.items():
                self.draw_caption(
                    x, y, f"{reading.text} {reading.confidence:.0%}", COLOR_REMOVED
                )

        shown = 0
        ignored = 0
        for m in page.matches:
            if not self._match_visible(m):
                continue
            self.draw_match(m)
            if m.label is not None:
                shown += 1
                if self.is_ignored(m):
                    ignored += 1

        if self.selection is not None and self.selection.page is page:
            self.draw_selection(self.selection)

        self._setup_page_mask(page)

        self.lblLegend.setText(
            f'<span style="color:{COLOR_HIGH.name()}">■</span> kept '
            f"≥{max(HIGH_CONFIDENCE, self.min_confidence):.0%} "
            f'<span style="color:{COLOR_KEPT.name()}">■</span> kept '
            f'<span style="color:{COLOR_IGNORED.name()}">■</span> ignored, '
            f"≤{self.min_confidence:.0%} "
            f'<span style="color:{COLOR_USER.name()}">■</span> set by you '
            f'<span style="color:{COLOR_MEMORY.name()}">■</span> from memory '
            f'<span style="color:{COLOR_REMOVED.name()}">■</span> removed '
            f'<span style="color:{COLOR_BASELINE.name()}">—</span> baseline '
            f'<span style="color:{COLOR_TEXTLINE.name()}">—</span> text line'
        )
        self.lblStatus.setText(
            f"{shown} classified, {ignored} ignored, {len(removed)} removed."
        )
        self._update_mask_info()

    def _match_visible(self, m: ContourMatch) -> bool:
        return m.label is not None or m.user_ignored or self.chkUnclassified.isChecked()

    # ---- mask brush ----------------------------------------------------

    def _setup_page_mask(self, page: PageAnalysis):
        if page.transform is not None and page.source_shape is not None:
            self._setup_mask(
                page.source_index, page.source_shape, scene_from_source=page.transform
            )

    def _setup_mask(self, index, source_shape, scene_from_source):
        """
        Prepares mask painting for input page `index` on the current scene.
        `scene_from_source` is a 3x3 matrix from source (OCR-size) pixels to
        the scene, or None when the scene is the source preview itself.
        """
        self._mask_index = index
        scene = self.scene.sceneRect()
        scene_size = (int(scene.height()), int(scene.width()))

        mask = self.masks.get(index)
        if scene_from_source is None:
            # Input preview: a new mask is painted at preview size
            self._mask_new_shape = scene_size
            shape = mask.shape if mask is not None else scene_size
            self._mask_map = np.diag(
                [scene_size[1] / shape[1], scene_size[0] / shape[0], 1.0]
            )
        else:
            # Preprocessed page: a new mask is painted at the source's size
            self._mask_new_shape = tuple(source_shape)
            shape = mask.shape if mask is not None else source_shape
            fit = np.diag([source_shape[1] / shape[1], source_shape[0] / shape[0], 1.0])
            self._mask_map = scene_from_source @ fit

        # On the results, the masks are only in the way until a brush is taken
        if self.view_mode != VIEW_RESULTS or self._brush() is not None:
            self._refresh_mask_item()

        self.brush_cursor = QGraphicsEllipseItem()
        pen = QPen(QColor(255, 255, 255), 1.5)
        pen.setCosmetic(True)
        self.brush_cursor.setPen(pen)
        self.brush_cursor.setAcceptedMouseButtons(Qt.NoButton)
        self.brush_cursor.setZValue(20)
        self.brush_cursor.setVisible(False)
        self.scene.addItem(self.brush_cursor)

    def _refresh_mask_item(self):
        """(Re)draws the overlay for the current page's mask."""
        if self._mask_index is None or self._mask_map is None:
            return
        if self.mask_item is not None:
            self.scene.removeItem(self.mask_item)

        scene = self.scene.sceneRect()
        w, h = int(scene.width()), int(scene.height())
        mask = self.masks.get(self._mask_index)
        if mask is None:
            overlay = np.zeros((h, w), dtype=np.uint8)
        else:
            overlay = cv2.warpAffine(
                mask, self._mask_map[:2], (w, h), flags=cv2.INTER_NEAREST
            )
        self.mask_item = MaskItem(mask_to_qimage(overlay))
        self.scene.addItem(self.mask_item)

    def _brush(self) -> QPushButton | None:
        """The button of the brush in use."""
        return next((b for b in self.brush_values if b.isChecked()), None)

    def _release_other_brushes(self):
        # Not a QButtonGroup: there, the pressed button can't be released
        for button in self.brush_values:
            if button is not self.sender():
                button.setChecked(False)

    def put_brush_away(self):
        if self._brush() is not None and self._stroke is None:
            self._brush().setChecked(False)

    def _brush_active(self):
        return self.mask_item is not None and self._brush() is not None

    def _brush_radius(self):
        """Brush radius in scene (image) pixels."""
        scale = self.view.transform().m11() or 1.0
        return self.spnBrush.value() / 2 / scale

    def _on_brush_changed(self, *_):
        painting = self._brush() is not None and self.view_mode is not None
        self.view.setDragMode(
            QGraphicsView.NoDrag if painting else QGraphicsView.ScrollHandDrag
        )
        self.view.viewport().setCursor(
            Qt.CrossCursor if painting else Qt.OpenHandCursor
        )
        if self.brush_cursor is not None and not painting:
            self.brush_cursor.setVisible(False)
        if self.view_mode == VIEW_RESULTS:
            if painting and self.mask_item is None:
                self._refresh_mask_item()
            elif not painting and self.mask_item is not None:
                self.scene.removeItem(self.mask_item)
                self.mask_item = None
        self._update_mask_info()

    def _update_brush_cursor(self, pos: QPointF | None = None):
        if self.brush_cursor is None:
            return
        if pos is None:
            pos = self.brush_cursor.rect().center()
        r = self._brush_radius()
        self.brush_cursor.setRect(QRectF(pos.x() - r, pos.y() - r, 2 * r, 2 * r))

    def _on_view_mouse(self, kind, pos, button):
        if not self._brush_active():
            if self.view_mode == VIEW_RESULTS:
                return self._on_results_mouse(kind, pos, button)
            return False

        if kind == "leave":
            self.brush_cursor.setVisible(False)
            return True

        self.brush_cursor.setVisible(True)
        self._update_brush_cursor(pos)

        if kind == "press" and button in (Qt.LeftButton, Qt.RightButton):
            value = (
                MASK_NONE
                if button == Qt.RightButton
                else self.brush_values[self._brush()]
            )
            index = self._mask_index
            previous = self.masks.get(index)
            self._undo.append((index, None if previous is None else previous.copy()))
            del self._undo[:-UNDO_LIMIT]
            if previous is None:
                self.masks[index] = np.zeros(self._mask_new_shape, dtype=np.uint8)
            self._stroke = (pos, value)
            self._paint(pos, pos, value)
        elif kind == "move" and self._stroke is not None:
            last, value = self._stroke
            self._paint(last, pos, value)
            self._stroke = (pos, value)
        elif kind == "release" and self._stroke is not None:
            self._stroke = None
            self._update_mask_info()
            self._masks_changed(self._mask_index)
        return True

    def _on_results_mouse(self, kind, pos, button):
        """A left click (press and release without dragging) selects."""
        if kind == "press" and button == Qt.LeftButton:
            self._press = pos
        elif kind == "release" and button == Qt.LeftButton and self._press is not None:
            scale = self.view.transform().m11() or 1.0
            moved = (pos - self._press).manhattanLength() * scale
            self._press = None
            if moved < 5:
                self._select_at(pos)
        # Never consume the event, so dragging still pans
        return False

    def _paint(self, p0: QPointF, p1: QPointF, value: int):
        r = self._brush_radius()
        mask = self.masks[self._mask_index]

        # The mask the OCR uses, in its own pixels...
        inverse = np.linalg.inv(self._mask_map)
        scale = abs(np.linalg.det(inverse[:2, :2])) ** 0.5
        a = inverse @ [p0.x(), p0.y(), 1.0]
        b = inverse @ [p1.x(), p1.y(), 1.0]
        a = (int(round(a[0])), int(round(a[1])))
        b = (int(round(b[0])), int(round(b[1])))
        r_mask = r * scale
        cv2.line(mask, a, b, value, thickness=max(1, int(round(2 * r_mask))))
        cv2.circle(mask, b, max(1, int(round(r_mask))), value, thickness=-1)

        # ...and the overlay that shows it, updated in place
        painter = QPainter(self.mask_item.image)
        painter.setCompositionMode(QPainter.CompositionMode_Source)
        color = MASK_COLORS[value]
        painter.setPen(QPen(color, 2 * r, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        painter.drawLine(p0, p1)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(color))
        painter.drawEllipse(p1, r, r)
        painter.end()

        dirty = QRectF(p0, p1).normalized().adjusted(-r - 2, -r - 2, r + 2, r + 2)
        self.mask_item.update(dirty)

    def _update_mask_info(self):
        masked = self._masked_pages()
        if not masked:
            text = "No masks."
        elif self.source_titles and len(self.source_titles) > 1:
            names = ", ".join(str(i + 1) for i in masked[:8])
            text = f"Masked pages: {names}{'…' if len(masked) > 8 else ''}"
        else:
            text = "Page has a mask."
        self.lblMaskInfo.setText(text)
        self.btnUndoMask.setEnabled(bool(self._undo))
        self.btnClearMask.setEnabled(
            self._mask_index is not None and self._mask_index in masked
        )
        self.spnBrush.setEnabled(self._brush() is not None)

    # ---- crop ----------------------------------------------------------

    def _add_crop_item(self, bounds: QRectF):
        left, top, right, bottom = self.crop_fractions
        w, h = bounds.width(), bounds.height()
        rect = QRectF(left * w, top * h, (right - left) * w, (bottom - top) * h)

        self.crop_shade = QGraphicsPathItem()
        self.crop_shade.setBrush(QBrush(COLOR_CROP_SHADE))
        self.crop_shade.setPen(Qt.NoPen)
        self.crop_shade.setAcceptedMouseButtons(Qt.NoButton)
        self.crop_shade.setZValue(9)
        self.scene.addItem(self.crop_shade)

        self.crop_item = CropItem(rect, bounds, self._on_crop_changed)
        self.scene.addItem(self.crop_item)
        self._show_crop(rect)

    def _on_crop_changed(self, rect: QRectF):
        bounds = self.crop_item.bounds
        w, h = bounds.width(), bounds.height()
        self.crop_fractions = (
            rect.left() / w,
            rect.top() / h,
            rect.right() / w,
            rect.bottom() / h,
        )
        self._show_crop(rect)

    def _show_crop(self, rect: QRectF):
        # Shade everything outside the crop
        path = QPainterPath()
        path.setFillRule(Qt.OddEvenFill)
        path.addRect(self.crop_item.bounds)
        path.addRect(rect)
        self.crop_shade.setPath(path)

        if self.crop() is None:
            self.lblStatus.setText(
                "Whole page. Drag the orange edges to crop, then press Next."
            )
            return
        left, top, right, bottom = self.crop_fractions
        self.lblStatus.setText(
            f"Crop: {left:.0%}–{right:.0%} across, {top:.0%}–{bottom:.0%} down "
            "(same for every page). Press Next to preprocess."
        )

    # ---- drawing detections --------------------------------------------

    def match_color(self, m: ContourMatch) -> QColor:
        if m.user_ignored or m.label is None:
            return COLOR_UNCLASSIFIED
        if m.user_set:
            return COLOR_USER
        if m.memory_similarity is not None:
            return COLOR_MEMORY
        if self.is_ignored(m):
            return COLOR_IGNORED
        if m.confidence >= HIGH_CONFIDENCE:
            return COLOR_HIGH
        return COLOR_KEPT

    def is_ignored(self, m: ContourMatch) -> bool:
        # grouping.group_matches keeps only confidence > min_confidence_threshold
        return m.label is not None and m.confidence <= self.min_confidence

    def draw_lines(self, page: PageAnalysis, width: int):
        seg = page.segmentation
        for ys, color in (
            (seg.baselines or [], COLOR_BASELINE),
            (seg.textlines or [], COLOR_TEXTLINE),
        ):
            pen = QPen(color, 1, Qt.DashLine)
            pen.setCosmetic(True)
            for y in ys:
                line = QGraphicsLineItem(0, y, width, y)
                line.setPen(pen)
                self.scene.addItem(line)

    @staticmethod
    def group_removed_regions(page: PageAnalysis) -> dict:
        """Maps each removed rect to the rules that removed it (a contour can
        match more than one rule)."""
        regions = {}
        for rect, reason in page.removed_regions:
            reasons = regions.setdefault(tuple(rect), [])
            if reason not in reasons:
                reasons.append(reason)
        return regions

    def draw_removed(self, regions: dict, lyrics: dict | None = None):
        pen = QPen(COLOR_REMOVED, 1.5)
        pen.setCosmetic(True)
        brush = QBrush(COLOR_REMOVED_FILL)
        for (x, y, w, h), reasons in regions.items():
            # cv2.rectangle fills (x, y)..(x + w, y + h) inclusive
            item = self.scene.addRect(QRectF(x, y, w + 1, h + 1), pen, brush)
            tooltip = "Removed: " + ", ".join(reasons)
            reading = (lyrics or {}).get((x, y, w, h))
            if reading is not None:
                tooltip += f"\nText: {describe(reading)}"
            item.setToolTip(tooltip)

    def draw_selection(self, sel: Selection):
        x, y, w, h = sel.bounds()
        pen = QPen(COLOR_SELECTION, 3)
        pen.setCosmetic(True)
        item = self.scene.addRect(QRectF(x - 2, y - 2, w + 5, h + 5), pen)
        item.setZValue(15)

    def draw_match(self, m: ContourMatch):
        color = self.match_color(m)
        pen = QPen(color, 2)
        pen.setCosmetic(True)  # constant on-screen width regardless of zoom
        if m.label is None:
            pen.setStyle(Qt.DotLine)
        elif self.is_ignored(m):
            pen.setStyle(Qt.DashLine)

        if m.user_ignored:
            tooltip = f"#{m.id} ignored by you"
        elif m.label is None:
            tooltip = f"#{m.id} unclassified"
        else:
            tooltip = f"#{m.id} {m.label} ({m.confidence:.1%})\nline {m.line}"
            if m.user_set:
                tooltip += "\nset by you"
            elif m.memory_similarity is not None:
                tooltip += (
                    "\nfilled in from your corrections "
                    f"(similarity {m.memory_similarity:.2f})"
                )
            elif self.is_ignored(m):
                tooltip += (
                    f"\nignored: not above min confidence {self.min_confidence:.0%}"
                )
        r = m.bounding_rect

        if self.chkBoxes.isChecked():
            item = self.scene.addRect(QRectF(r.x, r.y, r.w, r.h), pen)
            item.setToolTip(tooltip)

        if self.chkLabels.isChecked() and (m.label is not None or m.user_ignored):
            if m.user_ignored:
                caption = "ignored"
            elif m.user_set:
                caption = f"{m.label} ✓"
            elif m.memory_similarity is not None:
                caption = f"{m.label} (memory)"
            else:
                caption = f"{m.label} {m.confidence:.0%}"
            self.draw_caption(r.x, r.y, caption, color).setToolTip(tooltip)

    def draw_caption(self, x, y, caption: str, color: QColor):
        """Writes a label above the box whose top left corner is (x, y)."""
        text = self.scene.addSimpleText(caption)
        font = QFont()
        font.setPointSize(7)
        text.setFont(font)
        text.setBrush(QBrush(color))
        # keep labels readable at any zoom level; the item's own transform
        # is then in screen pixels, so lift the text to sit above the box
        text.setFlag(QGraphicsItem.ItemIgnoresTransformations)
        text.setTransform(QTransform.fromTranslate(0, -text.boundingRect().height()))
        text.setPos(x, y)
        return text

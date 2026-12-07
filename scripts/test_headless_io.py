"""
Test menu for the headless mode

Starts the app with --headless, as an external program would, and has a button
for each message. The log shows what goes through the pipes. The list has the
images the app knows; the requested ones are shown for the one that is selected.

This uses the same data folder as the app itself.
See docs/headless-protocol.md.

Usage: python test_headless_io.py
"""

import io
import json
import sys
import time
from pathlib import Path

from PySide6.QtCore import QBuffer, QPointF, QProcess, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontDatabase,
    QImage,
    QPainter,
    QPen,
    QPixmap,
    QTransform,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGraphicsItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.append(str(SRC))
from headless import (
    HEADER,
    PROTOCOL_VERSION,
    Message,
    Request,
    Response,
    read_message,
    write_message,
)

# Mask values (see src/page_mask.py), and how they are shown
BRUSHES = {"faint": 1, "ignore": 2, "erase": 0}
BRUSH_COLORS = {1: QColor(30, 120, 255, 110), 2: QColor(255, 40, 40, 110)}

# What the version box asks for: the mask always comes with the raw image, to
# paint on
VERSIONS = {
    "both": ["raw", "preprocessed", "mask"],
    "raw": ["raw", "mask"],
    "preprocessed": "preprocessed",
}

# The colours of the boxes, as in the app (src/detection_viewer.py)
HIGH_CONFIDENCE = 0.9
COLOR_HIGH = QColor(0, 160, 60)
COLOR_KEPT = QColor(230, 130, 0)
COLOR_IGNORED = QColor(200, 0, 170)
COLOR_USER = QColor(20, 90, 255)
COLOR_MEMORY = QColor(0, 150, 190)
COLOR_UNCLASSIFIED = QColor(140, 140, 140)
COLOR_REMOVED = QColor(230, 20, 20)
COLOR_REMOVED_FILL = QColor(230, 20, 20, 55)
COLOR_BASELINE = QColor(40, 110, 230, 140)
COLOR_TEXTLINE = QColor(0, 150, 150, 160)
# GROUP's notes, martyriae and tempo signs
GROUP_COLORS = {
    "note": QColor(120, 40, 200),
    "martyria": QColor(170, 90, 0),
    "tempo": QColor(0, 120, 120),
    "title": QColor(190, 0, 60),
    "drop_cap": QColor(0, 70, 220),
}
COLOR_LYRICS = QColor(0, 150, 60)
GROUP_FIELDS = ("accidental", "fthora", "gorgon", "time", "quality")
COLOR_SELECTED = QColor(255, 200, 0)
COLOR_SUGGESTION = QColor(0, 120, 60)

# Longer JSON is cut short in the log: a recognized page has thousands of lines
LOG_JSON_LENGTH = 1500

NEWLINE = chr(10)

PING_JSON = {"text": "Άξιον εστί"}
PING_DATA = bytes(range(256))  # every byte value, to see that none is changed


def cosmetic_pen(color, width, style=Qt.PenStyle.SolidLine):
    """A line as wide on the screen at any zoom."""
    pen = QPen(color, width, style)
    pen.setCosmetic(True)
    return pen


def item_style(item, min_confidence):
    """The colour, line and caption of a sign, as the app has them."""
    if item["kind"] == "ignored":
        return COLOR_UNCLASSIFIED, Qt.PenStyle.DotLine, "ignored"
    if item["label"] is None:
        return COLOR_UNCLASSIFIED, Qt.PenStyle.DotLine, "unclassified"
    caption = f"{item['label']} {item['confidence']:.0%}"
    if item["set_by"] == "user":
        return COLOR_USER, Qt.PenStyle.SolidLine, f"{item['label']} ✓"
    if item["set_by"] == "memory":
        return COLOR_MEMORY, Qt.PenStyle.SolidLine, f"{item['label']} (memory)"
    # The notes only use signs above the minimum confidence
    if item["confidence"] <= min_confidence:
        return COLOR_IGNORED, Qt.PenStyle.DashLine, caption
    if item["confidence"] >= HIGH_CONFIDENCE:
        return COLOR_HIGH, Qt.PenStyle.SolidLine, caption
    return COLOR_KEPT, Qt.PenStyle.SolidLine, caption


def show_mask(mask):
    """The colours of a mask, transparent where it is 0."""
    shown = QImage(mask)  # the same bytes, read as colour numbers
    shown.reinterpretAsFormat(QImage.Format.Format_Indexed8)
    colors = [QColor(0, 0, 0, 0).rgba()] * 256
    for value, color in BRUSH_COLORS.items():
        colors[value] = color.rgba()
    shown.setColorTable(colors)
    return shown.convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)


def encode_png(image):
    buffer = QBuffer()
    buffer.open(QBuffer.OpenModeFlag.WriteOnly)
    image.save(buffer, "PNG")
    return buffer.data().data()


IMAGE_FILES = "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"


def app_command():
    """app.bat stands in for the built app; it only runs on Windows."""
    if sys.platform == "win32":
        return "cmd.exe", ["/c", str(SRC / "app.bat"), "--headless"]
    return sys.executable, [str(SRC / "app.py"), "--headless"]


class ImageView(QGraphicsView):
    """Shows an image. The wheel zooms, dragging moves, a double click fits it."""

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.zoomed = False
        self.overlay = None
        # Called with the point in the image and whether the stroke starts;
        # while it is set, dragging paints instead of moving
        self.on_paint = None
        # Called with the point in the image when it is clicked without dragging
        self.on_click = None
        self.pressed_at = None

    def set_painting(self, on_paint):
        self.on_paint = on_paint
        self.setDragMode(
            QGraphicsView.DragMode.NoDrag
            if on_paint
            else QGraphicsView.DragMode.ScrollHandDrag
        )

    def set_overlay(self, image):
        """Shows a transparent image on top, or none."""
        if image is None:
            if self.overlay is not None:
                self.scene().removeItem(self.overlay)
                self.overlay = None
            return
        if self.overlay is None:
            self.overlay = self.scene().addPixmap(QPixmap())
            self.overlay.setZValue(1)
        self.overlay.setPixmap(QPixmap.fromImage(image))

    def mousePressEvent(self, event):
        if self.on_paint and event.button() == Qt.MouseButton.LeftButton:
            self.on_paint(self.mapToScene(event.position().toPoint()), True)
        else:
            self.pressed_at = event.position()
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.on_paint and event.buttons() & Qt.MouseButton.LeftButton:
            self.on_paint(self.mapToScene(event.position().toPoint()), False)
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.on_paint and event.button() == Qt.MouseButton.LeftButton:
            self.on_paint(None, False)
        else:
            super().mouseReleaseEvent(event)
            moved = self.pressed_at is not None and (
                (event.position() - self.pressed_at).manhattanLength() > 4
            )
            if self.on_click and self.pressed_at is not None and not moved:
                self.on_click(self.mapToScene(event.position().toPoint()))
            self.pressed_at = None

    def show_images(self, images) -> list[float]:
        """
        Side by side: a two-page spread has two. An empty list clears it.
        Returns where each one starts.
        """
        self.scene().clear()
        self.overlay = None
        x, starts = 0, []
        for image in images:
            item = self.scene().addPixmap(QPixmap.fromImage(image))
            item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
            item.setX(x)
            starts.append(x)
            x += image.width() + 40
        self.scene().setSceneRect(self.scene().itemsBoundingRect())
        self.fit()
        return starts

    def draw_page(self, page, x, min_confidence, lines, unclassified):
        """The items of a page from RECOGNIZE, coloured as in the app."""
        scene = self.scene()
        if lines:
            for ys, color in (
                (page["baselines"], COLOR_BASELINE),
                (page["textlines"], COLOR_TEXTLINE),
            ):
                pen = cosmetic_pen(color, 1, Qt.PenStyle.DashLine)
                for y in ys:
                    scene.addLine(x, y, x + page["width"], y, pen)

        for item in page["items"]:
            bx, by, w, h = item["box"]
            if item["kind"] == "lyric":
                # The region text removal filled reaches to x + w, y + h
                box = scene.addRect(
                    QRectF(x + bx, by, w + 1, h + 1),
                    cosmetic_pen(COLOR_REMOVED, 1.5),
                    QBrush(COLOR_REMOVED_FILL),
                )
                tooltip = f"#{item['item']} removed: " + ", ".join(item["reasons"])
                if "text" in item:
                    caption = f"{item['text']} {item['confidence']:.0%}"
                    tooltip += f"\ntext: {caption}"
                    self.draw_caption(x + bx, by, caption, COLOR_REMOVED)
                box.setToolTip(tooltip)
                continue

            if item["label"] is None and item["kind"] == "sign" and not unclassified:
                continue
            color, style, caption = item_style(item, min_confidence)
            box = scene.addRect(QRectF(x + bx, by, w, h), cosmetic_pen(color, 2, style))
            tooltip = f"#{item['item']} {caption}, line {item['line']}"
            if item.get("similarity") is not None:
                tooltip += f"\nlooks {item['similarity']:.2f} like a correction"
            box.setToolTip(tooltip)
            if item["label"] is not None:
                self.draw_caption(x + bx, by, caption, color).setToolTip(tooltip)

    def draw_selected(self, box, x):
        bx, by, w, h = box
        frame = self.scene().addRect(
            QRectF(x + bx - 2, by - 2, w + 4, h + 4), cosmetic_pen(COLOR_SELECTED, 4)
        )
        frame.setZValue(3)

    def draw_groups(self, groups, x):
        """The groups from GROUP, around the boxes they were made of, with lines
        to their lyrics."""
        scene = self.scene()
        for group in groups:
            color = GROUP_COLORS.get(group["type"], COLOR_UNCLASSIFIED)
            bx, by, w, h = group["box"]
            outline = scene.addRect(
                QRectF(x + bx - 4, by - 4, w + 8, h + 8),
                cosmetic_pen(color, 1.5, Qt.PenStyle.DashDotLine),
            )
            outline.setZValue(1)
            if group["type"] in ("title", "drop_cap"):
                caption = group.get("text", "?").replace(NEWLINE, " / ")
                tooltip = f"group {group['group']}: {group['type']}{NEWLINE}{caption}"
                tooltip += f"{NEWLINE}items: {group['items']}"
                outline.setToolTip(tooltip)
                self.draw_caption(x + bx - 4, by - 4, caption, color).setToolTip(
                    tooltip
                )
                continue

            caption = group.get("neume") or group["type"]
            extras = [group[k] for k in GROUP_FIELDS if k in group]
            if group.get("vareia"):
                extras.insert(0, "vareia")
            lines = [
                f"group {group['group']}: {group['type']}, line {group['line']}",
                caption,
                *extras,
                "items: " + ", ".join(f"{k} {v}" for k, v in group["items"].items()),
            ]
            lyric = group.get("lyrics")
            if lyric is not None:
                lx, ly, lw, lh = lyric["box"]
                scene.addRect(
                    QRectF(x + lx - 2, ly - 2, lw + 4, lh + 4),
                    cosmetic_pen(COLOR_LYRICS, 1.5),
                ).setZValue(1)
                scene.addLine(
                    x + bx + w / 2,
                    by + h + 4,
                    x + lx + lw / 2,
                    ly - 2,
                    cosmetic_pen(COLOR_LYRICS, 1),
                ).setZValue(1)
                lines.append(
                    f"lyrics: {lyric.get('text', '?')}, items {lyric['items']}"
                )
            if group.get("melisma"):
                lines.append("continues a melisma")
            tooltip = NEWLINE.join(lines)
            outline.setToolTip(tooltip)
            text = self.draw_caption(
                x + bx - 4, by + h + 4, " ".join([caption, *extras]), color, True
            )
            text.setToolTip(tooltip)

    def draw_caption(self, x, y, caption, color, below=False):
        """Writes a label above a box (or below it), the same size at any zoom."""
        text = self.scene().addSimpleText(caption)
        font = QFont()
        font.setPointSize(7)
        text.setFont(font)
        text.setBrush(QBrush(color))
        text.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        # In screen pixels, because of the flag: above the box
        if not below:
            text.setTransform(
                QTransform.fromTranslate(0, -text.boundingRect().height())
            )
        text.setPos(x, y)
        text.setZValue(2)
        return text

    def fit(self):
        self.zoomed = False
        self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not self.zoomed:
            self.fit()

    def wheelEvent(self, event):
        self.zoomed = True
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self.scale(factor, factor)

    def mouseDoubleClickEvent(self, _):
        self.fit()


class TestMenu(QWidget):
    __test__ = False  # not for pytest

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Headless test menu")
        self.resize(1300, 900)

        # What the app sent: (id, version) -> [(description, QImage)]
        self.images = {}
        # Painted here: id -> [mask, one byte per pixel; what is shown of it]
        self.masks = {}
        # From RECOGNIZE: (id, page area) -> page with its items
        self.recognized = {}
        # From GROUP: (id, page area) -> its groups
        self.grouped = {}
        # The labels RECOGNIZE gave, and the item clicked: (id, page area, number)
        self.labels = None
        self.selected = None
        self.page_starts = []
        self.last_point = None

        self.next_id = 1
        self.sent = {}  # id -> (request, when)
        self.received = bytearray()

        self.process = QProcess(self)
        self.process.started.connect(self.update_status)
        self.process.finished.connect(self.on_finished)
        self.process.errorOccurred.connect(self.on_process_error)
        self.process.readyReadStandardOutput.connect(self.on_output)
        self.process.readyReadStandardError.connect(self.on_log_output)

        self.btnHello = QPushButton("Hello")
        self.btnHello.clicked.connect(
            lambda: self.send(Request.HELLO, {"protocol": PROTOCOL_VERSION})
        )
        self.btnPing = QPushButton("Ping")
        self.btnPing.clicked.connect(
            lambda: self.send(Request.PING, PING_JSON, PING_DATA)
        )
        self.btnShutdown = QPushButton("Shutdown")
        self.btnShutdown.clicked.connect(lambda: self.send(Request.SHUTDOWN))
        self.lblStatus = QLabel()

        self.btnLatestModel = QPushButton("Latest model")
        self.btnLatestModel.setToolTip("Uses the latest model, downloaded if missing")
        self.btnLatestModel.clicked.connect(lambda: self.send(Request.LOAD_MODEL))
        self.btnChooseModel = QPushButton("Load model…")
        self.btnChooseModel.setToolTip("Asks for an .onnx file, then its metadata")
        self.btnChooseModel.clicked.connect(self.choose_model)
        self.btnUpdateModel = QPushButton("Update model")
        self.btnUpdateModel.clicked.connect(
            lambda: self.send(
                Request.UPDATE_MODEL, {"force": self.chkForceUpdate.isChecked()}
            )
        )
        self.chkForceUpdate = QCheckBox("even if it is the same")
        self.lblModel = QLabel("model: not loaded yet")

        self.btnLoadPaths = QPushButton("Load files…")
        self.btnLoadPaths.setToolTip("Sends only the paths, of any number of files")
        self.btnLoadPaths.clicked.connect(self.load_paths)
        self.btnLoadData = QPushButton("Load image data…")
        self.btnLoadData.setToolTip(
            "Sends the contents of one file without its name, like an image that "
            "isn't a file"
        )
        self.btnLoadData.clicked.connect(self.load_data)
        self.btnList = QPushButton("List images")
        self.btnList.clicked.connect(self.request_list)

        self.cmbVersion = QComboBox()
        self.cmbVersion.addItems(["both", "raw", "preprocessed"])
        self.btnRequest = QPushButton("Request selected")
        self.btnRequest.clicked.connect(self.request_images)

        self.cmbFrom = QComboBox()
        self.cmbFrom.addItems(["raw", "preprocessed"])
        self.btnPreprocess = QPushButton("Preprocess selected")
        self.btnPreprocess.clicked.connect(self.send_preprocess)

        self.btnRecognize = QPushButton("Recognize selected")
        self.btnRecognize.clicked.connect(self.send_recognize)
        self.btnGroup = QPushButton("Group selected")
        self.btnGroup.setToolTip(
            "Asks for the notes made of the recognized signs, with the minimum "
            "confidence below"
        )
        self.btnGroup.clicked.connect(lambda: self.send_group(self.selected_ids()))
        self.btnResult = QPushButton("Save result…")
        self.btnResult.setToolTip(
            "Asks for GET_RESULT of the selected images, with the minimum "
            "confidence below, and saves it as a JSON file"
        )
        self.btnResult.clicked.connect(self.send_get_result)
        # Where the answer of GET_RESULT goes
        self.result_path = None
        self.chkGroups = QCheckBox("Show groups")
        self.chkGroups.setChecked(True)
        self.chkLyrics = QCheckBox("Lyrics with Tesseract")
        self.chkAutofill = QCheckBox("Autofill from memory")
        self.chkBoxes = QCheckBox("Show boxes")
        self.chkBoxes.setChecked(True)
        self.chkLines = QCheckBox("Lines")
        self.chkUnclassified = QCheckBox("Unclassified")
        self.chkUnclassified.setToolTip("Shapes the model was not asked about")
        self.spnMinConfidence = QDoubleSpinBox()
        self.spnMinConfidence.setRange(0, 1)
        self.spnMinConfidence.setSingleStep(0.05)
        self.spnMinConfidence.setValue(0.7)  # InterpretationOptions
        self.spnMinConfidence.setToolTip(
            "Signs at or below this are ignored in the notes. The colours are "
            "the client's; the groups are asked for again."
        )
        self.spnMinConfidence.valueChanged.connect(self.regroup)
        for signal in (
            self.chkBoxes.toggled,
            self.chkLines.toggled,
            self.chkUnclassified.toggled,
            self.chkGroups.toggled,
            self.spnMinConfidence.valueChanged,
        ):
            signal.connect(self.show_current)
        self.lblLegend = QLabel(
            " ".join(
                f'<span style="color:{color.name()}">■</span> {name}'
                for color, name in (
                    (COLOR_HIGH, f"≥{HIGH_CONFIDENCE:.0%}"),
                    (COLOR_KEPT, "kept"),
                    (COLOR_IGNORED, "ignored"),
                    (COLOR_USER, "set by you"),
                    (COLOR_MEMORY, "from memory"),
                    (COLOR_REMOVED, "removed as text"),
                )
            )
        )

        self.cmbBrush = QComboBox()
        self.cmbBrush.addItems(["no brush", *BRUSHES])
        self.cmbBrush.setToolTip("Paints on the raw image, once it was requested")
        self.cmbBrush.currentTextChanged.connect(self.on_brush_changed)
        self.spnBrush = QSpinBox()
        self.spnBrush.setRange(2, 300)
        self.spnBrush.setValue(40)
        self.btnClearMask = QPushButton("Clear mask")
        self.btnClearMask.clicked.connect(self.clear_mask)
        self.chkLive = QCheckBox("Preprocess after each stroke")
        self.chkLive.setChecked(True)

        self.lblItem = QLabel("Click a box on the preprocessed page")
        self.lblItem.setMinimumWidth(260)
        self.cmbLabel = QComboBox()
        self.cmbLabel.setEditable(True)
        self.cmbLabel.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.cmbLabel.setMinimumWidth(220)
        self.cmbLabel.suggestion_count = 0
        self.btnSetLabel = QPushButton("Set label")
        self.btnSetLabel.clicked.connect(self.set_label)
        self.btnSure = QPushButton("I'm sure")
        self.btnSure.clicked.connect(lambda: self.send_set_item("confirm"))
        self.btnIgnore = QPushButton("Ignore")
        self.btnIgnore.clicked.connect(lambda: self.send_set_item("ignore"))
        self.btnLyric = QPushButton("Lyric text")
        self.btnLyric.clicked.connect(lambda: self.send_set_item("lyric"))
        self.chkRemember = QCheckBox("Remember")
        self.chkRemember.setChecked(True)
        self.chkRemember.setToolTip("Adds the correction to the corrections memory")
        self.btnSuggest = QPushButton("Suggestions")
        self.btnSuggest.setToolTip("Asks again what the memory would suggest")
        self.btnSuggest.clicked.connect(self.send_suggestions)
        self.btnSaveMemory = QPushButton("Save memory")
        self.btnSaveMemory.setToolTip(
            "Merges this session's corrections into corrections.json and "
            "memory.npz, and writes the lyrics that were read"
        )
        self.btnSaveMemory.clicked.connect(lambda: self.send(Request.SAVE_MEMORY))

        self.lstImages = QListWidget()
        self.lstImages.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.lstImages.itemSelectionChanged.connect(self.update_status)
        self.lstImages.currentItemChanged.connect(self.show_current)

        # The same options as in the app's own menu
        self.chkDeskew = QCheckBox("Deskew")
        self.spnDeskew = QSpinBox()
        self.spnDeskew.setRange(1, 90)
        self.spnDeskew.setValue(5)
        self.chkDespeckle = QCheckBox("Despeckle")
        self.cmbDespeckle = QComboBox()
        self.cmbDespeckle.addItems(["3", "5", "7", "9"])
        self.chkClose = QCheckBox("Close Holes")
        # In percent of the raw image, like the crop box in the app
        self.chkCrop = QCheckBox("Crop %")
        self.spnCrop = []
        for value in (5, 5, 95, 95):
            spin = QSpinBox()
            spin.setRange(0, 100)
            spin.setValue(value)
            self.spnCrop.append(spin)
        self.spnClose = QSpinBox()
        self.spnClose.setRange(2, 99)

        self.rawView = ImageView()
        self.preprocessedView = ImageView()
        self.preprocessedView.on_click = self.select_at
        self.lblRaw = QLabel()
        self.lblPreprocessed = QLabel()

        self.txtLog = QPlainTextEdit()
        self.txtLog.setReadOnly(True)
        self.txtLog.setFont(
            QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        )

        buttons = QHBoxLayout()
        for button in (self.btnHello, self.btnPing, self.btnShutdown):
            buttons.addWidget(button)
        buttons.addSpacing(24)
        for widget in (
            self.btnLatestModel,
            self.btnChooseModel,
            self.btnUpdateModel,
            self.chkForceUpdate,
            self.lblModel,
        ):
            buttons.addWidget(widget)
        buttons.addStretch()
        buttons.addWidget(self.lblStatus)

        loading = QHBoxLayout()
        for widget in (self.btnLoadPaths, self.btnLoadData, self.btnList):
            loading.addWidget(widget)
        loading.addSpacing(16)
        loading.addWidget(QLabel("version"))
        loading.addWidget(self.cmbVersion)
        loading.addWidget(self.btnRequest)
        loading.addStretch()

        options = QHBoxLayout()
        options.addWidget(QLabel("from"))
        options.addWidget(self.cmbFrom)
        for checkbox, label, value in (
            (self.chkDeskew, "max deg", self.spnDeskew),
            (self.chkDespeckle, "k-size", self.cmbDespeckle),
            (self.chkClose, "k-size", self.spnClose),
        ):
            options.addSpacing(16)
            options.addWidget(checkbox)
            options.addWidget(QLabel(label))
            options.addWidget(value)
        options.addSpacing(16)
        options.addWidget(self.chkCrop)
        for spin, name in zip(self.spnCrop, ("L", "T", "R", "B")):
            options.addWidget(QLabel(name))
            options.addWidget(spin)
        options.addSpacing(16)
        options.addWidget(self.btnPreprocess)
        options.addStretch()

        brushes = QHBoxLayout()
        brushes.addWidget(self.cmbBrush)
        brushes.addWidget(QLabel("size"))
        brushes.addWidget(self.spnBrush)
        brushes.addWidget(self.btnClearMask)
        brushes.addWidget(self.chkLive)
        brushes.addStretch()

        recognizing = QHBoxLayout()
        for widget in (self.btnRecognize, self.chkLyrics, self.chkAutofill):
            recognizing.addWidget(widget)
        recognizing.addSpacing(16)
        recognizing.addWidget(self.chkBoxes)
        recognizing.addWidget(self.chkLines)
        recognizing.addWidget(self.chkUnclassified)
        recognizing.addSpacing(16)
        recognizing.addWidget(self.btnGroup)
        recognizing.addWidget(self.chkGroups)
        recognizing.addWidget(QLabel("min confidence"))
        recognizing.addWidget(self.spnMinConfidence)
        recognizing.addWidget(self.btnResult)
        recognizing.addSpacing(16)
        recognizing.addWidget(self.lblLegend)
        recognizing.addStretch()

        correcting = QHBoxLayout()
        correcting.addWidget(self.lblItem)
        for widget in (
            self.cmbLabel,
            self.btnSetLabel,
            self.btnSure,
            self.btnIgnore,
            self.btnLyric,
            self.chkRemember,
            self.btnSuggest,
        ):
            correcting.addWidget(widget)
        correcting.addSpacing(16)
        correcting.addWidget(self.btnSaveMemory)
        correcting.addStretch()

        images = QSplitter()
        images.addWidget(self.lstImages)
        for label, view in (
            (self.lblRaw, self.rawView),
            (self.lblPreprocessed, self.preprocessedView),
        ):
            side = QWidget()
            column = QVBoxLayout(side)
            column.setContentsMargins(0, 0, 0, 0)
            column.addWidget(label)
            column.addWidget(view, 1)
            images.addWidget(side)
        images.setSizes([300, 500, 500])

        parts = QSplitter(Qt.Orientation.Vertical)
        parts.addWidget(images)
        parts.addWidget(self.txtLog)
        parts.setSizes([600, 200])

        layout = QVBoxLayout(self)
        layout.addLayout(buttons)
        layout.addLayout(loading)
        layout.addLayout(options)
        layout.addLayout(brushes)
        layout.addLayout(recognizing)
        layout.addLayout(correcting)
        layout.addWidget(parts, 1)

        self.show_suggestions(None)
        self.start_app()
        self.request_list()

    # ---- the app -------------------------------------------------------

    def start_app(self):
        self.received.clear()
        self.sent.clear()
        program, arguments = app_command()
        self.log(f"starting {' '.join([program, *arguments])}")
        self.process.start(program, arguments)
        self.update_status()

    def is_running(self):
        return self.process.state() != QProcess.ProcessState.NotRunning

    def update_status(self):
        running = self.is_running()
        self.lblStatus.setText(
            "App is running" if running else "App is stopped; a message starts it"
        )
        self.btnShutdown.setEnabled(running)

        selected = bool(self.lstImages.selectedItems())
        self.btnRequest.setEnabled(selected)
        self.btnPreprocess.setEnabled(selected)
        self.btnRecognize.setEnabled(selected)
        self.btnGroup.setEnabled(selected)
        self.btnResult.setEnabled(selected)

    def on_finished(self, exit_code, _):
        self.log(f"the app stopped with exit code {exit_code}")
        for request, _ in self.sent.values():
            self.log(f"no answer to {request.name}")
        self.sent.clear()
        self.update_status()

    def on_process_error(self, _):
        self.log(f"process error: {self.process.errorString()}")
        if not self.is_running():
            self.sent.clear()
        self.update_status()

    # ---- messages ------------------------------------------------------

    def send(self, request, content=None, data=b""):
        if not self.is_running():
            self.start_app()

        message = Message(request, self.next_id, content or {}, data)
        self.sent[message.id] = (request, time.perf_counter())
        self.next_id = self.next_id % 0xFFFF + 1  # 2 bytes; 0 is for the app

        stream = io.BytesIO()
        write_message(stream, message)
        self.log_message("→", request.name, message)
        self.process.write(stream.getvalue())
        self.update_status()

    def on_output(self):
        """Output comes in pieces of any size, so whole messages are cut out."""
        self.received += self.process.readAllStandardOutput().data()
        while len(self.received) >= HEADER.size:
            *_, json_size, data_size = HEADER.unpack_from(self.received)
            size = HEADER.size + json_size + data_size
            if len(self.received) < size:
                return
            self.on_answer(read_message(io.BytesIO(self.received[:size])))
            del self.received[:size]

    def on_answer(self, answer):
        request, when = self.sent.pop(answer.id, (None, None))
        name = Response(answer.type).name
        if request is not None:
            milliseconds = (time.perf_counter() - when) * 1000
            name += f" to {request.name} after {milliseconds:.1f} ms"
        self.log_message("←", name, answer)

        if request == Request.LOAD_MODEL and answer.type == Response.OK:
            self.show_model(answer.json)
        elif request == Request.UPDATE_MODEL and answer.type == Response.OK:
            if answer.json["in_use"] is not None:
                self.show_model(answer.json["in_use"])
            self.log(
                f"  {answer.json['release']}: "
                + ("downloaded" if answer.json["updated"] else "already there")
            )
        elif request == Request.PING and answer.type == Response.OK:
            same = answer.json == PING_JSON and answer.data == PING_DATA
            self.log("  came back unchanged" if same else "  CAME BACK DIFFERENT")
        elif request == Request.LOAD_IMAGE and answer.type == Response.OK:
            self.on_loaded(answer)
        elif request == Request.REQUEST_IMAGE and answer.type == Response.OK:
            if answer.data:
                self.on_images(answer)
            else:
                self.on_list(answer)
        elif request == Request.RECOGNIZE and answer.type == Response.OK:
            self.set_labels(answer.json["labels"])
            for page in answer.json["pages"]:
                self.recognized[page["id"], page["page_area"]] = page
                self.grouped.pop((page["id"], page["page_area"]), None)
            if self.selected and self.selected[0] in {
                p["id"] for p in answer.json["pages"]
            }:
                self.select(None)
            self.show_current()
            if self.chkGroups.isChecked():
                self.send_group(sorted({p["id"] for p in answer.json["pages"]}))
        elif request == Request.SET_ITEM and answer.type == Response.OK:
            for item in answer.json["changed"]:
                page = self.recognized.get((item["id"], item["page_area"]))
                if page is None:
                    continue
                numbers = [i["item"] for i in page["items"]]
                fields = {k: v for k, v in item.items() if k not in ("id", "page_area")}
                if item["item"] in numbers:
                    page["items"][numbers.index(item["item"])] = fields
                else:
                    page["items"].append(fields)
            self.show_current()
            self.regroup()
            self.send_suggestions()
        elif request == Request.GET_SUGGESTIONS and answer.type == Response.OK:
            self.show_suggestions(answer.json)
        elif request == Request.GET_RESULT and answer.type == Response.OK:
            self.save_result(answer.json)
        elif request == Request.GROUP and answer.type == Response.OK:
            for page in answer.json["pages"]:
                self.grouped[page["id"], page["page_area"]] = page["groups"]
            self.show_current()
        elif request == Request.PREPROCESS and answer.type == Response.OK:
            # Those items were on the old pages
            done = {about["id"] for about in answer.json["images"]}
            self.recognized = {
                key: page for key, page in self.recognized.items() if key[0] not in done
            }
            self.grouped = {
                key: groups
                for key, groups in self.grouped.items()
                if key[0] not in done
            }
            if self.selected and self.selected[0] in done:
                self.select(None)
            self.on_images(answer)
            self.request_list()  # now they have a preprocessed version

    # ---- images --------------------------------------------------------

    def load_paths(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Load files", "", f"Images and PDFs ({IMAGE_FILES} *.pdf)"
        )
        if paths:
            self.send(Request.LOAD_IMAGE, {"paths": paths})

    def load_data(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load image data", "", f"Images ({IMAGE_FILES})"
        )
        if not path:
            return
        try:
            data = Path(path).read_bytes()
        except OSError as e:
            self.log(f"can't open the image: {e}")
            return
        self.send(Request.LOAD_IMAGE, {}, data)

    def request_list(self):
        self.send(Request.REQUEST_IMAGE, {"list": True})

    def request_images(self):
        self.send(
            Request.REQUEST_IMAGE,
            {
                "ids": self.selected_ids(),
                "version": VERSIONS[self.cmbVersion.currentText()],
            },
        )

    def send_preprocess(self, ids=None):
        options = {
            "deskew": self.chkDeskew.isChecked(),
            "deskew_max_angle": self.spnDeskew.value(),
            "despeckle": self.chkDespeckle.isChecked(),
            "despeckle_size": int(self.cmbDespeckle.currentText()),
            "close": self.chkClose.isChecked(),
            "close_size": self.spnClose.value(),
        }
        if self.chkCrop.isChecked():
            options["crop"] = [spin.value() / 100 for spin in self.spnCrop]
        ids = ids or self.selected_ids()

        # Every mask that was painted, each as a PNG, one after another
        masks, data = [], b""
        for id in ids:
            if id in self.masks:
                png = encode_png(self.masks[id][0])
                masks.append({"id": id, "offset": len(data), "size": len(png)})
                data += png
        self.send(
            Request.PREPROCESS,
            {
                "ids": ids,
                "from": self.cmbFrom.currentText(),
                "options": options,
                "masks": masks,
            },
            data,
        )

    def send_recognize(self):
        self.send(
            Request.RECOGNIZE,
            {
                "ids": self.selected_ids(),
                "lyrics": self.chkLyrics.isChecked(),
                "autofill": self.chkAutofill.isChecked(),
            },
        )

    def send_group(self, ids):
        self.send(
            Request.GROUP,
            {"ids": ids, "min_confidence": self.spnMinConfidence.value()},
        )

    def send_get_result(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save result", "result.json", "JSON (*.json)"
        )
        if not path:
            return
        self.result_path = path
        self.send(
            Request.GET_RESULT,
            {
                "ids": self.selected_ids(),
                "min_confidence": self.spnMinConfidence.value(),
            },
        )

    def save_result(self, content):
        path, self.result_path = self.result_path, None
        if path is None:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(content, f, ensure_ascii=False, separators=(",", ":"))
        except OSError as e:
            self.log(f"can't save the result: {e}")
            return
        groups = sum(len(page["groups"]) for page in content["pages"])
        self.log(f"saved {len(content['pages'])} pages, {groups} groups to {path}")

    def regroup(self):
        """Another minimum confidence makes other notes."""
        id = self.current_id()
        if self.chkGroups.isChecked() and any(k[0] == id for k in self.grouped):
            self.send_group([id])

    # ---- corrections ---------------------------------------------------

    def choose_model(self):
        model, _ = QFileDialog.getOpenFileName(
            self, "Model", filter="ONNX model (*.onnx)"
        )
        if not model:
            return
        metadata, _ = QFileDialog.getOpenFileName(
            self, "Its metadata", str(Path(model).parent), "Metadata (*.json)"
        )
        if metadata:
            self.send(Request.LOAD_MODEL, {"model": model, "metadata": metadata})

    def show_model(self, about):
        text = f"model {about['model_version']}"
        text += " (latest)" if about["latest"] else f" ({Path(about['model']).name})"
        if not about["embedding"]:
            text += ", no memory"
        self.lblModel.setText(text)
        self.lblModel.setToolTip(about["model"] or "")
        self.set_labels(about["labels"])

    def set_labels(self, labels):
        """The list to choose from, as in the app: the model's, then Neanes'."""
        if labels == self.labels:
            return
        self.labels = labels
        box = self.cmbLabel
        box.clear()
        box.suggestion_count = 0
        for label in labels["model"]:
            box.addItem(label, label)
        for title, more in labels["neanes"].items():
            box.addItem(f"— Neanes: {title} —")
            box.model().item(box.count() - 1).setFlags(Qt.ItemFlag.NoItemFlags)
            for label in more:
                box.addItem(label, label)

    def select_at(self, point):
        """Selects the smallest item under a click on the preprocessed page."""
        id = self.current_id()
        found = []
        for about, x in self.page_starts:
            page = self.recognized.get((id, about["page_area"]))
            if page is None:
                continue
            for item in page["items"]:
                bx, by, w, h = item["box"]
                if x + bx <= point.x() <= x + bx + w and by <= point.y() <= by + h:
                    found.append((w * h, about["page_area"], item["item"]))
        self.select(min(found, key=lambda f: f[0]) if found else None)

    def select(self, found):
        self.selected = (self.current_id(), found[1], found[2]) if found else None
        self.show_suggestions(None)
        self.show_current()
        self.send_suggestions()

    def selected_item(self):
        if self.selected is None:
            return None
        id, area, number = self.selected
        page = self.recognized.get((id, area))
        if page is None:
            return None
        return next((i for i in page["items"] if i["item"] == number), None)

    def send_suggestions(self):
        if self.selected_item() is not None:
            id, area, number = self.selected
            self.send(
                Request.GET_SUGGESTIONS, {"id": id, "page_area": area, "item": number}
            )

    def show_suggestions(self, answer):
        """Describes the selected item, with the suggestions on top of the list."""
        item = self.selected_item()
        for widget in (
            self.cmbLabel,
            self.btnSetLabel,
            self.btnSure,
            self.btnIgnore,
            self.btnLyric,
            self.btnSuggest,
        ):
            widget.setEnabled(item is not None)
        box = self.cmbLabel
        if box.suggestion_count:
            for _ in range(box.suggestion_count + 1):  # and the separator
                box.removeItem(0)
            box.suggestion_count = 0
        if item is None:
            self.lblItem.setText("Click a box on the preprocessed page")
            return

        text = f"#{item['item']} {item['kind']}"
        if item["kind"] == "lyric":
            text += f" ({', '.join(item['reasons'])})"
            if "text" in item:
                text += f" “{item['text']}”"
            predicted = answer and answer.get("predicted")
        else:
            text += f": {item['label']} ({item['set_by']})"
            predicted = item["predicted"]
        if predicted:
            text += f", model: {predicted['label']} {predicted['confidence']:.0%}"
        self.lblItem.setText(text)
        if answer is None:
            return

        font = QFont(box.font())
        font.setBold(True)
        suggestions = answer["suggestions"]
        for i, suggestion in enumerate(suggestions):
            box.insertItem(i, suggestion["label"], suggestion["label"])
            box.setItemData(i, font, Qt.ItemDataRole.FontRole)
            box.setItemData(i, QBrush(COLOR_SUGGESTION), Qt.ItemDataRole.ForegroundRole)
            source = (
                "one of your corrections" if suggestion["from_user"] else "a known sign"
            )
            box.setItemData(
                i,
                f"Looks like {source} (similarity {suggestion['similarity']:.2f})",
                Qt.ItemDataRole.ToolTipRole,
            )
        if suggestions:
            box.insertSeparator(len(suggestions))
        box.suggestion_count = len(suggestions)
        # The best suggestion, or else what the item is now
        if suggestions:
            box.setCurrentIndex(0)
        else:
            box.setCurrentIndex(box.findData(answer["current"]))

    def set_label(self):
        label = self.cmbLabel.currentData() or self.cmbLabel.currentText().strip()
        self.send_set_item("label", label)

    def send_set_item(self, action, label=None):
        if self.selected_item() is None:
            return
        id, area, number = self.selected
        content = {
            "id": id,
            "page_area": area,
            "item": number,
            "action": action,
            "remember": self.chkRemember.isChecked(),
            # The options are the client's: the same as for RECOGNIZE
            "autofill": self.chkAutofill.isChecked(),
            "lyrics": self.chkLyrics.isChecked(),
        }
        if label is not None:
            content["label"] = label
        self.send(Request.SET_ITEM, content)

    # ---- brushes -------------------------------------------------------

    def current_id(self):
        item = self.lstImages.currentItem()
        return None if item is None else item.data(Qt.ItemDataRole.UserRole)

    def on_brush_changed(self, name):
        self.rawView.set_painting(self.paint if name in BRUSHES else None)

    def paint(self, point, starts):
        """A stroke on the raw image: `point` is None when it ends."""
        id = self.current_id()
        raw = self.images.get((id, "raw"))
        if raw is None:
            if starts:
                self.log("request the raw image first, to paint on it")
            return
        if point is None:
            self.last_point = None
            if self.chkLive.isChecked() and id in self.masks:
                self.send_preprocess([id])
            return

        if id not in self.masks:
            size = raw[0][1].size()
            mask = QImage(size, QImage.Format.Format_Grayscale8)
            mask.fill(0)
            shown = QImage(size, QImage.Format.Format_ARGB32_Premultiplied)
            shown.fill(Qt.GlobalColor.transparent)
            self.masks[id] = [mask, shown]
        mask, shown = self.masks[id]

        value = BRUSHES[self.cmbBrush.currentText()]
        start = point if starts or self.last_point is None else self.last_point
        self.last_point = point
        for image, color in (
            (mask, QColor(value, value, value)),
            (shown, BRUSH_COLORS.get(value, QColor(0, 0, 0, 0))),
        ):
            painter = QPainter(image)
            # A stroke replaces what is under it, like the app's brushes
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
            pen = QPen(color, self.spnBrush.value())
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            if start == point:
                painter.drawPoint(QPointF(point))  # a line of no length is nothing
            else:
                painter.drawLine(QPointF(start), QPointF(point))
            painter.end()
        self.rawView.set_overlay(shown)

    def clear_mask(self):
        if self.masks.pop(self.current_id(), None) is not None:
            self.rawView.set_overlay(None)
            if self.chkLive.isChecked():
                self.send_preprocess([self.current_id()])

    def selected_ids(self):
        return [
            i.data(Qt.ItemDataRole.UserRole) for i in self.lstImages.selectedItems()
        ]

    def on_loaded(self, answer):
        """Adds what was loaded to the list, and selects it."""
        self.lstImages.clearSelection()
        for image in answer.json["images"]:
            self.lstImages.setCurrentItem(self.list_item(image))
        for image in answer.json["images"]:
            self.list_item(image).setSelected(True)

    def on_list(self, answer):
        ids = {image["id"] for image in answer.json["images"]}
        for row in reversed(range(self.lstImages.count())):
            if self.lstImages.item(row).data(Qt.ItemDataRole.UserRole) not in ids:
                self.lstImages.takeItem(row)
        for image in answer.json["images"]:
            self.list_item(image)

    def list_item(self, image):
        """The image's line in the list, with its text up to date."""
        for row in range(self.lstImages.count()):
            item = self.lstImages.item(row)
            if item.data(Qt.ItemDataRole.UserRole) == image["id"]:
                break
        else:
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, image["id"])
            self.lstImages.addItem(item)

        text = f"{image['id']}: {image['filename'] or '(no file name)'}"
        if image["page"] is not None:
            text += f", page {image['page']}"
        if image["preprocessed"]:
            text += " ✓"
        if image["mask"]:
            text += " (mask)"
        item.setText(text)
        item.setToolTip(image["path"] or "")
        return item

    def on_images(self, answer):
        received = {}
        for about in answer.json["images"]:
            width, height, start = about["width"], about["height"], about["offset"]
            # The last number is the length of a row: Qt would expect padding
            image = QImage(
                bytes(answer.data[start : start + about["size"]]),
                width,
                height,
                width,
                QImage.Format.Format_Grayscale8,
            ).copy()
            if about["version"] == "mask":
                self.masks[about["id"]] = [image, show_mask(image)]
                continue
            key = about["id"], about["version"]
            received.setdefault(key, []).append((about, image))
        self.images.update(received)
        self.show_current()

    def show_current(self, *_):
        id = self.current_id()
        for version, label, view in (
            ("raw", self.lblRaw, self.rawView),
            ("preprocessed", self.lblPreprocessed, self.preprocessedView),
        ):
            pages = self.images.get((id, version), [])
            starts = view.show_images([image for _, image in pages])
            if version == "preprocessed":
                self.page_starts = [(about, x) for (about, _), x in zip(pages, starts)]
            if version == "preprocessed" and self.chkBoxes.isChecked():
                for (about, _), x in zip(pages, starts):
                    page = self.recognized.get((id, about["page_area"]))
                    if page is not None:
                        view.draw_page(
                            page,
                            x,
                            self.spnMinConfidence.value(),
                            self.chkLines.isChecked(),
                            self.chkUnclassified.isChecked(),
                        )
                    groups = self.grouped.get((id, about["page_area"]))
                    if groups is not None and self.chkGroups.isChecked():
                        view.draw_groups(groups, x)
                    item = self.selected_item()
                    if item is not None and self.selected[:2] == (
                        id,
                        about["page_area"],
                    ):
                        view.draw_selected(item["box"], x)
            if not pages:
                label.setText(f"{version}: not requested yet")
                continue
            about = pages[0][0]
            text = f"{version} {id}, {about['width']} × {about['height']}"
            if about.get("deskew_angle") is not None:
                text += f", turned by {about['deskew_angle']:.2f}°"
            found = [self.recognized.get((id, a["page_area"])) for a, _ in pages]
            if version == "preprocessed" and all(found):
                items = [item for page in found for item in page["items"]]
                lyrics = sum(item["kind"] == "lyric" for item in items)
                text += f", {len(items) - lyrics} signs, {lyrics} removed as text"
                groups = [self.grouped.get((id, a["page_area"])) for a, _ in pages]
                if all(g is not None for g in groups):
                    text += f", {sum(len(g) for g in groups)} groups"
            label.setText(text)
        if id in self.masks:
            self.rawView.set_overlay(self.masks[id][1])

    # ---- log -----------------------------------------------------------

    def log(self, text):
        self.txtLog.appendPlainText(text)

    def log_message(self, arrow, name, message):
        stream = io.BytesIO()
        write_message(stream, message)
        self.log(f"{arrow} {name}, id {message.id}")
        self.log(f"  header  {stream.getvalue()[:HEADER.size].hex(' ')}")
        if message.json:
            text = json.dumps(message.json, ensure_ascii=False)
            if len(text) > LOG_JSON_LENGTH:
                text = f"{text[:LOG_JSON_LENGTH]} … ({len(text)} characters)"
            self.log(f"  json    {text}")
        if message.data:
            start = message.data[:16].hex(" ")
            self.log(f"  data    {len(message.data)} bytes: {start} …")

    def on_log_output(self):
        text = self.process.readAllStandardError().data().decode("utf-8", "replace")
        for line in text.splitlines():
            self.log(f"  stderr  {line}")

    def closeEvent(self, event):
        if self.is_running():
            # The app stops by itself when its stdin is closed
            self.process.closeWriteChannel()
            self.process.waitForFinished(5000)
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication([])
    menu = TestMenu()
    menu.show()
    sys.exit(app.exec())

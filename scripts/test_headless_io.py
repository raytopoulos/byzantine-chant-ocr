"""
Test menu for the headless mode

Starts the app with --headless, as an external program would, and has a button
for each message. The log shows what goes through the pipes. An opened image is
shown next to the preprocessed one that the app sends back.
See docs/headless-protocol.md.

Usage: python test_headless_io.py
"""

import io
import json
import sys
import time
from pathlib import Path

from PySide6.QtCore import QBuffer, QProcess, Qt
from PySide6.QtGui import QFontDatabase, QImage, QImageReader, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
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

PING_JSON = {"text": "Άξιον εστί"}
PING_DATA = bytes(range(256))  # every byte value, to see that none is changed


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

    def show_image(self, image):
        """None clears it."""
        self.scene().clear()
        if image is not None:
            item = self.scene().addPixmap(QPixmap.fromImage(image))
            item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
            self.scene().setSceneRect(item.boundingRect())
        self.fit()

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


def read_image(data):
    """Like QImage.fromData, but turns photos the right way up, as the app does."""
    buffer = QBuffer()
    buffer.setData(data)
    buffer.open(QBuffer.OpenModeFlag.ReadOnly)
    reader = QImageReader(buffer)
    reader.setAutoTransform(True)
    return reader.read()


class TestMenu(QWidget):
    __test__ = False  # not for pytest

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Headless test menu")
        self.resize(1100, 850)

        self.image_data = None  # the contents of the opened file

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

        self.btnOpen = QPushButton("Open image…")
        self.btnOpen.clicked.connect(self.choose_image)
        self.btnPreprocess = QPushButton("Preprocess")
        self.btnPreprocess.clicked.connect(self.send_preprocess)

        # The same options as in the app's own menu
        self.chkDeskew = QCheckBox("Deskew")
        self.spnDeskew = QSpinBox()
        self.spnDeskew.setRange(1, 90)
        self.spnDeskew.setValue(5)
        self.chkDespeckle = QCheckBox("Despeckle")
        self.cmbDespeckle = QComboBox()
        self.cmbDespeckle.addItems(["3", "5", "7", "9"])
        self.chkClose = QCheckBox("Close Holes")
        self.spnClose = QSpinBox()
        self.spnClose.setRange(2, 99)

        self.sentView = ImageView()
        self.receivedView = ImageView()
        self.lblSent = QLabel("No image")
        self.lblReceived = QLabel()

        self.txtLog = QPlainTextEdit()
        self.txtLog.setReadOnly(True)
        self.txtLog.setFont(
            QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        )

        buttons = QHBoxLayout()
        for button in (self.btnHello, self.btnPing, self.btnShutdown):
            buttons.addWidget(button)
        buttons.addStretch()
        buttons.addWidget(self.lblStatus)

        options = QHBoxLayout()
        options.addWidget(self.btnOpen)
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
        options.addWidget(self.btnPreprocess)
        options.addStretch()

        images = QSplitter()
        for label, view in (
            (self.lblSent, self.sentView),
            (self.lblReceived, self.receivedView),
        ):
            side = QWidget()
            column = QVBoxLayout(side)
            column.setContentsMargins(0, 0, 0, 0)
            column.addWidget(label)
            column.addWidget(view, 1)
            images.addWidget(side)
        images.setSizes([1, 1])

        parts = QSplitter(Qt.Orientation.Vertical)
        parts.addWidget(images)
        parts.addWidget(self.txtLog)
        parts.setSizes([600, 200])

        layout = QVBoxLayout(self)
        layout.addLayout(buttons)
        layout.addLayout(options)
        layout.addWidget(parts, 1)

        self.start_app()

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

        # One at a time, so that the two images always belong together
        waiting = any(
            request == Request.PREPROCESS for request, _ in self.sent.values()
        )
        self.btnOpen.setEnabled(not waiting)
        self.btnPreprocess.setEnabled(not waiting and self.image_data is not None)

    def on_finished(self, exit_code, _):
        self.log(f"the app stopped with exit code {exit_code}")
        for request, _ in self.sent.values():
            self.log(f"no answer to {request.name}")
            if request == Request.PREPROCESS:
                self.lblReceived.setText("The app stopped without an answer")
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

        if request == Request.PING and answer.type == Response.OK:
            same = answer.json == PING_JSON and answer.data == PING_DATA
            self.log("  came back unchanged" if same else "  CAME BACK DIFFERENT")
        elif request == Request.PREPROCESS:
            self.on_preprocessed(answer)
        self.update_status()

    # ---- preprocessing -------------------------------------------------

    def choose_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open image",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp)",
        )
        if path:
            self.open_image(path)

    def open_image(self, path):
        try:
            data = Path(path).read_bytes()
        except OSError as e:
            self.log(f"can't open the image: {e}")
            return
        image = read_image(data)
        if image.isNull():
            self.log(f"not an image that can be shown: {path}")
            return

        self.image_data = data
        self.sentView.show_image(image)
        self.lblSent.setText(f"{Path(path).name}, {image.width()} × {image.height()}")
        self.receivedView.show_image(None)
        self.lblReceived.setText("Not preprocessed yet")
        self.update_status()

    def send_preprocess(self):
        options = {
            "deskew": self.chkDeskew.isChecked(),
            "deskew_max_angle": self.spnDeskew.value(),
            "despeckle": self.chkDespeckle.isChecked(),
            "despeckle_size": int(self.cmbDespeckle.currentText()),
            "close": self.chkClose.isChecked(),
            "close_size": self.spnClose.value(),
        }
        self.lblReceived.setText("Preprocessing…")
        self.send(Request.PREPROCESS, {"options": options}, self.image_data)

    def on_preprocessed(self, answer):
        if answer.type != Response.OK:
            self.receivedView.show_image(None)
            self.lblReceived.setText(f"Error: {answer.json['message']}")
            return

        width, height = answer.json["width"], answer.json["height"]
        # The last argument is the length of a row: Qt would expect padding
        image = QImage(
            bytes(answer.data), width, height, width, QImage.Format.Format_Grayscale8
        )
        self.receivedView.show_image(image)
        text = f"Preprocessed, {width} × {height}"
        if answer.json["deskew_angle"] is not None:
            text += f", turned by {answer.json['deskew_angle']:.2f}°"
        self.lblReceived.setText(text)

    # ---- log -----------------------------------------------------------

    def log(self, text):
        self.txtLog.appendPlainText(text)

    def log_message(self, arrow, name, message):
        stream = io.BytesIO()
        write_message(stream, message)
        self.log(f"{arrow} {name}, id {message.id}")
        self.log(f"  header  {stream.getvalue()[:HEADER.size].hex(' ')}")
        if message.json:
            self.log(f"  json    {json.dumps(message.json, ensure_ascii=False)}")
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

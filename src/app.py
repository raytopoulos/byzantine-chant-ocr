import argparse
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import pymupdf
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

import autofill
import headless
import lyrics
import page_edits
from analysis_models import Analysis
from corrections_memory import CorrectionsMemory, create_missing_files
from detection_viewer import (
    CHOICE_IGNORE,
    VIEW_INPUT,
    VIEW_PREPROCESSED,
    VIEW_RESULTS,
    DetectionViewer,
)
from image_store import ImageStore, StoreError, read_image
from interpretation_options import InterpretationOptions
from item_panel import ItemPanel
from model import load_onnx_model
from model_downloader import download_latest_model
from model_metadata import load_metadata

# interpret_page_analysis comes through ocr: importing the interpretation
# module first would hit its circular import with ocr
from ocr import (
    PreprocessOptions,
    classify,
    interpret_page_analysis,
    load_pdf_sources,
    preprocess_source,
    process_image,
    process_pdf,
    recognize_page,
    save_analysis,
    write_analysis_to_stream,
)
from page_mask import fit_mask
from tesseract import TesseractMissing, load_tesseract
from version import __version__

STEP_INPUT, STEP_PREPROCESSED, STEP_RESULTS = 1, 2, 3

STEP_TITLES = {
    STEP_INPUT: "Load",
    STEP_PREPROCESSED: "Preprocess",
    STEP_RESULTS: "Recognize",
}

STEP_HINTS = {
    STEP_INPUT: "Select a file and pages. Drag the crop box or paint masks if "
    "needed, then press Next.",
    STEP_PREPROCESSED: "Check the black-and-white page. Paint masks to fix it: "
    "each stroke reprocesses the page. Then press Run OCR.",
    STEP_RESULTS: "Click a box or red region to check or correct it, then Save. "
    "Painting a mask goes back to step 2.",
}


class PreprocessThread(QThread):
    """
    Step 2: preprocesses input pages (everything before recognition).

    `sources` caches the input pages at OCR resolution by page index, so
    reprocessing after a brush stroke does not render the PDF again.
    `deskew_angles` maps a page index to angles to reuse (see
    ocr.preprocess_source). The result is `self.pages`: page index -> list
    of PageAnalysis.

    The input pages and the results are saved in `images`, an ImageStore.
    `image_ids` maps page indices to the ids they got there. If saving fails,
    `store_error` tells why; the OCR works without it.
    """

    error = Signal(str)
    finished = Signal()

    def __init__(
        self,
        infile_path,
        indices,
        preprocess_options,
        split_lr,
        crop,
        masks,
        sources,
        images,
        image_ids,
        deskew_angles=None,
    ):
        super().__init__()
        self.infile_path = infile_path
        self.indices = list(indices)
        self.preprocess_options = preprocess_options
        self.split_lr = split_lr
        self.crop = crop
        self.masks = masks
        self.sources = dict(sources)
        self.images = images
        self.image_ids = dict(image_ids)
        self.store_error = None
        self.deskew_angles = deskew_angles or {}
        self.pages = {}

    def run(self):
        try:
            is_pdf = self.infile_path.endswith(".pdf")
            missing = [i for i in self.indices if i not in self.sources]
            if missing:
                if is_pdf:
                    for i, image in load_pdf_sources(self.infile_path, missing):
                        self.sources[i] = image
                else:
                    image = read_image(self.infile_path)
                    if image is None:
                        raise ValueError(f"Can't read {self.infile_path}")
                    self.sources[0] = image

            for i in self.indices:
                if i not in self.sources:
                    continue  # out of range
                self.pages[i] = preprocess_source(
                    self.sources[i],
                    i,
                    self.preprocess_options,
                    split_lr=self.split_lr,
                    crop=self.crop,
                    mask=self.masks.get(i),
                    original_page_num=i + 1 if is_pdf else None,
                    deskew_angles=self.deskew_angles.get(i),
                )
                self.save_images(i, i + 1 if is_pdf else None)

            self.finished.emit()
        except:
            self.error.emit(traceback.format_exc())

    def save_images(self, index, page_num):
        if self.images is None:
            return
        pages = self.pages[index]
        try:
            id = self.image_ids.get(index)
            if id not in self.images.entries:
                entry, _ = self.images.add(
                    self.sources[index], self.infile_path, page_num
                )
                id = self.image_ids[index] = entry["id"]
            mask = self.masks.get(index)
            if mask is not None:
                mask = fit_mask(mask, self.sources[index].shape)
            self.images.save_preprocessed(
                id,
                [(p.page_area, p.preprocessed_image, p.transform) for p in pages],
                mask,
            )
            for page in pages:
                page.image_id = id
        except (StoreError, OSError) as e:
            self.store_error = str(e)


class RecognizeThread(QThread):
    """Step 3: loads the model and recognizes the given preprocessed pages."""

    error = Signal(str)
    finished = Signal()

    def __init__(
        self, pages, model_path, classes_path, use_latest_model, interpretation_options
    ):
        super().__init__()
        self.pages = pages
        self.model_path = model_path
        self.classes_path = classes_path
        self.use_latest_model = use_latest_model
        self.interpretation_options = interpretation_options
        self.model = None
        self.metadata = None

    def run(self):
        try:
            if self.use_latest_model:
                model_dir = get_model_dir()
                self.classes_path = str(model_dir / "latest" / "metadata.json")
                self.model_path = str(model_dir / "latest" / "current_model.onnx")

                if not os.path.exists(self.classes_path) or not os.path.exists(
                    self.model_path
                ):
                    download_latest_model(model_dir / "latest")

            self.metadata = load_metadata(self.classes_path)
            self.model = load_onnx_model(self.model_path)

            for page in self.pages:
                recognize_page(
                    page, self.model, self.metadata, self.interpretation_options
                )
                page.recognized = True

            self.finished.emit()
        except:
            self.error.emit(traceback.format_exc())


class LyricsThread(QThread):
    """Reads syllables, given as (page, boxes), with Tesseract."""

    error = Signal(str)
    finished = Signal()

    def __init__(self, syllables, reader):
        super().__init__()
        self.syllables = syllables
        self.reader = reader
        self.readings = []

    def run(self):
        try:
            self.readings = lyrics.read(self.syllables, self.reader)
            self.finished.emit()
        except:
            self.error.emit(traceback.format_exc())


class UpdateModelThread(QThread):
    error = Signal(str)
    finished = Signal(str)

    def __init__(self, path):
        super().__init__()
        self.path = path

    def run(self):
        try:
            tag = download_latest_model(self.path)
            self.finished.emit(tag)
        except:
            self.error.emit(traceback.format_exc())


class MyWidget(QWidget):
    def __init__(self):
        super().__init__()

        self.infile_path = ""

        self.btnSelectInput = QPushButton("Select Input")
        self.btnSelectInput.clicked.connect(self.choose_input_file)
        self.lblSelectInput = QLabel("No file selected")
        self.layoutSelectInput = QHBoxLayout()
        self.layoutSelectInput.addWidget(self.btnSelectInput)
        self.layoutSelectInput.addWidget(self.lblSelectInput)

        self.chkUseLatestModel = QCheckBox("Use Latest Model", self)
        self.chkUseLatestModel.setChecked(True)
        self.chkUseLatestModel.stateChanged.connect(self.toggle_use_latest_model)
        self.btnUpdateModel = QPushButton("Check for Model Updates")
        self.btnUpdateModel.clicked.connect(self.update_model)

        self.chkUseMemory = QCheckBox("Use Corrections Memory", self)
        self.chkUseMemory.setChecked(True)
        self.chkUseMemory.setToolTip(
            "Remember the labels you set by hand, lyric text included, and\n"
            "suggest them (in red) for signs that look alike.\n"
            "They are written to disk when you press Save….\n"
            "Off: only the model is used, and nothing is remembered."
        )
        self.chkUseMemory.toggled.connect(self.on_use_memory_toggled)

        self.chkAutofill = QCheckBox("Autofill Memory", self)
        self.chkAutofill.setToolTip(
            "Use the labels of your corrections right away for signs that look\n"
            "like them, on every page, instead of only suggesting them.\n"
            "Filled-in labels are not remembered as corrections.\n"
            "Turn it off to undo them."
        )
        self.chkAutofill.toggled.connect(self.refresh_autofill)
        self.layoutAutofill = QHBoxLayout()
        self.layoutAutofill.setContentsMargins(20, 0, 0, 0)
        self.layoutAutofill.addWidget(self.chkAutofill)

        self.btnSelectModel = QPushButton("Select Model")
        self.btnSelectModel.clicked.connect(self.choose_model)
        self.txtSelectModel = QLineEdit("current_model.onnx")
        self.txtSelectModel.setEnabled(False)
        self.layoutSelectModel = QHBoxLayout()
        self.layoutSelectModel.addWidget(self.btnSelectModel)
        self.layoutSelectModel.addWidget(self.txtSelectModel)
        self.widgetSelectModel = QWidget()
        self.widgetSelectModel.setLayout(self.layoutSelectModel)
        self.widgetSelectModel.setVisible(False)

        self.btnSelectMetadata = QPushButton("Select Metadata")
        self.btnSelectMetadata.clicked.connect(self.choose_metadata)
        self.txtSelectMetadata = QLineEdit("metadata.json")
        self.txtSelectMetadata.setEnabled(False)
        self.layoutSelectMetadata = QHBoxLayout()
        self.layoutSelectMetadata.addWidget(self.btnSelectMetadata)
        self.layoutSelectMetadata.addWidget(self.txtSelectMetadata)
        self.widgetSelectMetadata = QWidget()
        self.widgetSelectMetadata.setLayout(self.layoutSelectMetadata)
        self.widgetSelectMetadata.setVisible(False)

        self.lblPages = QLabel("Pages")
        self.txtPages = QLineEdit()
        self.txtPages.setText("N/A")
        self.txtPages.setEnabled(False)
        self.txtPages.editingFinished.connect(self.preview_first_page_in_range)
        self.layoutPages = QHBoxLayout()
        self.layoutPages.addWidget(self.lblPages)
        self.layoutPages.addWidget(self.txtPages)

        self.chkTwoPageSpread = QCheckBox("Two-Page Spread", self)

        self.layoutDeskew = QHBoxLayout()
        self.chkDeskew = QCheckBox("Deskew", self)
        self.lblDeskew = QLabel("max deg")
        self.spnDeskew = QSpinBox(self)
        self.spnDeskew.setMinimumWidth(50)
        self.spnDeskew.setValue(5)
        self.spnDeskew.setMinimum(1)
        self.spnDeskew.setMaximum(90)
        self.layoutDeskew.addWidget(self.chkDeskew)
        self.layoutDeskew.addStretch()
        self.layoutDeskew.addWidget(self.lblDeskew)
        self.layoutDeskew.addWidget(self.spnDeskew)

        self.layoutDespeckle = QHBoxLayout()
        self.chkDespeckle = QCheckBox("Despeckle", self)
        self.lblDespeckle = QLabel("k-size")
        self.cmbDespeckle = QComboBox(self)
        self.cmbDespeckle.setMinimumWidth(50)
        self.cmbDespeckle.addItems(["3", "5", "7", "9"])
        self.cmbDespeckle.setCurrentText("3")
        self.layoutDespeckle.addWidget(self.chkDespeckle)
        self.layoutDespeckle.addStretch()
        self.layoutDespeckle.addWidget(self.lblDespeckle)
        self.layoutDespeckle.addWidget(self.cmbDespeckle)

        default_interpretation = InterpretationOptions()

        self.layoutMinConfidence = QHBoxLayout()
        self.lblMinConfidence = QLabel("Min confidence")
        self.spnMinConfidence = self.make_confidence_spinbox(
            default_interpretation.min_confidence_threshold
        )
        self.spnMinConfidence.setToolTip(
            "Detections at or below this confidence are ignored\n"
            "when the neumes are assembled into notes."
        )
        # Recolor the preview right away; the notes update on the next Go
        self.spnMinConfidence.valueChanged.connect(
            lambda value: self.viewer.set_min_confidence(value)
        )
        self.layoutMinConfidence.addWidget(self.lblMinConfidence)
        self.layoutMinConfidence.addStretch()
        self.layoutMinConfidence.addWidget(self.spnMinConfidence)

        self.layoutMartyriaConfidence = QHBoxLayout()
        self.lblMartyriaConfidence = QLabel("Martyria confidence")
        self.spnMartyriaConfidence = self.make_confidence_spinbox(
            default_interpretation.martyria_confidence_threshold
        )
        self.spnMartyriaConfidence.setToolTip(
            "A martyria (or a fthora that could be a martyria) must be\n"
            "above this confidence to be treated as a martyria."
        )
        self.layoutMartyriaConfidence.addWidget(self.lblMartyriaConfidence)
        self.layoutMartyriaConfidence.addStretch()
        self.layoutMartyriaConfidence.addWidget(self.spnMartyriaConfidence)

        self.layoutClose = QHBoxLayout()
        self.chkClose = QCheckBox("Close Holes", self)
        self.lblClose = QLabel("k-size")
        self.spnClose = QSpinBox(self)
        self.spnClose.setMinimumWidth(50)
        self.spnClose.setValue(2)
        self.spnClose.setMinimum(2)
        self.layoutClose.addWidget(self.chkClose)
        self.layoutClose.addStretch()
        self.layoutClose.addWidget(self.lblClose)
        self.layoutClose.addWidget(self.spnClose)

        self.chkTesseract = QCheckBox("Detect Lyrics with Tesseract", self)
        self.chkTesseract.setToolTip(
            "Read the text in the red boxes after OCR, and show it with its\n"
            "confidence. Save… also writes it to lyrics.json, in the folder\n"
            "with the corrections.\n"
            "Needs Tesseract to be installed separately."
        )
        self.chkTesseract.toggled.connect(self.on_tesseract_toggled)

        self.pdf_doc = None
        self.viewer = DetectionViewer()
        self.viewer.setMinimumWidth(500)
        self.viewer.min_confidence = self.spnMinConfidence.value()
        self.viewer.on_masks_changed = self.on_masks_changed
        self.viewer.on_edited = self.on_edited

        self.itemPanel = ItemPanel(self.viewer)
        self.itemPanel.suggest = self.suggest_labels
        self.viewer.on_selection_changed = self.itemPanel.show_selection
        self.viewer.on_corrected = self.remember_correction

        # Preprocessing changes rerun step 2 live while it is shown
        for signal in (
            self.chkDeskew.toggled,
            self.spnDeskew.valueChanged,
            self.chkDespeckle.toggled,
            self.cmbDespeckle.currentIndexChanged,
            self.chkClose.toggled,
            self.spnClose.valueChanged,
        ):
            signal.connect(self.on_preprocess_option_changed)

        # Steps: 1 input, 2 preprocessed, 3 results
        self.step = STEP_INPUT
        self.sources = {}  # page index -> greyscale page at OCR resolution
        self.images = None  # ImageStore, if images.json can be used
        self.image_ids = {}  # page index -> its id in there
        self.store_error = None  # the last one that was shown
        self.pages = []  # preprocessed (and later recognized) pages
        self.pages_key = None  # what the pages were made from
        self.pages_options = None  # preprocessing options they were made with
        self.dirty_sources = set()  # pages whose masks changed in step 1
        self.worker = None
        self.pending_reprocess = set()
        self.model = None
        self.metadata = None
        self.reference_path = None  # known embeddings, next to the model
        self.memory = None  # CorrectionsMemory, once there is a model
        self.tesseract = None  # while it is turned on

        self.lblStep = QLabel()
        self.lblStep.setStyleSheet("font-weight: bold; font-size: 11pt")
        self.lblStepHint = QLabel()
        self.lblStepHint.setWordWrap(True)

        self.btnBack = QPushButton("‹ Back", self)
        self.btnBack.clicked.connect(self.back)
        self.btnNext = QPushButton("Next ›", self)
        self.btnNext.setEnabled(False)
        self.btnNext.clicked.connect(self.next)
        self.layoutSteps = QHBoxLayout()
        self.layoutSteps.addWidget(self.btnBack)
        self.layoutSteps.addWidget(self.btnNext)

        self.btnSave = QPushButton("Save…", self)
        self.btnSave.setToolTip(
            "Save the results as a .byzocr file, with your corrections.\n"
            "The notes are rebuilt with the current confidence settings,\n"
            "so the file matches the preview."
        )
        self.btnSave.clicked.connect(self.save)

        # Controls on the left, page preview on the right
        self.controls = QWidget()
        self.controls.setFixedWidth(340)
        self.controlsLayout = QVBoxLayout(self.controls)
        self.controlsLayout.setContentsMargins(0, 0, 0, 0)
        self.controlsLayout.addWidget(self.lblStep)
        self.controlsLayout.addWidget(self.lblStepHint)
        self.controlsLayout.addLayout(self.layoutSelectInput)
        self.controlsLayout.addLayout(self.layoutPages)
        self.controlsLayout.addWidget(self.chkTwoPageSpread)
        self.controlsLayout.addLayout(self.layoutDeskew)
        self.controlsLayout.addLayout(self.layoutDespeckle)
        self.controlsLayout.addLayout(self.layoutClose)
        self.controlsLayout.addWidget(self.chkTesseract)
        self.controlsLayout.addLayout(self.layoutMinConfidence)
        self.controlsLayout.addLayout(self.layoutMartyriaConfidence)
        self.controlsLayout.addWidget(self.chkUseMemory)
        self.controlsLayout.addLayout(self.layoutAutofill)
        self.controlsLayout.addWidget(self.chkUseLatestModel)
        self.controlsLayout.addWidget(self.btnUpdateModel)
        self.controlsLayout.addWidget(self.widgetSelectModel)
        self.controlsLayout.addWidget(self.widgetSelectMetadata)
        self.controlsLayout.addWidget(self.itemPanel)
        self.controlsLayout.addStretch()
        self.controlsLayout.addLayout(self.layoutSteps)
        self.controlsLayout.addWidget(self.btnSave)

        self.layout = QHBoxLayout(self)
        self.layout.addWidget(self.controls)
        self.layout.addWidget(self.viewer, stretch=1)

        self.update_step_ui()

    def make_confidence_spinbox(self, value):
        spinbox = QDoubleSpinBox(self)
        spinbox.setRange(0.0, 1.0)
        spinbox.setSingleStep(0.05)
        spinbox.setDecimals(2)
        spinbox.setMinimumWidth(70)
        spinbox.setValue(value)
        return spinbox

    def choose_input_file(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Open File",
            dir=str(Path.home()),
            filter=(
                "PDF and Images (*.pdf "
                "*.bmp *.dib *.gif *.jpeg *.jpg *.jpe *.jp2 *.png *.webp *.avif "
                "*.pbm *.pgm *.ppm *.pxm *.pnm *.pfm *.sr *.ras *.tiff *.tif *.exr *.hdr *.pic)"
            ),
        )

        if len(filepath) > 0:
            self.lblSelectInput.setText(os.path.basename(filepath))
            self.infile_path = filepath

            # Results of the previous input no longer apply
            self.sources = {}
            self.image_ids = {}
            self.pages = []
            self.pages_key = None
            self.dirty_sources = set()
            self.step = STEP_INPUT
            self.discard_unsaved_corrections()

            if self.pdf_doc is not None:
                self.pdf_doc.close()
                self.pdf_doc = None

            if filepath.endswith(".pdf"):
                self.pdf_doc = pymupdf.open(filepath)
                self.page_count = len(self.pdf_doc)
                self.txtPages.setText(f"1-{self.page_count}")
                self.txtPages.setEnabled(True)
            else:
                self.txtPages.setEnabled(False)
                self.txtPages.setText(f"N/A")

            self.preview_input()
            self.update_step_ui()

    def preview_input(self):
        """Shows the selected input, as loaded, in the preview panel."""
        if self.pdf_doc is not None:
            doc = self.pdf_doc

            def load_pdf_page(index):
                # A lower DPI than OCR uses (300) keeps page flipping fast
                pix = doc.load_page(index).get_pixmap(
                    dpi=150, colorspace=pymupdf.csGRAY, alpha=False
                )
                image = np.frombuffer(pix.samples, dtype=np.uint8)
                return image.reshape((pix.height, pix.stride))[:, : pix.width]

            titles = [f"Page {i + 1}" for i in range(len(doc))]
            self.viewer.show_source(titles, load_pdf_page)
            self.preview_first_page_in_range()
        else:
            path = self.infile_path
            self.viewer.show_source(
                [os.path.basename(path)], lambda _: read_image(path)
            )

    def preview_first_page_in_range(self):
        """Jumps the preview to the first page of the entered page range."""
        try:
            page_range = self.parse_page_range(self.txtPages.text())
        except ValueError:
            return
        if page_range:
            self.viewer.select_source_page(page_range[0])

    def choose_metadata(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Open File", dir=str(Path.home()), filter="JSON (*.json)"
        )

        if len(filepath) > 0:
            self.txtSelectMetadata.setText(filepath)

    def choose_model(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Open File", dir=str(Path.home()), filter="ONNX Model (*.onnx)"
        )

        if len(filepath) > 0:
            self.txtSelectModel.setText(filepath)

    # ---- steps ---------------------------------------------------------

    def update_step_ui(self):
        step = self.step
        busy = self.worker is not None
        has_input = bool(self.infile_path)

        self.lblStep.setText(f"Step {step} of 3 · {STEP_TITLES[step]}")
        self.lblStepHint.setText(STEP_HINTS[step])

        self.btnBack.setEnabled(step > STEP_INPUT and not busy)
        self.btnNext.setEnabled(has_input and step < STEP_RESULTS and not busy)
        self.btnNext.setText("Run OCR ›" if step == STEP_PREPROCESSED else "Next ›")
        self.btnSave.setVisible(step == STEP_RESULTS)
        self.btnSave.setEnabled(step == STEP_RESULTS and not busy)
        self.itemPanel.setVisible(step == STEP_RESULTS)

        # What the pages are made from is chosen in step 1; preprocessing
        # can still be tuned in step 2, where it reprocesses live.
        in_input = step == STEP_INPUT and not busy
        self.btnSelectInput.setEnabled(in_input)
        self.txtPages.setEnabled(in_input and self.infile_path.endswith(".pdf"))
        self.chkTwoPageSpread.setEnabled(in_input)
        tuning = step in (STEP_INPUT, STEP_PREPROCESSED)
        for w in (
            self.chkDeskew,
            self.spnDeskew,
            self.chkDespeckle,
            self.cmbDespeckle,
            self.chkClose,
            self.spnClose,
        ):
            w.setEnabled(tuning)
        for w in (
            self.chkTesseract,
            self.chkUseMemory,
            self.chkAutofill,
            self.chkUseLatestModel,
            self.btnUpdateModel,
            self.btnSelectMetadata,
            self.btnSelectModel,
        ):
            w.setEnabled(not busy)

    def current_preprocess_options(self):
        options = PreprocessOptions()
        options.deskew = self.chkDeskew.isChecked()
        options.despeckle = self.chkDespeckle.isChecked()
        options.close = self.chkClose.isChecked()
        options.despeckle_kernel_size = int(self.cmbDespeckle.currentText())
        options.close_kernel_size = self.spnClose.value()
        options.deskew_max_angle = self.spnDeskew.value()
        return options

    @staticmethod
    def options_key(options):
        return (
            options.deskew,
            options.deskew_max_angle,
            options.despeckle,
            options.despeckle_kernel_size,
            options.close,
            options.close_kernel_size,
        )

    def page_indices(self):
        """Zero-based input pages to process, or None if the range is invalid."""
        if not self.infile_path.endswith(".pdf"):
            return [0]
        try:
            return self.parse_page_range(self.txtPages.text())
        except ValueError:
            return None

    def input_key(self, indices):
        return (
            self.infile_path,
            tuple(indices),
            self.chkTwoPageSpread.isChecked(),
            self.viewer.crop(),
        )

    def next(self):
        if self.step == STEP_INPUT:
            self.next_to_preprocessed()
        elif self.step == STEP_PREPROCESSED:
            self.next_to_results()

    def back(self):
        if self.worker is not None and self.worker.isRunning():
            return
        if self.step == STEP_RESULTS:
            self.step = STEP_PREPROCESSED
            self.viewer.show_pages(self.pages, VIEW_PREPROCESSED, self.pages_crop())
        elif self.step == STEP_PREPROCESSED:
            self.step = STEP_INPUT
            self.viewer.set_view(VIEW_INPUT)
        self.update_step_ui()

    def pages_crop(self):
        return self.pages_key[3] if self.pages_key else None

    def next_to_preprocessed(self):
        indices = self.page_indices()
        if not indices:
            QMessageBox.critical(
                self,
                "Error",
                "Could not parse the page range.",
                buttons=QMessageBox.Ok,
                defaultButton=QMessageBox.Ok,
            )
            return

        key = self.input_key(indices)
        options = self.current_preprocess_options()

        if key != self.pages_key or not self.pages:
            # New input, page range, spread or crop: process everything
            self.start_preprocess(indices, options, reuse_angles=False, key=key)
        elif self.options_key(options) != self.pages_options or self.dirty_sources:
            changed = self.options_key(options) != self.pages_options
            self.start_preprocess(
                indices if changed else sorted(self.dirty_sources),
                options,
                reuse_angles=True,
                key=key,
            )
        else:
            self.show_step(STEP_PREPROCESSED)

    def deskew_angles(self, options):
        """Angles from the current pages, if deskew settings are unchanged."""
        if self.pages_options is None or not self.pages:
            return {}
        old = self.pages_options
        if (old[0], old[1]) != (options.deskew, options.deskew_max_angle):
            return {}
        angles = {}
        for p in self.pages:
            angles.setdefault(p.source_index, []).append(p.deskew_angle)
        return angles

    def open_images(self):
        """Reads images.json, so that the pages get ids nothing else has."""
        if self.images is None:
            try:
                self.images = ImageStore(get_datadir())
            except (StoreError, OSError) as e:
                self.show_store_error(str(e))

    def show_store_error(self, msg):
        if msg is None or msg == self.store_error:
            return  # not again after every brush stroke
        self.store_error = msg
        self.display_error(
            f"The pages can't be saved:\n{msg}\n\n"
            "Recognition works as usual, but corrections and lyrics can't be "
            "remembered."
        )

    def start_preprocess(self, indices, options, reuse_angles, key, live=False):
        self.open_images()
        worker = PreprocessThread(
            self.infile_path,
            indices,
            options,
            key[2],
            key[3],
            self.viewer.page_masks(),
            self.sources,
            self.images,
            self.image_ids,
            self.deskew_angles(options) if reuse_angles else None,
        )
        worker.error.connect(self.on_worker_error)
        worker.finished.connect(
            lambda: self.on_preprocess_finished(worker, key, options, live)
        )
        self.worker = worker
        self.viewer.lblStatus.setText(
            "Reprocessing…" if live else f"Preprocessing {len(indices)} page(s)…"
        )
        self.update_step_ui()
        worker.start()

    def on_preprocess_finished(self, worker, key, options, live):
        if worker is not self.worker:
            return  # QThread emits `finished` too, after run() did
        self.sources = worker.sources
        self.image_ids = worker.image_ids
        self.worker = None
        self.show_store_error(worker.store_error)

        if live or key == self.pages_key:
            # Swap in the reprocessed pages, keeping the others (and their
            # recognition results and edits)
            for index, new_pages in worker.pages.items():
                old_pages = [p for p in self.pages if p.source_index == index]
                page_edits.carry_over(old_pages, new_pages)
                if any(p.source_index == index for p in self.pages):
                    self.viewer.replace_pages(index, new_pages)
                    self.pages = list(self.viewer.pages)
                else:
                    self.pages.extend(new_pages)
                self.dirty_sources.discard(index)
        else:
            self.pages = [p for i in sorted(worker.pages) for p in worker.pages[i]]
            self.dirty_sources = set()

        self.pages_key = key
        self.pages_options = self.options_key(options)

        if self.pending_reprocess and self.step == STEP_PREPROCESSED:
            pending = sorted(self.pending_reprocess)
            self.pending_reprocess = set()
            self.start_preprocess(
                pending,
                self.current_preprocess_options(),
                reuse_angles=True,
                key=key,
                live=True,
            )
            return

        if live:
            self.update_step_ui()
            self.viewer.render_page()
        else:
            self.show_step(STEP_PREPROCESSED)

    def request_reprocess(self, indices):
        """Reprocesses pages while step 2 is shown (after a stroke, say)."""
        if self.step != STEP_PREPROCESSED or not self.pages:
            return
        if self.worker is not None and self.worker.isRunning():
            self.pending_reprocess |= set(indices)
            return
        options = self.current_preprocess_options()
        self.start_preprocess(
            sorted(indices), options, reuse_angles=True, key=self.pages_key, live=True
        )

    def on_masks_changed(self, index, view_mode):
        if view_mode == VIEW_INPUT:
            self.dirty_sources.add(index)
            return
        if view_mode == VIEW_RESULTS:
            # The page has to be recognized again
            self.show_step(STEP_PREPROCESSED, stay=True)
        self.request_reprocess([index])

    def on_preprocess_option_changed(self, *_):
        if self.step == STEP_PREPROCESSED and self.pages:
            self.request_reprocess({p.source_index for p in self.pages})

    def next_to_results(self):
        todo = [p for p in self.pages if not p.recognized]
        if not todo and self.model is not None:
            self.show_step(STEP_RESULTS)
            return

        worker = RecognizeThread(
            todo,
            self.txtSelectModel.text(),
            self.txtSelectMetadata.text(),
            self.chkUseLatestModel.isChecked(),
            self.current_interpretation_options(),
        )
        worker.error.connect(self.on_worker_error)
        worker.finished.connect(lambda: self.on_recognize_finished(worker))
        self.worker = worker
        self.viewer.lblStatus.setText(f"Recognizing {len(todo)} page(s)…")
        self.update_step_ui()
        worker.start()

    def on_recognize_finished(self, worker):
        if worker is not self.worker:
            return  # QThread emits `finished` too, after run() did
        self.worker = None
        self.model = worker.model
        self.metadata = worker.metadata
        self.reference_path = Path(worker.model_path).parent / "reference.npz"
        if self.chkUseMemory.isChecked():
            self.open_memory()
        self.viewer.predict = lambda image: classify(
            image, self.model, self.metadata.classes
        )
        self.itemPanel.set_classes(self.metadata.classes)
        for page in worker.pages:
            page_edits.apply_carried(page, self.viewer.predict)

        if self.resume_reprocess():
            return

        self.show_step(STEP_RESULTS)
        self.refresh_autofill()

    def resume_reprocess(self):
        """Reprocesses pages that were masked while a worker was running."""
        if not self.pending_reprocess:
            return False
        pending, self.pending_reprocess = self.pending_reprocess, set()
        self.request_reprocess(pending)
        return True

    # ---- lyrics --------------------------------------------------------

    def on_tesseract_toggled(self, on):
        """Only stays on if Tesseract can be used."""
        if not on:
            self.tesseract = None
            for page in self.pages:
                page.lyrics = {}
            self.viewer.lyrics_changed()
            return
        try:
            self.tesseract = load_tesseract()
        except TesseractMissing as e:
            self.chkTesseract.setChecked(False)
            self.display_error(f"Lyrics can't be detected with Tesseract.\n\n{e}")
            return
        self.read_lyrics()

    def read_lyrics(self):
        """Reads what isn't read yet, after OCR or after boxes have changed."""
        if self.tesseract is None:
            return
        if self.worker is not None and self.worker.isRunning():
            return  # called again when it is done

        syllables = [
            (page, boxes)
            for page in self.pages
            if page.recognized
            for boxes in lyrics.update(page)
        ]
        self.viewer.lyrics_changed()
        if not syllables:
            return

        worker = LyricsThread(syllables, self.tesseract)
        worker.error.connect(lambda msg: self.on_lyrics_error(worker, msg))
        worker.finished.connect(lambda: self.on_lyrics_finished(worker))
        self.worker = worker
        self.update_step_ui()
        worker.start()

    def on_lyrics_finished(self, worker):
        if worker is not self.worker:
            return  # QThread emits `finished` too, after run() did
        self.worker = None
        for (page, boxes), readings in zip(worker.syllables, worker.readings):
            page.lyric_readings[boxes] = readings
        self.update_step_ui()
        if not self.resume_reprocess():
            self.read_lyrics()  # boxes may have changed in the meantime

    def on_lyrics_error(self, worker, msg):
        if worker is not self.worker:
            return
        self.worker = None
        self.chkTesseract.setChecked(False)
        self.update_step_ui()
        self.display_error(f"Lyrics can't be detected with Tesseract.\n\n{msg}")
        self.resume_reprocess()

    # ---- corrections memory --------------------------------------------

    def open_memory(self):
        """Loads the corrections, or moves them to the current model."""
        model = (self.model, self.metadata.model_version, self.reference_path)
        try:
            if self.memory is None:
                if self.images is None:
                    raise StoreError(self.store_error)
                self.memory = CorrectionsMemory(self.images, *model)
            elif self.memory.model is not self.model:
                self.memory.set_model(*model)
        except Exception as e:
            self.display_error(
                f"The corrections memory can't be used:\n{e}\n\n"
                "It has been turned off. Recognition works as usual."
            )
            self.chkUseMemory.setChecked(False)

    def on_use_memory_toggled(self, on):
        if on and self.model is not None:
            self.open_memory()
        self.chkAutofill.setVisible(self.chkUseMemory.isChecked())
        # Also shows or hides the suggestions for what is selected
        self.refresh_autofill()

    def refresh_autofill(self, *_):
        """Fills in or undoes labels after the memory or the option changed."""
        pages = [p for p in self.pages if p.recognized]
        on = self.memory_in_use() and self.chkAutofill.isChecked()
        count = autofill.refresh(pages, self.memory if on else None)
        self.viewer.matches_changed()
        if on and self.step == STEP_RESULTS:
            self.viewer.lblStatus.setText(f"{count} filled in from memory.")
        self.read_lyrics()

    def on_edited(self):
        status = "Edited. Press Save… to write the corrected notes."
        if self.memory_in_use() and self.chkAutofill.isChecked():
            self.refresh_autofill()
            # Short, to leave room for the legend
            status = f"Edited, {self.viewer.lblStatus.text()} Press Save…"
        else:
            self.read_lyrics()
        self.viewer.lblStatus.setText(status)

    def memory_in_use(self):
        return self.memory is not None and self.chkUseMemory.isChecked()

    def suggest_labels(self, sel, current):
        if not self.memory_in_use():
            return []
        if sel.is_region:
            rect = sel.rect
        else:
            r = sel.match.bounding_rect
            rect = (r.x, r.y, r.w, r.h)
        return self.memory.suggest(sel.page, rect, current)

    def remember_correction(self, page, match, choice, restored):
        if not self.memory_in_use():
            return
        try:
            if choice == CHOICE_IGNORE:
                # It says nothing about what the sign is, except that an
                # earlier correction of it was wrong
                id = self.memory.find_correction(page, match)
                if id is not None:
                    self.memory.remove_correction(id)
            else:
                self.memory.add_correction(page, match, choice, restored)
        except Exception as e:
            self.display_error(f"This correction could not be remembered:\n{e}")

    def discard_unsaved_corrections(self):
        """Like the edits to the notes, they are lost if they weren't saved."""
        if self.memory is None or not self.memory.unsaved:
            return
        try:
            self.memory.load()
        except Exception as e:
            self.memory = None
            self.display_error(f"The corrections memory can't be read:\n{e}")

    def show_step(self, step, stay=False):
        self.step = step
        for i, page in enumerate(self.pages):
            page.id = i
        if step == STEP_PREPROCESSED:
            self.viewer.show_pages(
                self.pages, VIEW_PREPROCESSED, self.pages_crop(), stay
            )
        elif step == STEP_RESULTS:
            self.viewer.show_pages(self.pages, VIEW_RESULTS, self.pages_crop())
        self.update_step_ui()

    def on_worker_error(self, msg):
        self.worker = None
        self.pending_reprocess = set()
        self.display_error(msg)
        self.viewer.lblStatus.setText("Failed.")
        self.update_step_ui()

    def current_interpretation_options(self):
        options = InterpretationOptions()
        options.min_confidence_threshold = self.spnMinConfidence.value()
        options.martyria_confidence_threshold = self.spnMartyriaConfidence.value()
        return options

    def save(self):
        if self.step != STEP_RESULTS or not self.pages or self.metadata is None:
            return

        default_file_name = Path(self.infile_path).with_suffix(".byzocr")

        output_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save File",
            dir=str(default_file_name),
            filter="BYZOCR (*.byzocr)",
        )

        if len(output_path) == 0:
            return

        try:
            analysis = Analysis()
            analysis.model_metadata = self.metadata
            analysis.additional_metadata["app_name"] = "Byzantine Chant OCR"
            analysis.additional_metadata["app_version"] = __version__
            analysis.pages = self.pages

            # The thresholds or labels may have changed since recognition;
            # rebuild the notes so the file matches the preview.
            options = self.current_interpretation_options()
            for page in self.pages:
                interpret_page_analysis(page, options)

            save_analysis(analysis, output_path)
        except Exception:
            self.display_error(traceback.format_exc())
            return

        notes = sum(len(p.interpreted_groups) for p in self.pages)
        status = f"Saved {notes} groups to {os.path.basename(output_path)}"

        # Also if the memory was turned off after they were made
        if self.memory is not None and self.memory.unsaved:
            try:
                self.memory.save()
                status += f". Corrections in memory: {len(self.memory.entries)}"
            except Exception as e:
                self.display_error(
                    f"The notes were saved, but not the corrections memory:\n{e}"
                )

        if self.tesseract is not None:
            try:
                if self.images is None:
                    raise StoreError(self.store_error)
                count = lyrics.save(self.images, self.pages, self.tesseract)
                status += f". Lyric boxes in lyrics.json: {count}"
            except Exception as e:
                self.display_error(f"The notes were saved, but not the lyrics:\n{e}")

        self.viewer.lblStatus.setText(status)

    def display_error(self, msg):
        QMessageBox.critical(
            self,
            "Error",
            msg,
            buttons=QMessageBox.Ok,
            defaultButton=QMessageBox.Ok,
        )

    def enable_ui(self, enabled):
        # Used while the model is updated
        self.btnNext.setEnabled(enabled and bool(self.infile_path))
        self.btnBack.setEnabled(enabled and self.step > STEP_INPUT)
        self.btnSave.setEnabled(enabled)
        self.btnSelectInput.setEnabled(enabled and self.step == STEP_INPUT)
        self.chkUseLatestModel.setEnabled(enabled)
        self.btnUpdateModel.setEnabled(enabled)
        if enabled:
            self.update_step_ui()

    def parse_page_range(self, page_range):
        """
        Parses a page range string (e.g., "1-5,7,9") into a list of zero-based integer indexes.

        Args:
            page_range (str): The range string, where ranges are specified as "start-end" and individual pages as numbers.

        Returns:
            list: A list of zero-based integer indexes.
        """
        indexes = []
        # Split the input string by commas to handle multiple ranges/numbers
        parts = page_range.split(",")

        for part in parts:
            # Check if the part specifies a range (e.g., "1-5")
            if "-" in part:
                start, end = map(int, part.split("-"))
                indexes.extend(range(start - 1, end))  # Convert to zero-based indexes
            else:
                # Handle single page numbers
                indexes.append(int(part) - 1)  # Convert to zero-based index

        return sorted(indexes)  # Sort the final list

    def update_model(self):
        try:
            self.enable_ui(False)

            # Start Model Update in a separate thread
            self.thread = UpdateModelThread(get_model_dir() / "latest")

            def on_finished(tag):
                QMessageBox.information(
                    self,
                    "Model Update",
                    f"The latest model ({tag}) has been downloaded successfully.",
                    buttons=QMessageBox.Ok,
                    defaultButton=QMessageBox.Ok,
                )

                self.enable_ui(True)

            def on_error(msg):
                QMessageBox.critical(
                    self,
                    "Error",
                    f"An error occurred while updating the model:\n{msg}",
                    buttons=QMessageBox.Ok,
                    defaultButton=QMessageBox.Ok,
                )

                self.enable_ui(True)

            self.thread.error.connect(on_error)
            self.thread.finished.connect(on_finished)
            self.thread.start()

        except Exception as e:
            QMessageBox.critical(
                self,
                "Error",
                f"An error occurred while updating the model:\n{str(e)}",
                buttons=QMessageBox.Ok,
                defaultButton=QMessageBox.Ok,
            )

            self.enable_ui(True)

    def toggle_use_latest_model(self, state):
        if not state:
            self.widgetSelectMetadata.show()
            self.widgetSelectModel.show()
        else:
            self.widgetSelectMetadata.hide()
            self.widgetSelectModel.hide()


def launch_normal():
    try:
        create_missing_files(get_datadir())
        lyrics.create_missing_file(get_datadir())
    except OSError:
        # The app works without it; only remembering corrections doesn't
        traceback.print_exc()

    app = QApplication([])

    widget = MyWidget()
    widget.setWindowTitle(f"Byzantine Chant OCR v{__version__}")
    widget.resize(1300, 900)
    widget.show()
    widget.open_images()

    sys.exit(app.exec())


def process_input(args):
    """Runs the OCR once, on the file given with -i."""
    if args.use_latest_model:
        model_dir = get_model_dir()
        args.model = str(model_dir / "latest" / "current_model.onnx")
        args.meta = str(model_dir / "latest" / "metadata.json")

        if not os.path.exists(args.meta) or not os.path.exists(args.model):
            download_latest_model(model_dir / "latest")

    metadata = load_metadata(args.meta)
    model = load_onnx_model(args.model)

    preprocess_options = PreprocessOptions()

    preprocess_options.deskew = args.deskew
    preprocess_options.despeckle = args.despeckle
    preprocess_options.close = args.close
    if args.keep_faint_strokes:
        preprocess_options.binarization = "adaptive"

    if args.despeckle_ksize:
        preprocess_options.despeckle_kernel_size = args.despeckle_ksize

    if args.close_ksize:
        preprocess_options.close_kernel_size = args.close_ksize

    if args.deskew_max_angle:
        preprocess_options.deskew_max_angle = args.deskew_max_angle

    interpretation_options = InterpretationOptions()

    if args.min_confidence is not None:
        interpretation_options.min_confidence_threshold = args.min_confidence

    if args.martyria_confidence is not None:
        interpretation_options.martyria_confidence_threshold = args.martyria_confidence

    crop = None
    if args.crop:
        crop = tuple(float(x) for x in args.crop.split(","))
        if len(crop) != 4:
            print("--crop needs four comma-separated fractions: left,top,right,bottom")
            sys.exit(1)

    if args.input.endswith(".pdf"):
        if args.start_page == -1:
            print("Please provide a page number with --start-page.")
            sys.exit(1)

        start = args.start_page - 1
        end = args.end_page - 1 if args.end_page != -1 else start

        page_range = range(start, end + 1)

        results = process_pdf(
            args.input,
            page_range,
            model,
            metadata,
            preprocess_options=preprocess_options,
            split_lr=args.split_lr,
            interpretation_options=interpretation_options,
            crop=crop,
        )
    else:
        image = read_image(args.input)
        results = process_image(
            image,
            model,
            metadata,
            preprocess_options=preprocess_options,
            split_lr=args.split_lr,
            interpretation_options=interpretation_options,
            crop=crop,
        )

    if args.stdout:
        print(
            write_analysis_to_stream(results),
            flush=True,
        )
    else:
        save_analysis(results, args.output)


def get_datadir() -> Path:
    """
    Returns a parent directory path
    where persistent application data can be stored.
    """

    home = Path.home()

    if sys.platform == "win32":
        return home / "AppData/Local" / "ByzantineChantOCR"
    elif sys.platform == "linux":
        return home / ".local/share" / "ByzantineChantOCR"
    elif sys.platform == "darwin":
        return home / "Library/Application Support" / "ByzantineChantOCR"


def get_model_dir() -> Path:
    """
    Returns the directory path
    where models are stored.
    """

    return get_datadir() / "models"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Performs OCR on an image or PDF")

    parser.add_argument(
        "--headless",
        help="Launch the app without a window. With an input file, process it and "
        "exit. Without one, answer messages on stdin and stdout until told to stop "
        "(see docs/headless-protocol.md).",
        action="store_true",
    )

    parser.add_argument(
        "-s",
        "--start-page",
        help="The first page to process. Required for PDFs.",
        type=int,
        default=-1,
    )
    parser.add_argument(
        "-e",
        "--end-page",
        help="The last page to process. If omitted, only the start page will be processed.",
        type=int,
        default=-1,
    )

    parser.add_argument("-i", "--input", help="Relative path to the input file")

    parser.add_argument(
        "-o",
        "--output",
        help="Relative path to the output file",
        default="output.byzocr",
    )

    parser.add_argument(
        "--model",
        help="Relative path to the model",
        default="current_model.onnx",
    )

    parser.add_argument(
        "--meta",
        help="Relative path to model metadata",
        default="metadata.json",
    )

    parser.add_argument(
        "--use-latest-model",
        help="Use the latest available model from GitHub. Downloads the model if not already present.",
        action="store_true",
    )

    parser.add_argument(
        "--stdout",
        help="Print to stdout instead of to a file",
        action="store_true",
    )

    parser.add_argument(
        "--split-lr",
        help="Use this flag if each PDF page contains two side-by-side pages",
        action="store_true",
    )

    parser.add_argument(
        "--deskew",
        help="Use this flag if the image is significantly skewed",
        action="store_true",
    )

    parser.add_argument(
        "--deskew-max-angle",
        help="The maximum tilt angle to consider when attempting to deskew. The larger this angle, the slower the deskewing process will be.",
        type=int,
    )

    parser.add_argument(
        "--despeckle",
        help="Use this flag if the image contains a lot of salt-and-pepper noise. Performs a median blur.",
        action="store_true",
    )

    parser.add_argument(
        "--despeckle-ksize",
        help="The kernel size for despeckling. E.g. 3 indicates a 3x3 kernel.",
        type=int,
    )

    parser.add_argument(
        "--close",
        help="Use this flag if the neumes contain a lot of small gaps. Performs a morphological closing transformation.",
        action="store_true",
    )

    parser.add_argument(
        "--close-ksize",
        help="The kernel size for morphological closing. E.g. 3 indicates a 3x3 kernel.",
        type=int,
    )

    parser.add_argument(
        "--keep-faint-strokes",
        help="Also threshold locally, so faint or thin strokes in photos (grey "
        "paper, uneven light) are kept. Can hurt clean scans.",
        action="store_true",
    )

    default_interpretation = InterpretationOptions()

    parser.add_argument(
        "--min-confidence",
        help="Detections at or below this confidence are ignored when assembling "
        f"notes. Default: {default_interpretation.min_confidence_threshold}",
        type=float,
    )

    parser.add_argument(
        "--martyria-confidence",
        help="Minimum confidence for a martyria to be treated as one. "
        f"Default: {default_interpretation.martyria_confidence_threshold}",
        type=float,
    )

    parser.add_argument(
        "--crop",
        help="Ignore everything outside this region, given as fractions of the page: "
        "left,top,right,bottom (e.g. 0.05,0.03,0.95,0.97)",
    )

    args = parser.parse_args()

    if args.headless and args.input is not None:
        process_input(args)
    elif args.headless:
        sys.exit(headless.run(__version__, get_datadir()))
    else:
        launch_normal()

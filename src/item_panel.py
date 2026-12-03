"""
The "Selected item" panel on the left in step 3. It shows what a clicked box
or removed region is, what the model thinks it is, and lets it be corrected.
"""

from html import escape

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (
    QComboBox,
    QCompleter,
    QGroupBox,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from detection_viewer import (
    CHOICE_IGNORE,
    CHOICE_LYRIC,
    COLOR_HIGH,
    COLOR_IGNORED,
    COLOR_KEPT,
    HIGH_CONFIDENCE,
    DetectionViewer,
    Selection,
)
from neanes_labels import extra_labels, is_used_in_notes

COLOR_SUGGESTION = QColor(220, 40, 40)


class ChoiceBox(QComboBox):
    """Opens at the top, not at the current entry, if there are suggestions."""

    def __init__(self):
        super().__init__()
        self.suggestion_count = 0

    def showPopup(self):
        super().showPopup()
        if self.suggestion_count:
            # Only scrolling isn't enough: on the first opening the list
            # scrolls back to its highlighted entry a moment later
            self.view().setCurrentIndex(self.model().index(0, 0))
            self.view().scrollToTop()


class ItemPanel(QGroupBox):
    def __init__(self, viewer: DetectionViewer):
        super().__init__("Selected item")
        self.viewer = viewer
        self.classes: list[str] = []
        self.extra: set[str] = set()  # Neanes IDs the model does not know
        # suggest(Selection, current label) -> [RankedLabel], set by the window
        self.suggest = None

        self.lblHint = QLabel("Click a box or a red region on the preview.")
        self.lblHint.setWordWrap(True)

        self.lblWhat = QLabel()
        self.lblWhat.setWordWrap(True)

        self.lblModel = QLabel()
        self.lblModel.setWordWrap(True)
        self.lblModel.setToolTip("What the model recognized this shape as")

        self.lblChoice = QLabel("Classified as:")
        self.cmbChoice = ChoiceBox()
        self.cmbChoice.setMaxVisibleItems(20)
        self.cmbChoice.setToolTip(
            "Lyric text: remove it, like the rest of the text.\n"
            "Ignore: not a neume, leave it out of the notes.\n"
            "A neume: use this label (counts as 100% confident).\n"
            "Below the model's classes are the Neanes IDs it does not know.\n"
            "Type to search.\n"
            "Red: suggested by the corrections memory."
        )
        # Over 200 entries: typing filters them by any part of the name
        self.cmbChoice.setEditable(True)
        self.cmbChoice.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        completer = self.cmbChoice.completer()
        completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.cmbChoice.lineEdit().editingFinished.connect(self._reset_text)
        # activated fires only for the user's choice, not for setCurrentIndex
        self.cmbChoice.activated.connect(self._on_choice)

        self.btnSure = QPushButton("I'm sure")
        self.btnSure.setToolTip(
            "Accept what the model recognized, at 100% confidence, so it is\n"
            "kept even if it is below the minimum confidence or was removed.\n"
            "If the label was filled in from memory: accept that label."
        )
        self.btnSure.clicked.connect(self.viewer.confirm_selection)

        layout = QVBoxLayout(self)
        layout.addWidget(self.lblHint)
        layout.addWidget(self.lblWhat)
        layout.addWidget(self.lblModel)
        layout.addWidget(self.lblChoice)
        layout.addWidget(self.cmbChoice)
        layout.addWidget(self.btnSure)

        self.set_classes([])
        self.show_selection(None)

    def set_classes(self, classes):
        self.classes = sorted(classes)
        self.cmbChoice.blockSignals(True)
        self.cmbChoice.clear()
        self.cmbChoice.suggestion_count = 0
        self.cmbChoice.addItem("Lyric text (remove)", CHOICE_LYRIC)
        self.cmbChoice.addItem("Ignore (not a neume)", CHOICE_IGNORE)
        self.cmbChoice.insertSeparator(2)
        for c in self.classes:
            self.cmbChoice.addItem(c, c)
        groups = extra_labels(self.classes)
        self.extra = {label for labels in groups.values() for label in labels}
        for title, labels in groups.items():
            self._add_heading(f"Neanes: {title}")
            for label in labels:
                self.cmbChoice.addItem(label, label)
        self.cmbChoice.blockSignals(False)

    def _set_suggestions(self, suggestions):
        """Replaces the suggestions at the top of the list."""
        box = self.cmbChoice
        if box.suggestion_count:
            for _ in range(box.suggestion_count + 1):  # and the separator
                box.removeItem(0)

        font = QFont(box.font())
        font.setBold(True)
        for i, ranked in enumerate(suggestions):
            # Same text as the normal entry, e.g. for lyric text
            index = box.findData(ranked.label)
            box.insertItem(
                i, box.itemText(index) if index >= 0 else ranked.label, ranked.label
            )
            source = "one of your corrections" if ranked.id else "a known sign"
            box.setItemData(i, font, Qt.ItemDataRole.FontRole)
            box.setItemData(i, QBrush(COLOR_SUGGESTION), Qt.ItemDataRole.ForegroundRole)
            box.setItemData(
                i,
                f"Looks like {source} (similarity {ranked.similarity:.2f})",
                Qt.ItemDataRole.ToolTipRole,
            )
        if suggestions:
            box.insertSeparator(len(suggestions))
        box.suggestion_count = len(suggestions)

    def _add_heading(self, text):
        self.cmbChoice.addItem(f"— {text} —")
        item = self.cmbChoice.model().item(self.cmbChoice.count() - 1)
        item.setFlags(Qt.ItemFlag.NoItemFlags)

    def _reset_text(self):
        """Drops search text that was typed without choosing an entry."""
        self.cmbChoice.setEditText(
            self.cmbChoice.itemText(self.cmbChoice.currentIndex())
        )

    def _on_choice(self, index):
        choice = self.cmbChoice.itemData(index)
        if choice is not None:
            self.viewer.apply_choice(choice)

    def _confidence_color(self, confidence):
        if confidence <= self.viewer.min_confidence:
            return COLOR_IGNORED
        if confidence >= HIGH_CONFIDENCE:
            return COLOR_HIGH
        return COLOR_KEPT

    def show_selection(self, sel: Selection | None):
        has = sel is not None
        self.lblHint.setVisible(not has)
        for w in (self.lblWhat, self.lblModel, self.lblChoice, self.cmbChoice):
            w.setVisible(has)
        self.btnSure.setVisible(has)
        if not has:
            return

        if sel.is_region:
            x, y, w, h = sel.rect
            what = (
                f"<b>Removed region</b> at {x}, {y} ({w}×{h})<br>"
                f"Removed as: {', '.join(sel.reasons)}"
            )
            reading = sel.page.lyrics.get(tuple(sel.rect))
            if reading is not None:
                what += f"<br>Text: <b>{escape(reading.text)}</b>"
                what += f" {reading.confidence:.0%}"
            self.lblWhat.setText(what)
            prediction = sel.prediction
            current = CHOICE_LYRIC
        else:
            m = sel.match
            if m.user_ignored:
                state = "ignored by you"
            elif m.label is None:
                state = "not classified"
            elif m.user_set:
                state = "set by you (100%)"
                if m.label in self.extra and not is_used_in_notes(m.label):
                    state += "<br>Saved as a label, but not used in the notes yet"
            elif m.memory_similarity is not None:
                state = (
                    "filled in from your corrections "
                    f"(similarity {m.memory_similarity:.2f})"
                )
            elif self.viewer.is_ignored(m):
                state = (
                    f"ignored: {m.confidence:.0%} is not above "
                    f"{self.viewer.min_confidence:.0%}"
                )
            else:
                state = f"kept ({m.confidence:.0%})"
            self.lblWhat.setText(f"<b>Detection #{m.id}</b>, line {m.line}<br>{state}")
            prediction = (
                (m.predicted_label, m.predicted_confidence)
                if m.predicted_label is not None
                else None
            )
            current = CHOICE_IGNORE if m.user_ignored or m.label is None else m.label

        if prediction is None:
            self.lblModel.setText("Model: no prediction (not a detectable shape)")
            self.lblModel.setStyleSheet("")
        else:
            label, confidence = prediction
            color = self._confidence_color(confidence)
            self.lblModel.setText(f"Model: {label} {confidence:.0%}")
            self.lblModel.setStyleSheet(
                f"background: {color.name()}; color: white; "
                "padding: 3px 6px; border-radius: 3px; font-weight: bold"
            )

        self.cmbChoice.blockSignals(True)
        # Never contains `current`, so findData finds the normal entry
        self._set_suggestions(self.suggest(sel, current) if self.suggest else [])
        index = self.cmbChoice.findData(current)
        if index < 0 and current not in (CHOICE_LYRIC, CHOICE_IGNORE):
            self.cmbChoice.addItem(current, current)
            index = self.cmbChoice.count() - 1
        self.cmbChoice.setCurrentIndex(index)
        self.cmbChoice.blockSignals(False)

        self.btnSure.setEnabled(self.viewer.needs_confirmation(sel))

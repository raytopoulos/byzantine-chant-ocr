class ContourMatch:
    def __init__(self):
        self.id: int = -1
        self.bounding_circle: Circle | None = None
        self.bounding_rect: Rect | None = None
        self.test_image = None
        self.label: str | None = None
        self.confidence: float = 0
        self.line: int = -1
        self.grouped: bool = False
        # What the model predicted, kept when the label is corrected by hand
        self.predicted_label: str | None = None
        self.predicted_confidence: float = 0
        # Set by hand in the editor: label confirmed or changed, or ignored
        self.user_set: bool = False
        self.user_ignored: bool = False
        # The model's embedding of the test image. Not serialized.
        self.embedding = None
        # Set if the label was filled in from the corrections memory: how much
        # the sign looks like the correction (see autofill)
        self.memory_similarity: float | None = None

    def to_dict(self):
        return {
            "id": self.id,
            "label": self.label,
            "confidence": self.confidence,
            "line": self.line,
            "bounding_rect": self.bounding_rect.to_dict(),
            "bounding_circle": self.bounding_circle.to_dict(),
            # "grouped": self.grouped,
        }


class PageAnalysis:
    def __init__(self):
        self.id = 0
        # Which input page (zero-based PDF page, or 0 for an image) this is,
        # the shape of that page as OCR'd, and a 3x3 matrix from its
        # coordinates to this page's (preprocessed) coordinates.
        # Not serialized.
        self.source_index = 0
        # The id of that input page in the image store, if it could be saved
        self.image_id = None
        self.source_shape = None
        self.transform = None
        self.deskew_angle = None
        # Whether the matches have been classified yet. Not serialized.
        self.recognized = False
        # The version of the model the matches' embeddings came from, and the
        # matches that autofill removed as lyric text. Not serialized.
        self.embedding_version = None
        self.filled_lyrics = []
        # Corrections made before the page was reprocessed, to be made again
        # once it is recognized (see page_edits.carry_over). Not serialized.
        self.carried_edits = []
        # The lyrics, if they are read with Tesseract (see lyrics): box -> Reading,
        # the same for every syllable read so far, and how the removed regions
        # were last divided into syllables. Not serialized.
        self.lyrics = {}
        self.lyric_readings = {}
        self.lyric_syllables = None
        self.original_page_num = None
        self.page_area = None
        self.interpreted_groups = []
        self.segmentation = None
        self.matches = []
        # Binary page after preprocessing (downsize, deskew, despeckle, close),
        # in the same coordinate space as the matches. Not serialized.
        self.preprocessed_image = None
        self.image_with_text_removed = None
        # ((x, y, w, h), reason) for every region masked out by text removal.
        # Not serialized.
        self.removed_regions = []

    def to_dict(self):
        result = {
            "id": self.id,
        }

        if self.original_page_num is not None:
            result["original_page_num"] = self.original_page_num

        if self.page_area is not None:
            result["page_area"] = self.page_area

        result["segmentation"] = self.segmentation.to_dict()
        result["matches"] = [x.to_dict() for x in self.matches]
        result["interpreted_groups"] = [x.to_dict() for x in self.interpreted_groups]

        return result


class Analysis:
    def __init__(self):
        self.schema_version = 1
        self.model_metadata = None
        self.additional_metadata = {}
        self.pages = []

    def to_dict(self):
        return {
            "schema_version": self.schema_version,
            "model_metadata": self.model_metadata.to_dict(),
            "additional_metadata": self.additional_metadata,
            "pages": [x.to_dict() for x in self.pages],
        }


class Rect:
    def __init__(self, rect):
        x, y, w, h = rect
        self.x = x
        self.y = y
        self.w = w
        self.h = h

    def to_dict(self):
        return {
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
        }


class Circle:
    def __init__(self, circle):
        (x, y), r = circle
        self.x = x
        self.y = y
        self.r = r

    def to_dict(self):
        return {
            "x": self.x,
            "y": self.y,
            "r": self.r,
        }

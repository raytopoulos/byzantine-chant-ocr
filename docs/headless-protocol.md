# Headless protocol

`app.py --headless` (without `-i`) runs the app without its window. Another
program starts it once, sends requests to its stdin and reads the answers from
its stdout. The model, the pages and the corrections stay in memory in between.

**Status:** the message format, the loop and the requests marked ✅ work. The
rest is a proposal.

## Messages

Every message, in both directions, has the same layout. Numbers are
little-endian.

| Offset | Size | Field |
| ---: | ---: | --- |
| 0 | 1 | type of the message |
| 1 | 1 | reserved, always 0 |
| 2 | 2 | id, chosen by the client |
| 4 | 4 | size of the JSON in bytes, may be 0 |
| 8 | 4 | size of the binary data in bytes, may be 0 |
| 12 | | the JSON, in UTF-8, always an object |
| | | the binary data |

Parameters and lists are JSON. Pixels and files are binary data, so they are
never converted to text.

- Every request gets one final answer, `OK` or `ERROR`, with the same id.
- Requests are handled one at a time, in order.
- stderr is for logs, in no fixed format. The client should read or discard it:
  a full pipe would block the app.
- The app stops after `SHUTDOWN`, or when its stdin is closed. The exit code is
  0, or 1 if the messages made no sense.

### Answers

| Type | Name | Contents |
| --- | --- | --- |
| `0x80` ✅ | `OK` | depends on the request |
| `0x81` ✅ | `ERROR` | `{code, message}`; the app goes on with the next request |
| `0x82` | `PROGRESS` | `{done, total, text}`, any number of times before the final answer |

`code` is for programs, `message` for people. Codes so far: `unknown_request`,
`bad_json`, `wrong_protocol`, `bad_options`, `bad_image`, `internal`, and
`protocol` (id 0, and the app stops, because it can't find the start of the next
message).

## Requests

### Session

| Type | Name | Request | Answer |
| --- | --- | --- | --- |
| `0x01` ✅ | `HELLO` | `{protocol: 1}` | `{protocol, app_version, requests}`, the types it knows |
| `0x02` ✅ | `PING` | anything | the same JSON and data, to test a client |
| `0x03` ✅ | `SHUTDOWN` | | empty, then the app stops |
| `0x04` | `CANCEL` | `{id}` | the request with that id ends with the error `cancelled` |

### Model

| Type | Name | Request | Answer |
| --- | --- | --- | --- |
| `0x10` | `LOAD_MODEL` | `{model?, metadata?}`, paths; the latest model without them, downloaded if missing | `{model_version, labels, extra_labels}` for the list of labels |
| `0x11` | `UPDATE_MODEL` | | `{release}` |

### Input

One file is open at a time. Opening another one discards its pages.

| Type | Name | Request | Answer |
| --- | --- | --- | --- |
| `0x20` | `OPEN_PATH` | `{path}`, an image or a PDF | `{name, sources: [{width, height}]}` |
| `0x21` | `OPEN_DATA` | `{name}` + the file's bytes | the same |
| `0x22` | `OPEN_PIXELS` | `{name, width, height}` + grey pixels | the same |
| `0x23` | `GET_IMAGE` | `{source}` or `{page, view}`, `max_size?`, `format?` | `{width, height, format}` + the image |
| `0x24` | `SET_MASK` | `{source, width, height}` + one byte per pixel | empty |

- A **source** is a page of the file, as a number from 0. A **page** is what
  preprocessing makes of it: two for a two-page spread.
- `view` is `preprocessed` or `text_removed`.
- `format` is `gray8` (default, one byte per pixel, rows without padding) or
  `png`. Pages have dark ink on white, like in the app's preview.
- In a mask 0 is nothing, 1 is faint strokes and 2 is ignore. It covers the whole
  source but can have any size. Without data the mask is removed. It takes effect
  with the next `PREPROCESS`.

### Processing

| Type | Name | Request | Answer |
| --- | --- | --- | --- |
| `0x30` ✅ | `PREPROCESS` | `{options}` + the bytes of an image file | `{width, height, format, deskew_angle, transform}` + the page's pixels |
| `0x31` | `RECOGNIZE` | `{pages?, lyrics?, autofill?}` | `{pages: [{page, items}]}` |

#### PREPROCESS

```json
{
  "options": {
    "deskew": true, "deskew_max_angle": 5,
    "despeckle": true, "despeckle_size": 3,
    "close": true, "close_size": 2
  }
}
```

- The data is the file as it is on disk (PNG, JPEG, TIFF, …), not a PDF.
- A method that is left out is off. A size that is left out has the value above.
  `deskew_max_angle` is 1 to 90, `despeckle_size` an odd number from 3 to 99, and
  `close_size` 2 to 99. Anything else is the error `bad_options`.
- The page is always made black and white, and made smaller if it is larger than
  2550 × 3300, so its size can differ from the image's.
- The answer's data is `gray8`: one byte per pixel, rows from the top without
  padding, 0 for ink and 255 for paper.
- `deskew_angle` is in degrees, or `null` without `deskew`.
- `transform` turns coordinates on the image into coordinates on the page.

For now nothing is kept: every request brings its image. Still a proposal, for
when files are opened with the requests above: `sources` instead of the data,
`crop` as `[left, top, right, bottom]` in fractions, masks, and
`two_page_spread`. The answer would then be a list of pages that `RECOGNIZE` can
use, only redoing what changed and keeping the corrections made so far:

```json
{
  "page": 0, "source": 0, "area": null, "width": 2210, "height": 3160,
  "transform": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
  "baselines": [645, 870], "textlines": [481, 735]
}
```

A client needs `transform` to let the user paint a mask on the preprocessed page.

An **item** is a box on the page, either a sign or a removed region:

```json
{
  "item": 17, "box": [363, 939, 30, 39], "kind": "sign",
  "label": "ison", "confidence": 0.98, "set_by": "model",
  "predicted": {"label": "ison", "confidence": 0.98}
}
```

- `kind` is `sign`, `lyric` or `ignored`.
- `set_by` is `model`, `user` or `memory`.
- A lyric has `reasons`, and `text` with its `confidence` if it was read.
- The number of an item stays the same until its page is preprocessed again.

### Corrections

| Type | Name | Request | Answer |
| --- | --- | --- | --- |
| `0x40` | `SET_ITEM` | `{page, item, action, label?}` | `{changed: [{page, item, ...}]}` |
| `0x41` | `GET_SUGGESTIONS` | `{page, item}` | `{suggestions: [{label, similarity, from_user}]}` |
| `0x42` | `SET_OPTIONS` | `{memory?, autofill?, lyrics?}` | `{changed: [...]}`, or an error if Tesseract is missing |

`action` is `label`, `confirm` ("I'm sure"), `lyric` or `ignore`. One correction
can change other items, because of autofill and because syllables are read again,
so the answer has every item that is different now.

### Results

| Type | Name | Request | Answer |
| --- | --- | --- | --- |
| `0x50` | `GET_RESULT` | `{min_confidence?, martyria_confidence?}` | `{groups}` + the contents of a `.byzocr` file |
| `0x51` | `SAVE_MEMORY` | | `{corrections, lyrics}`, the numbers written to the two JSON files |

## A session

```text
HELLO → LOAD_MODEL → OPEN_PATH → GET_IMAGE (the source)
PREPROCESS → GET_IMAGE (the page)
SET_MASK → PREPROCESS → GET_IMAGE     as often as needed
RECOGNIZE → SET_ITEM …
GET_RESULT → SAVE_MEMORY → SHUTDOWN
```

## Left to the client

Zooming, brushes and their undo, the crop box, hiding boxes, and the colors. Also
the minimum confidence: items always come with their confidence, so changing it
needs no request until `GET_RESULT`.

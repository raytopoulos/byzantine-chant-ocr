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
`bad_json`, `bad_request`, `wrong_protocol`, `bad_options`, `bad_mask`, `bad_image`,
`unknown_id`, `not_preprocessed`, `model`, `memory`, `no_tesseract`, `missing_file` (an image was deleted from the
data folder), `too_large`, `storage` (`images.json` can't be used), `internal`, and
`protocol` (message id 0, and the app stops, because it can't find the start of the next
message).

## Requests

### Session

| Type | Name | Request | Answer |
| --- | --- | --- | --- |
| `0x01` ✅ | `HELLO` | `{protocol: 1}` | `{protocol, app_version, requests}`, the types it knows |
| `0x02` ✅ | `PING` | anything | the same JSON and data, to test a client |
| `0x03` ✅ | `SHUTDOWN` | | `{saved?}`, then the app stops; `saved` if corrections were merged (see `SAVE_MEMORY`) |
| `0x04` | `CANCEL` | `{id}` | the request with that id ends with the error `cancelled` |

### Model

| Type | Name | Request | Answer |
| --- | --- | --- | --- |
| `0x10` | `LOAD_MODEL` | `{model?, metadata?}`, paths; the latest model without them, downloaded if missing | `{model_version, labels, extra_labels}` for the list of labels |
| `0x11` | `UPDATE_MODEL` | | `{release}` |

### Images

Images are loaded once and then called by their **id**, a number. The app keeps
them, also after it stops, in its data folder (`%LOCALAPPDATA%\ByzantineChantOCR`
on Windows):

| File | Contents |
| --- | --- |
| `images.json` | the ids, and the file names that belong to them |
| `sources/raw/{id}.png` | the image as it was loaded, in greyscale |
| `sources/preprocessed/{id}.png` | its last preprocessed version, with white ink |
| `sources/masks/{id}.png` | the mask that version was made with, if any |

The app with a window uses the same files and ids. There, a two-page spread
becomes two pages, `{id}_left.png` and `{id}_right.png`.

| Type | Name | Request | Answer |
| --- | --- | --- | --- |
| `0x20` ✅ | `LOAD_IMAGE` | `{paths, pages?}`, or `{filename?}` + the bytes of one image file | `{images: [...], failed: [...]}` |
| `0x21` ✅ | `REQUEST_IMAGE` | `{list: true}` | `{images: [...]}`, all there are |
| `0x21` ✅ | `REQUEST_IMAGE` | `{ids, version?}` | `{images: [...]}` + their pixels |

#### LOAD_IMAGE

`paths` is a list of absolute paths of images and PDFs. Each page of a PDF becomes
an image. `pages` picks some of them, counted from 1, for all PDFs in the request.
Only one image can be sent as data.

```json
{
  "images": [
    {
      "id": 3, "known": false, "filename": "page.png", "path": "C:\\chant\\page.png",
      "page": null, "width": 2210, "height": 3160, "preprocessed": false
    }
  ],
  "failed": [{"path": "C:\\chant\\x.png", "code": "bad_path", "message": "…"}]
}
```

- `known` is true if the same image was loaded before, from a file with the same
  name: then it has the same id as before. If the name is the same but the image
  isn't, it gets a new id, and the old image stays. The folder doesn't matter.
- Data without a `filename` always gets a new id.
- `failed` has the paths that couldn't be loaded; the others are. The codes are
  `bad_path`, `bad_image` and `bad_page`. Data that isn't an image is an `ERROR`.

#### REQUEST_IMAGE

With `list`, the answer has the same descriptions as above, without `known`, and
with `mask`: whether a mask is saved for the image. Otherwise `version` is `raw`
(default), `preprocessed`, `mask`, `both` (raw and preprocessed), or a list such as
`["raw", "mask"]`, and the answer describes the pixels:

```json
{
  "images": [
    {
      "id": 3, "version": "preprocessed", "page_area": null,
      "width": 2210, "height": 3160, "format": "gray8", "offset": 0, "size": 6983600,
      "transform": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    }
  ]
}
```

- All pixels are in the data of the one answer. Those of an image are `size` bytes
  from `offset`.
- `gray8` is one byte per pixel, rows from the top without padding. Ink is dark on
  both versions.
- `page_area` is `left` or `right` for a page of a spread, which then has two
  images with the same id.
- `transform`, only for preprocessed ones, turns coordinates on the raw image into
  coordinates on the page. A client needs it to let the user paint a mask there.
- `mask` is the mask the last preprocessed version was made with, at the size of
  the raw image, with the values 0, 1 and 2 (see `PREPROCESS`). An image without
  one is left out, without an error. It is there to show the user the mask again,
  for example after a restart; it is only used if it is sent with `PREPROCESS`.
- An image that isn't preprocessed is left out of a list of versions. With only
  `preprocessed`, it is the error `not_preprocessed`.
- More than 1 GB is the error `too_large`, so ask for a book in parts.


### Processing

| Type | Name | Request | Answer |
| --- | --- | --- | --- |
| `0x30` ✅ | `PREPROCESS` | `{ids, from?, options, masks?}` + the masks | the same as `REQUEST_IMAGE` gives for `preprocessed` |
| `0x31` ✅ | `RECOGNIZE` | `{ids, lyrics?, autofill?}` | `{pages: [{id, page_area, width, height, baselines, textlines, items}], labels}` |
| `0x32` ✅ | `GROUP` | `{ids, min_confidence?, martyria_confidence?}` | `{pages: [{id, page_area, groups}]}` |

#### PREPROCESS

```json
{
  "ids": [3],
  "from": "raw",
  "options": {
    "deskew": true, "deskew_max_angle": 5,
    "despeckle": true, "despeckle_size": 3,
    "close": true, "close_size": 2,
    "crop": [0.05, 0.05, 0.95, 0.95]
  },
  "masks": [{"id": 3, "offset": 0, "size": 5120}]
}
```

- `from` is `raw` (default) to start anew, or `preprocessed` to work on the last
  preprocessed version. The result replaces that version in both cases.
- A method that is left out is off. A size that is left out has the value above.
  `deskew_max_angle` is 1 to 90, `despeckle_size` an odd number from 3 to 99, and
  `close_size` 2 to 99. Anything else is the error `bad_options`.
- `crop` is `[left, top, right, bottom]` as fractions of the raw image, also with
  `from: preprocessed`. Everything outside it is made paper, and the page keeps
  its size, as in the app. Without it nothing is cropped.
- A mask is a greyscale 8-bit PNG in the data, `size` bytes from `offset`, for one
  of the `ids`. Each pixel is 0 (nothing), 1 (keep faint strokes: threshold
  locally as well) or 2 (ignore: make it paper). It covers the raw image, and is
  scaled if it has another size. Masks are mostly 0, so a PNG of a whole page is a
  few kilobytes: the client keeps the whole mask and sends all of it each time.
- An image without a mask has none; the last one is not used again, and its saved
  file is deleted. The mask is saved with the page, so that `REQUEST_IMAGE` can
  give it back, but it is only used when it is sent.
- With `from: preprocessed`, ignored areas are turned like the page and made
  paper. Faint strokes have no effect there, because that page is black and white
  already; they only come back from `raw`.
- The page is always made black and white, and made smaller if it is larger than
  2550 × 3300, so its size can differ from the raw image's.
- Each image in the answer also has `deskew_angle`, in degrees, or `null` without
  `deskew`. It is the turn made this time; `transform` has all of them.
- `corrections.json` and `lyrics.json` have boxes on the preprocessed pages. These
  are moved along when a page is replaced.

Still a proposal: `two_page_spread`.

#### RECOGNIZE

Every preprocessed page of the `ids` is recognized: one with each id, two for a
spread, which then have the same id and their own `page_area`. The answer has one
entry for each, in that order. Its boxes are on the preprocessed page, which is
`width` × `height`. `baselines` and `textlines` are the y of the lines found on it.

- The first `RECOGNIZE` loads the latest model, and downloads it if it isn't in the
  data folder yet. That can take a while; after that it stays loaded. If it fails,
  the error is `model`. (`LOAD_MODEL`, to choose another one, is still a proposal.)
- `autofill` (default false) fills in labels from the corrections memory, as the
  app's "Autofill from memory" does. If the memory can't be used: `memory`.
- `lyrics` (default false) reads the text that was removed with Tesseract. If it
  isn't installed: `no_tesseract`.
- The app keeps the result for the requests below, until the image is preprocessed
  or recognized again.
- `labels` are the labels a sign can be given: `{model: [...], neanes: {title:
  [...]}}`, the model's classes and the Neanes signs it has no class for, as in
  the app's list.

An **item** is a box on the page, either a sign or a removed region:

```json
{
  "item": 17, "box": [363, 939, 30, 39], "kind": "sign", "line": 2,
  "label": "ison", "confidence": 0.98, "set_by": "model",
  "predicted": {"label": "ison", "confidence": 0.98}
}
```

```json
{
  "item": 120, "box": [397, 454, 42, 43], "kind": "lyric", "set_by": "model",
  "reasons": ["lyric text"], "text": "Ά", "confidence": 0.99
}
```

- `kind` is `sign`, `lyric` or `ignored`.
- `set_by` is `model`, `user` or `memory`. A sign from memory has `similarity`,
  how much it looks like the correction.
- `label` is `null` for a sign the model couldn't be given, such as a box with no
  ink in it.
- `line` is the number of the baseline a sign belongs to, from 0.
- A lyric has `reasons`, and `text` with its `confidence` if it was read. A large
  initial also has `initial: {greek, english}`, each `{text, confidence}` or
  `null`.
- The signs come first, by line, then the removed regions.
- An item keeps its number until its image is preprocessed or recognized again,
  also when it changes kind: a sign removed as lyric text is the same item, and so
  is a region that is made a sign again. So the numbers are not always in order.
- The colors in the app: green at 90% and above, orange above the minimum
  confidence, magenta (dashed) at or below it, blue set by the user, teal from
  memory, red removed as text.

#### GROUP

Puts the signs that `RECOGNIZE` found together into notes, martyriae and tempo
signs, as the app does when it saves a `.byzocr` file. It uses the last
`RECOGNIZE` of each page, with the labels it has now; a page that hasn't been
recognized since it was preprocessed is the error `not_recognized`.

- `min_confidence` (default 0.7) and `martyria_confidence` (default 0.8), from 0
  to 1, are the app's thresholds. A sign at or below `min_confidence` is left out,
  so changing them needs only another `GROUP`.
- Groups are made from the boxes alone: a base neume that touches the baseline
  starts a note, and the signs on the same line that overlap it horizontally go
  with it. Nothing about it is learned.

```json
{
  "group": 5, "type": "note", "line": 2,
  "neume": "kentimata", "gorgon": "gorgonAbove",
  "box": [361, 902, 48, 76],
  "items": {"base": 14, "joined": [16], "support": [15], "vareia": 13}
}
```

- `type` is `note`, `martyria` or `tempo`. A note has `neume` and whichever of
  `accidental`, `fthora`, `gorgon`, `time`, `quality` and `vareia` it has, with the
  values a `.byzocr` file has; a martyria may have `fthora`, a tempo sign `neume`.
- `items` are the numbers of the `RECOGNIZE` items it was made of. `base` started
  it. `joined` are base neumes of the groups after it that were made part of it,
  such as the second kentima of kentimata. `support` are the other signs found
  with it; not all of them have to change the note. `vareia` is a vareia before it.
- One item can be in two groups, when two neumes overlap. A sign that isn't in any
  group was too unsure, not on a line, or not used.
- `box` holds all of its items. `group` counts from 0 on each page, in reading
  order.

### Corrections

| Type | Name | Request | Answer |
| --- | --- | --- | --- |
| `0x40` ✅ | `SET_ITEM` | `{id, page_area?, item, action, label?, remember?, autofill?, lyrics?}` | `{changed: [{id, page_area, item, ...}], remembered, memory_error?}` |
| `0x41` ✅ | `GET_SUGGESTIONS` | `{id, page_area?, item, limit?}` | `{current, suggestions: [{label, similarity, from_user}], predicted?}` |

The options are the client's: each request says what it wants, and the app keeps
none of them.

Both are about an item of the last `RECOGNIZE` (`not_recognized` without one, and
`unknown_item` if it has no such number). `page_area` is needed only for a
two-page spread.

#### SET_ITEM

What choosing in the app's list does:

| `action` | On a sign | On a removed region |
| --- | --- | --- |
| `label` | gets `label`, at 100% | is made a sign with `label` |
| `confirm` ("I'm sure") | keeps its label, or the model's, at 100% | is made a sign with the model's label |
| `ignore` | is left out of the notes, without calling it text | is made a sign, and ignored |
| `lyric` | is removed as lyric text | nothing: it is text already |

- `label` must be one of the `labels` from `RECOGNIZE`: `unknown_label` if not. If
  the model has no label to `confirm` or to give a region, the error is `no_label`
  and nothing changes.
- `remember` (default true) adds the correction to the corrections memory, where
  autofill and suggestions use it at once. It is kept in the session file right
  away, and reaches the main files with `SAVE_MEMORY` (see there). `ignore` only
  forgets an earlier correction of the sign. If the sign can't be remembered, such
  as a box with no ink, the change is still made: `remembered` is false and
  `memory_error` tells why.
- `autofill` and `lyrics` (default false) are as in `RECOGNIZE`: autofill is done
  again on the page, and the syllables that changed are read again. Without them,
  what was filled in or read before is left as it is.
- One correction can change other items, through autofill and syllables read
  again, so `changed` has every item that is different now, as `RECOGNIZE` gives
  them. An item that wasn't there before is new; none goes away.
- The notes can be different too: ask `GROUP` again.

#### GET_SUGGESTIONS

The labels at the top of the app's list: those whose examples look more like the
sign than its `current` label does, best first. An example is a known sign of the
model, or one of the user's corrections (`from_user`). It works with or without
`autofill`, which only fills in what looks very much like a correction.

- `current` is the item's label, `ignore` for an ignored sign, or `lyric` for a
  removed region. `suggestions` is empty if the current label looks best.
- `limit` (default 3, up to 50) is how many at most.
- A removed region also has `predicted`: what the model would call it, or `null`.
  Signs have it already in their item.
- If the memory can't be used: `memory`.

### Results

| Type | Name | Request | Answer |
| --- | --- | --- | --- |
| `0x50` | `GET_RESULT` | `{ids, min_confidence?, martyria_confidence?}` | the contents of a `.byzocr` file |
| `0x51` ✅ | `SAVE_MEMORY` | | `{corrections, merged, letters}` |

#### SAVE_MEMORY

Corrections are written in two steps, so that each one is safe at once but the
large files aren't written again for each:

- `SET_ITEM` adds a line of a few kilobytes to `corrections.session.jsonl` in the
  data folder: the correction with its embedding, or that one was removed.
- `SAVE_MEMORY` merges those into `corrections.json` and `memory.npz`, and
  empties the session file. Both are read again first, so corrections that the app
  saved meanwhile are kept. A client can send it when its own document is saved,
  or when the user is done with a page.
- The app also merges at `SHUTDOWN`, when the client is gone without one, and when
  the memory is opened and a session is left from before, such as after a crash.
  A merge that is interrupted is done again from the session file, which does no
  harm.
- It also writes the lyrics read with Tesseract on the recognized pages to
  `lyrics.json`. Those are only in memory until then; they can be read again.
- `corrections` is how many the memory has now, `merged` how many changes were
  merged, and `letters` how many letters were written. Without changes, the
  memory's files are not written at all.

## A session

```text
HELLO → LOAD_MODEL → LOAD_IMAGE → REQUEST_IMAGE (raw)
PREPROCESS
PREPROCESS with a mask     after each brush stroke
RECOGNIZE → GROUP
GET_SUGGESTIONS → SET_ITEM → GROUP …
GET_RESULT → SAVE_MEMORY → SHUTDOWN
```

## Left to the client

Zooming, brushes and their undo, the crop box, hiding boxes, and the colors. Also
the minimum confidence: items always come with their confidence, so changing it
needs no request until `GET_RESULT`.

// The OCR app's steps for one image: crop and preprocess it, paint what to
// ignore or keep as faint strokes, then recognize it. The OCR app runs as this
// plugin's backend (manifest.json); window.neanes is the bridge.
import { CropBox } from './cropbox.js';
import { Mask, MaskValue } from './mask.js';
import { grayToRgba, OcrClient, OcrError, Request } from './protocol.js';

const status = document.getElementById('status');
const list = document.getElementById('images');
const stage = document.getElementById('stage');
const optionsForm = document.getElementById('options');
const brushes = document.getElementById('brushes');
const brushSize = document.getElementById('brush-size');
const stepsBar = document.getElementById('steps');
const previousButton = document.getElementById('previous');
const nextButton = document.getElementById('next');
const stepName = document.getElementById('step-name');

const ocr = new OcrClient((bytes) => neanes.backend.write(bytes));
neanes.backend.onData((data) => ocr.receive(data));
neanes.backend.onExit(({ code, error }) => {
  const message = error ?? `The OCR app stopped (exit code ${code}).`;
  ocr.close(new OcrError('stopped', message));
  connection = null;
  setStatus(message, true);
});

let connection = null;

/** Starts the OCR app once and checks that it speaks protocol 1. */
function connect() {
  connection ??= (async () => {
    await neanes.backend.start();
    const { json } = await ocr.request(Request.HELLO, { protocol: 1 });
    return json;
  })().catch((error) => {
    connection = null;
    throw error;
  });
  return connection;
}

function setStatus(text, isError = false) {
  status.textContent = text;
  status.classList.toggle('error', isError);
}

function describe(error) {
  return error.code ? `${error.message} (${error.code})` : error.message;
}

function hint(text) {
  const p = document.createElement('p');
  p.className = 'hint';
  p.textContent = text;
  return p;
}

// --- The image list ---------------------------------------------------------

async function loadList() {
  setStatus('Loading images…');
  try {
    const hello = await connect();
    const { json } = await ocr.request(Request.REQUEST_IMAGE, { list: true });
    renderList(json.images);
    setStatus(
      `OCR ${hello.app_version}: ${json.images.length} image${json.images.length === 1 ? '' : 's'}`,
    );
  } catch (error) {
    setStatus(describe(error), true);
  }
}

function renderList(images) {
  list.replaceChildren(
    ...images.map((image) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.dataset.id = image.id;
      button.toggleAttribute('aria-current', image.id === current?.id);
      const name = document.createElement('span');
      name.className = 'name';
      name.textContent = image.filename ?? `Image ${image.id}`;
      const details = document.createElement('span');
      details.className = 'details';
      details.textContent = [
        `#${image.id}`,
        image.page === null || image.page === undefined ? null : `page ${image.page}`,
        `${image.width} × ${image.height}`,
        image.preprocessed ? 'preprocessed' : null,
        image.mask ? 'mask' : null,
      ]
        .filter(Boolean)
        .join(' · ');
      button.append(name, details);
      button.addEventListener('click', () => openImage(image));
      const item = document.createElement('li');
      item.append(button);
      return item;
    }),
  );
  if (images.length === 0) {
    stage.replaceChildren(hint('The OCR app has no images yet.'));
  }
}

// --- Steps ------------------------------------------------------------------

const Step = Object.freeze({ CROP: 0, ADJUST: 1, RESULT: 2 });

const steps = [
  { name: 'Crop and choose methods', next: 'Preprocess', show: showCrop },
  { name: 'Paint adjustments', next: 'Confirm and run OCR', show: showAdjust },
  { name: 'Recognized', next: null, show: showResult },
];

/**
 * The image being worked on: its raw pixels, crop box, mask, the pages of its
 * last preprocessing and the last recognition.
 */
let current = null;
let step = Step.CROP;
let busy = false;

function setBusy(value) {
  busy = value;
  updateStepsBar();
}

function updateStepsBar() {
  stepsBar.hidden = !current;
  stepName.textContent = `${step + 1}/${steps.length} · ${steps[step].name}`;
  previousButton.disabled = busy || step === Step.CROP;
  nextButton.hidden = steps[step].next === null;
  nextButton.textContent = steps[step].next ?? '';
  nextButton.disabled = busy;
}

function goTo(value) {
  step = value;
  optionsForm.hidden = step !== Step.CROP;
  brushes.hidden = step !== Step.ADJUST;
  updateStepsBar();
  steps[step].show();
}

async function openImage(info) {
  for (const button of list.querySelectorAll('button')) {
    button.toggleAttribute('aria-current', Number(button.dataset.id) === info.id);
  }
  const image = { id: info.id, info, raw: null, cropBox: null, mask: null, pages: [], result: null };
  current = image;
  stage.replaceChildren();
  stepsBar.hidden = true;
  setStatus(`Loading image #${info.id}…`);
  try {
    const { json, data } = await ocr.request(Request.REQUEST_IMAGE, {
      ids: [info.id],
      version: info.mask ? ['raw', 'mask'] : 'raw',
    });
    if (current !== image) {
      return; // Another image was clicked meanwhile.
    }
    const pixels = (entry) => data.subarray(entry.offset, entry.offset + entry.size);
    const raw = json.images.find((entry) => entry.version === 'raw');
    image.raw = { ...raw, pixels: pixels(raw) };
    image.mask = new Mask(raw.width, raw.height);
    const saved = json.images.find((entry) => entry.version === 'mask');
    if (saved) {
      image.mask.setBase(pixels(saved));
    }
    setStatus(`Image #${info.id}: ${raw.width} × ${raw.height}`);
    goTo(Step.CROP);
  } catch (error) {
    if (current === image) {
      setStatus(describe(error), true);
    }
  }
}

previousButton.addEventListener('click', () => goTo(step - 1));
nextButton.addEventListener('click', async () => {
  const image = current;
  setBusy(true);
  try {
    if (step === Step.CROP) {
      setStatus('Preprocessing…');
      image.pages = await preprocess(image);
      setStatus(pagesStatus(image.pages));
    } else if (step === Step.ADJUST) {
      await live.settled();
      setStatus('Running OCR…');
      image.result = await recognize(image);
      setStatus(resultStatus(image.result));
    }
    if (current === image) {
      goTo(step + 1);
    }
  } catch (error) {
    if (current === image) {
      setStatus(describe(error), true);
    }
  } finally {
    setBusy(false);
  }
});

// --- Requests ---------------------------------------------------------------

function readOptions(image) {
  const form = new FormData(optionsForm);
  const options = {};
  for (const [method, size] of [
    ['deskew', 'deskew_max_angle'],
    ['despeckle', 'despeckle_size'],
    ['close', 'close_size'],
  ]) {
    if (form.has(method)) {
      options[method] = true;
      options[size] = Number(form.get(size));
    }
  }
  if (!image.cropBox.isWhole) {
    options.crop = image.cropBox.rect;
  }
  return options;
}

/** Preprocesses the raw image anew with the options and the whole mask. */
async function preprocess(image) {
  const json = { ids: [image.id], from: 'raw', options: readOptions(image) };
  let data;
  if (!image.mask.isEmpty) {
    data = await image.mask.toPng();
    json.masks = [{ id: image.id, offset: 0, size: data.length }];
  }
  const answer = await ocr.request(Request.PREPROCESS, json, { data });
  return answer.json.images.map((page) => ({
    ...page,
    pixels: answer.data.subarray(page.offset, page.offset + page.size),
  }));
}

function recognize(image) {
  return ocr
    .request(
      Request.RECOGNIZE,
      { ids: [image.id] },
      {
        onProgress: ({ done, total, text }) =>
          setStatus(`${text ?? 'Running OCR'}… ${total ? `${done}/${total}` : ''}`),
      },
    )
    .then(({ json }) => json);
}

function pagesStatus(pages) {
  const turns = pages
    .map((page) => page.deskew_angle)
    .filter((angle) => angle !== null && angle !== undefined)
    .map((angle) => `${angle.toFixed(2)}°`);
  return `Preprocessed: ${pages.map((page) => `${page.width} × ${page.height}`).join(', ')}${
    turns.length ? `, turned ${turns.join(', ')}` : ''
  }`;
}

function resultStatus(result) {
  const count = (kind) =>
    result.pages.reduce(
      (sum, page) => sum + page.items.filter((item) => item.kind === kind).length,
      0,
    );
  return `Recognized ${count('sign')} signs, ${count('lyric')} lyric regions, ${count('ignored')} ignored`;
}

// --- Drawing pages ----------------------------------------------------------

function pageCanvas(page) {
  const canvas = document.createElement('canvas');
  drawPage(canvas, page);
  return canvas;
}

function drawPage(canvas, page) {
  canvas.width = page.width;
  canvas.height = page.height;
  canvas
    .getContext('2d')
    .putImageData(new ImageData(grayToRgba(page.pixels), page.width, page.height), 0, 0);
}

function figure(frame, caption) {
  const element = document.createElement('figure');
  element.append(frame);
  if (caption) {
    const text = document.createElement('figcaption');
    text.textContent = caption;
    element.append(text);
  }
  return element;
}

// --- Step 1: crop -----------------------------------------------------------

function showCrop() {
  const image = current;
  const frame = document.createElement('div');
  frame.className = 'frame';
  frame.append(pageCanvas(image.raw));
  // The box is kept, so that going back keeps the crop.
  const rect = image.cropBox?.rect;
  image.cropBox = new CropBox(frame, rect);
  stage.replaceChildren(figure(frame));
}

document.getElementById('reset-crop').addEventListener('click', () => current?.cropBox.reset());

// --- Step 2: paint adjustments ------------------------------------------------

let tool = 'ignore';
const toolValues = { ignore: MaskValue.IGNORE, faint: MaskValue.FAINT, erase: MaskValue.NONE };

for (const button of brushes.querySelectorAll('[data-tool]')) {
  button.addEventListener('click', () => {
    tool = button.dataset.tool;
    for (const other of brushes.querySelectorAll('[data-tool]')) {
      other.setAttribute('aria-pressed', String(other === button));
    }
  });
}

document.getElementById('undo').addEventListener('click', undo);
document.getElementById('clear').addEventListener('click', () => {
  current.mask.clear();
  redrawOverlays();
  live.refresh();
});
document.addEventListener('keydown', (event) => {
  if (step === Step.ADJUST && (event.ctrlKey || event.metaKey) && event.key === 'z') {
    event.preventDefault();
    undo();
  }
});

function undo() {
  if (current.mask.undo()) {
    redrawOverlays();
    live.refresh();
  }
}

/** The page views of the adjust step: {page, canvas, overlay, toPage}. */
let views = [];

function showAdjust() {
  showPages(current.pages);
}

function showPages(pages) {
  const sameShape =
    views.length === pages.length &&
    views.every(
      (view, i) =>
        view.canvas.isConnected &&
        view.page.width === pages[i].width &&
        view.page.height === pages[i].height,
    );
  if (sameShape) {
    // Keep the elements, so that a stroke being painted goes on.
    views.forEach((view, i) => {
      drawPage(view.canvas, pages[i]);
      setTransform(view, pages[i]);
    });
  } else {
    views = pages.map((page) => {
      const frame = document.createElement('div');
      frame.className = 'frame';
      const canvas = pageCanvas(page);
      const overlay = document.createElement('canvas');
      overlay.className = 'overlay';
      overlay.width = page.width;
      overlay.height = page.height;
      frame.append(canvas, overlay);
      const view = { page, canvas, overlay, frame };
      setTransform(view, page);
      overlay.addEventListener('pointerdown', (event) => paint(event, view));
      return view;
    });
    stage.replaceChildren(...views.map((view) => figure(view.frame, view.page.page_area)));
  }
  redrawOverlays();
}

// `transform` turns raw image coordinates into page coordinates.
function setTransform(view, page) {
  const [[a, c, e], [b, d, f]] = page.transform;
  view.page = page;
  view.toPage = new DOMMatrix([a, b, c, d, e, f]);
  view.toRaw = view.toPage.inverse();
  view.scale = Math.sqrt(Math.abs(a * d - b * c));
}

let redrawQueued = false;

function redrawOverlays() {
  if (redrawQueued) {
    return;
  }
  redrawQueued = true;
  requestAnimationFrame(() => {
    redrawQueued = false;
    for (const view of views) {
      const context = view.overlay.getContext('2d');
      context.resetTransform();
      context.clearRect(0, 0, view.overlay.width, view.overlay.height);
      context.setTransform(view.toPage);
      context.globalAlpha = 0.45;
      context.drawImage(current.mask.canvas, 0, 0);
    }
  });
}

function paint(event, view) {
  if (event.button !== 0) {
    return;
  }
  event.preventDefault();
  const overlay = view.overlay;
  overlay.setPointerCapture(event.pointerId);
  const toRaw = (pointer) => {
    const bounds = overlay.getBoundingClientRect();
    const x = ((pointer.clientX - bounds.left) * overlay.width) / bounds.width;
    const y = ((pointer.clientY - bounds.top) * overlay.height) / bounds.height;
    const point = view.toRaw.transformPoint({ x, y });
    return { x: point.x, y: point.y };
  };
  const mask = current.mask;
  mask.begin(toolValues[tool], Number(brushSize.value) / view.scale, toRaw(event));
  redrawOverlays();

  const move = (moveEvent) => {
    for (const pointer of moveEvent.getCoalescedEvents?.() ?? [moveEvent]) {
      mask.extend(toRaw(pointer));
    }
    redrawOverlays();
  };
  const end = () => {
    overlay.removeEventListener('pointermove', move);
    overlay.removeEventListener('pointerup', end);
    overlay.removeEventListener('pointercancel', end);
    live.refresh();
  };
  overlay.addEventListener('pointermove', move);
  overlay.addEventListener('pointerup', end);
  overlay.addEventListener('pointercancel', end);
}

/**
 * Preprocesses again after each stroke. Strokes made while a request runs are
 * sent together once it is answered, so that the page never falls behind.
 */
const live = (() => {
  let running = null;
  let again = false;
  return {
    refresh() {
      if (running) {
        again = true;
        return;
      }
      const image = current;
      setStatus('Updating…');
      running = preprocess(image)
        .then((pages) => {
          image.pages = pages;
          if (current === image && step === Step.ADJUST) {
            showPages(pages);
            setStatus(pagesStatus(pages));
          }
        })
        .catch((error) => setStatus(describe(error), true))
        .finally(() => {
          running = null;
          if (again) {
            again = false;
            live.refresh();
          }
        });
    },
    /** Waits for the strokes so far to be preprocessed. */
    async settled() {
      while (running) {
        await running;
      }
    },
  };
})();

// --- Step 3: recognized -------------------------------------------------------

function showResult() {
  stage.replaceChildren(
    ...current.pages.map((page) => {
      const frame = document.createElement('div');
      frame.className = 'frame';
      frame.append(pageCanvas(page));
      return figure(frame, page.page_area);
    }),
  );
}

document.getElementById('refresh').addEventListener('click', loadList);
loadList();

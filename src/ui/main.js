// The OCR app's steps for one image: crop and preprocess it, paint what to
// ignore or keep as faint strokes, then recognize it and correct what it
// found. The OCR app runs as this plugin's backend (manifest.json);
// window.neanes is the bridge.
import {
  createBoxLayer,
  currentChoice,
  drawBoxes,
  isLeftOut,
  MIN_CONFIDENCE,
  percent,
} from './boxes.js';
import { Chooser } from './chooser.js';
import { CropBox } from './cropbox.js';
import { IGNORE, Labels, LYRIC } from './labels.js';
import { Mask, MaskValue } from './mask.js';
import { grayToRgba, OcrClient, OcrError, Request } from './protocol.js';

const status = document.getElementById('status');
const list = document.getElementById('images');
const stageArea = document.getElementById('stage-area');
const stage = document.getElementById('stage');
const optionsForm = document.getElementById('options');
const resultOptions = document.getElementById('result-options');
const brushes = document.getElementById('brushes');
const selectTool = document.getElementById('select-tool');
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

// --- Names of the labels ------------------------------------------------------
// Neanes names the neumes in its own language; they follow it when it changes.

const labels = new Labels();

async function loadNeumeNames() {
  // An older Neanes has no names to give: the labels are shown as they are.
  if (!neanes.i18n) {
    return;
  }
  try {
    labels.names = (await neanes.i18n.neumeNames()).names;
  } catch (error) {
    console.warn(`No neume names from Neanes: ${error.message}`);
    return;
  }
  if (step === Step.RESULT) {
    drawResult();
    showPanel();
  }
}

neanes.i18n?.onLanguageChange(loadNeumeNames);

// --- The image list ---------------------------------------------------------

/** Loads the list again; resolves to the images, or null if it failed. */
async function loadList() {
  setStatus('Loading images…');
  const loading = document.createElement('li');
  loading.className = 'loading';
  loading.append(spinner(), 'Loading images…');
  list.replaceChildren(loading);
  try {
    const hello = await connect();
    const { json } = await ocr.request(Request.REQUEST_IMAGE, { list: true });
    renderList(json.images);
    setStatus(
      `OCR ${hello.app_version}: ${json.images.length} image${json.images.length === 1 ? '' : 's'}`,
    );
    return json.images;
  } catch (error) {
    list.replaceChildren();
    setStatus(describe(error), true);
    return null;
  }
}

// --- Adding images ------------------------------------------------------------
// Each file is sent as data, one LOAD_IMAGE each, as the protocol takes one
// image file per request. Then the first new image is opened.

const addButton = document.getElementById('add-image');
const fileInput = document.getElementById('image-files');

addButton.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', async () => {
  const files = [...fileInput.files];
  fileInput.value = '';
  if (files.length === 0) {
    return;
  }
  addButton.disabled = true;
  const added = [];
  const failed = [];
  try {
    await connect();
    for (const [i, file] of files.entries()) {
      setStatus(`Adding ${file.name} (${i + 1}/${files.length})…`);
      try {
        const { json } = await ocr.request(
          Request.LOAD_IMAGE,
          { filename: file.name },
          { data: new Uint8Array(await file.arrayBuffer()) },
        );
        added.push(...json.images);
      } catch (error) {
        failed.push(`${file.name}: ${describe(error)}`);
      }
    }
  } catch (error) {
    failed.push(describe(error));
  } finally {
    addButton.disabled = false;
  }
  const images = await loadList();
  if (failed.length) {
    // Left on screen: opening an image would replace the message.
    setStatus(`Not added: ${failed.join('; ')}`, true);
    return;
  }
  const first = added[0] && images?.find((image) => image.id === added[0].id);
  if (first) {
    openImage(first);
  }
});

// --- Resizing the image list ----------------------------------------------------
// Beside the pages, the splitter sets the list's width; above them, in a
// narrow pane, its height. Each is kept for next time.

const main = document.querySelector('main');
const nav = document.querySelector('nav');
const splitter = document.getElementById('splitter');
const wideLayout = window.matchMedia('(min-width: 520px)');
const MIN_LIST = 80;
const MIN_PAGES = 150;

for (const property of ['--nav-width', '--nav-height']) {
  const saved = localStorage.getItem(`ocr${property}`);
  if (saved) {
    main.style.setProperty(property, saved);
  }
}

function resizeList(size) {
  const property = wideLayout.matches ? '--nav-width' : '--nav-height';
  const room = wideLayout.matches ? main.clientWidth : main.clientHeight;
  const value = `${Math.round(Math.min(Math.max(size, MIN_LIST), room - MIN_PAGES))}px`;
  main.style.setProperty(property, value);
  localStorage.setItem(`ocr${property}`, value);
}

function listSize() {
  const bounds = nav.getBoundingClientRect();
  return wideLayout.matches ? bounds.width : bounds.height;
}

function updateSplitter() {
  splitter.setAttribute('aria-orientation', wideLayout.matches ? 'vertical' : 'horizontal');
}
wideLayout.addEventListener('change', updateSplitter);
updateSplitter();

splitter.addEventListener('pointerdown', (event) => {
  if (event.button !== 0) {
    return;
  }
  event.preventDefault();
  splitter.setPointerCapture(event.pointerId);
  splitter.classList.add('dragging');
  const start = { x: event.clientX, y: event.clientY, size: listSize() };
  const move = (moveEvent) =>
    resizeList(
      start.size +
        (wideLayout.matches ? moveEvent.clientX - start.x : moveEvent.clientY - start.y),
    );
  const end = () => {
    splitter.classList.remove('dragging');
    splitter.removeEventListener('pointermove', move);
    splitter.removeEventListener('pointerup', end);
    splitter.removeEventListener('pointercancel', end);
  };
  splitter.addEventListener('pointermove', move);
  splitter.addEventListener('pointerup', end);
  splitter.addEventListener('pointercancel', end);
});

splitter.addEventListener('keydown', (event) => {
  const keys = wideLayout.matches
    ? { ArrowLeft: -16, ArrowRight: 16 }
    : { ArrowUp: -16, ArrowDown: 16 };
  if (event.key in keys) {
    event.preventDefault();
    resizeList(listSize() + keys[event.key]);
  }
});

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
  { name: 'Correct the signs', next: null, show: showResult },
];

/**
 * The image being worked on: its raw pixels, crop box, mask, the pages of its
 * last preprocessing, the last recognition (`result`) and the corrections made
 * to it since (`edits`).
 */
let current = null;
let step = Step.CROP;
// `busy` while a step's own request runs; `updating` while the work queue
// runs: strokes preprocessed, OCR run again, corrections (see `enqueue`).
let busy = false;
let updating = false;

function setUpdating(value) {
  updating = value;
  stage.classList.toggle('updating', value);
  updateStepsBar();
  showPanel();
}

function setBusy(value) {
  busy = value;
  updateStepsBar();
}

/** Neanes' spinner: a turning circle-notch (style.css). */
function spinner() {
  const icon = document.createElement('neanes-icon');
  icon.setAttribute('name', 'circle-notch');
  icon.className = 'spinner';
  return icon;
}

function updateStepsBar() {
  const working = busy || updating;
  stepsBar.hidden = !current;
  stepName.textContent = `${step + 1}/${steps.length} · ${steps[step].name}`;
  previousButton.disabled = busy || step === Step.CROP;
  nextButton.hidden = steps[step].next === null;
  // While the OCR app works, the step's button is greyed out and spins.
  nextButton.replaceChildren(steps[step].next ?? '');
  if (working) {
    nextButton.prepend(spinner());
  }
  nextButton.setAttribute('aria-busy', String(working));
  nextButton.disabled = working;
}

function goTo(value) {
  step = value;
  optionsForm.hidden = step !== Step.CROP;
  // The brushes stay for the last step, which can also select boxes.
  brushes.hidden = step === Step.CROP;
  selectTool.hidden = step !== Step.RESULT;
  resultOptions.hidden = step !== Step.RESULT;
  if (step === Step.RESULT) {
    setTool('select');
  } else if (tool === 'select') {
    setTool('ignore');
  }
  stage.classList.toggle('zoomable', step !== Step.CROP);
  selection = null;
  updateStepsBar();
  steps[step].show();
  showPanel();
}

async function openImage(info) {
  for (const button of list.querySelectorAll('button')) {
    button.toggleAttribute('aria-current', Number(button.dataset.id) === info.id);
  }
  const image = {
    id: info.id,
    info,
    raw: null,
    cropBox: null,
    mask: null,
    pages: [],
    result: null,
    edits: [],
  };
  current = image;
  selection = null;
  editorGroups = [];
  showPanel();
  setZoom(1);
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
      await settled();
      setStatus('Running OCR…');
      image.result = await recognize(image);
      image.edits = [];
      setStatus(`${resultStatus(image.result)}; sending to Neanes…`);
      await sendAndReport(image, resultStatus(image.result));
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

/** Autofill and Tesseract, as chosen below the brushes. */
function recognitionFlags() {
  return {
    autofill: resultOptions.elements.autofill.checked,
    lyrics: resultOptions.elements.lyrics.checked,
  };
}

async function recognize(image) {
  try {
    const { json } = await ocr.request(
      Request.RECOGNIZE,
      { ids: [image.id], ...recognitionFlags() },
      {
        onProgress: ({ done, total, text }) =>
          setStatus(`${text ?? 'Running OCR'}… ${total ? `${done}/${total}` : ''}`),
      },
    );
    labels.labels = json.labels;
    return json;
  } catch (error) {
    if (error.code === 'no_tesseract') {
      // So that the next run works; the error says why.
      resultOptions.elements.lyrics.checked = false;
      saveResultOptions();
    }
    throw error;
  }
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

// The brushes; 'pan', which drags the page instead of painting; and, in the
// last step, 'select', which selects boxes.
let tool = 'ignore';
const toolValues = { ignore: MaskValue.IGNORE, faint: MaskValue.FAINT, erase: MaskValue.NONE };

function setTool(name) {
  tool = name;
  for (const button of brushes.querySelectorAll('[data-tool]')) {
    button.setAttribute('aria-pressed', String(button.dataset.tool === name));
  }
  stage.classList.toggle('selecting', name === 'select');
  updatePanning();
}

for (const button of brushes.querySelectorAll('[data-tool]')) {
  button.addEventListener('click', () => setTool(button.dataset.tool));
}

/** After the mask changed: preprocess again, and in the last step run OCR. */
function maskChanged() {
  redrawOverlays();
  refresh({ preprocess: true });
}

document.getElementById('undo').addEventListener('click', undo);
document.getElementById('clear').addEventListener('click', () => {
  current.mask.clear();
  maskChanged();
});
document.addEventListener('keydown', (event) => {
  if (step !== Step.CROP && (event.ctrlKey || event.metaKey) && event.key === 'z') {
    event.preventDefault();
    undo();
  }
});

function undo() {
  if (current.mask.undo()) {
    maskChanged();
  }
}

/** The page views of the last two steps: {page, canvas, overlay, boxes, toPage}. */
let views = [];

function showAdjust() {
  showPages(current.pages);
  for (const view of views) {
    view.boxes.replaceChildren();
  }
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
      const boxes = createBoxLayer(page);
      frame.append(canvas, overlay, boxes);
      const view = { page, canvas, overlay, boxes, frame };
      setTransform(view, page);
      overlay.addEventListener('pointerdown', (event) => paint(event, view));
      boxes.addEventListener('click', (event) => clickBoxes(event, view));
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
  // Other buttons, the hand tool and Ctrl+drag pan (see below).
  if (event.button !== 0 || isPanning(event) || tool === 'select') {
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
    refresh({ preprocess: true });
  };
  overlay.addEventListener('pointermove', move);
  overlay.addEventListener('pointerup', end);
  overlay.addEventListener('pointercancel', end);
}

// --- Zoom and pan in the last two steps --------------------------------------
// Zoom is relative to fitting the pane's width. The wheel (or a pinch) zooms
// about the pointer. Dragging with the hand tool, with Ctrl held, or with the
// middle button pans.

function canZoom() {
  return step !== Step.CROP && current !== null;
}

const MIN_ZOOM = 1;
const MAX_ZOOM = 12;
const ZOOM_STEP = 1.25;
const zoomLabel = document.getElementById('zoom-fit');
let zoom = 1;
let ctrlHeld = false;

/** `anchor` is a point in the window that stays put; the pane's center by default. */
function setZoom(value, anchor) {
  value = Math.min(Math.max(value, MIN_ZOOM), MAX_ZOOM);
  const bounds = stage.getBoundingClientRect();
  const ax = (anchor?.x ?? bounds.left + stage.clientWidth / 2) - bounds.left;
  const ay = (anchor?.y ?? bounds.top + stage.clientHeight / 2) - bounds.top;
  const x = stage.scrollLeft + ax;
  const y = stage.scrollTop + ay;
  const ratio = value / zoom;
  zoom = value;
  stage.style.setProperty('--zoom', String(zoom));
  stage.scrollLeft = x * ratio - ax;
  stage.scrollTop = y * ratio - ay;
  zoomLabel.textContent = zoom === 1 ? 'Fit' : `${Math.round(zoom * 100)}%`;
  document.getElementById('zoom-out').disabled = zoom <= MIN_ZOOM;
  document.getElementById('zoom-in').disabled = zoom >= MAX_ZOOM;
}

document.getElementById('zoom-in').addEventListener('click', () => setZoom(zoom * ZOOM_STEP));
document.getElementById('zoom-out').addEventListener('click', () => setZoom(zoom / ZOOM_STEP));
zoomLabel.addEventListener('click', () => setZoom(1));

stage.addEventListener(
  'wheel',
  (event) => {
    if (!canZoom() || event.deltaY === 0) {
      return;
    }
    // Instead of scrolling; with Ctrl, also instead of zooming the page.
    event.preventDefault();
    const factor = Math.exp(-event.deltaY * (event.deltaMode === 1 ? 0.05 : 0.002));
    setZoom(zoom * factor, { x: event.clientX, y: event.clientY });
  },
  { passive: false },
);

/** Whether a drag pans: the hand tool, or Ctrl held (during `event`). */
function isPanning(event) {
  return tool === 'pan' || ctrlHeld || Boolean(event?.ctrlKey);
}

function updatePanning() {
  stage.classList.toggle('panning', isPanning());
}

// Holding Ctrl pans for as long as it is held, whichever tool is chosen. The
// key events only show it in the cursor: a drag reads Ctrl from the pointer
// event, as the page may not have the keyboard focus.
document.addEventListener('keydown', (event) => {
  if (event.key === 'Control' && canZoom()) {
    ctrlHeld = true;
    updatePanning();
  }
});
document.addEventListener('keyup', (event) => {
  if (event.key === 'Control') {
    ctrlHeld = false;
    updatePanning();
  }
});
window.addEventListener('blur', () => {
  ctrlHeld = false;
  updatePanning();
});

stage.addEventListener('pointerdown', (event) => {
  if (!canZoom() || !(event.button === 1 || (event.button === 0 && isPanning(event)))) {
    return;
  }
  event.preventDefault(); // also no middle-button autoscroll
  stage.setPointerCapture(event.pointerId);
  stage.classList.add('dragging');
  const start = { x: event.clientX, y: event.clientY, left: stage.scrollLeft, top: stage.scrollTop };
  const move = (moveEvent) => {
    stage.scrollLeft = start.left - (moveEvent.clientX - start.x);
    stage.scrollTop = start.top - (moveEvent.clientY - start.y);
  };
  const end = () => {
    stage.classList.remove('dragging');
    stage.removeEventListener('pointermove', move);
    stage.removeEventListener('pointerup', end);
    stage.removeEventListener('pointercancel', end);
  };
  stage.addEventListener('pointermove', move);
  stage.addEventListener('pointerup', end);
  stage.addEventListener('pointercancel', end);
});

// --- The work queue -----------------------------------------------------------
// What runs while the user goes on painting or correcting: preprocessing after
// a stroke, OCR run again, corrections. One task at a time, so that each works
// on what the one before left.

let queue = Promise.resolve();
let queued = 0;

function enqueue(task) {
  queued++;
  setUpdating(true);
  const run = queue
    .then(task)
    .catch((error) => setStatus(describe(error), true))
    .finally(() => {
      queued--;
      if (queued === 0) {
        setUpdating(false);
      }
    });
  queue = run;
  return run;
}

/** Waits for the queue to be done. */
async function settled() {
  while (queued) {
    await queue;
  }
}

/** The refresh that waits for its turn, which more strokes join. */
let waiting = null;

/**
 * Runs `preprocess` (after the mask changed) or `recognize` (after the options
 * of the OCR changed) again. Strokes made meanwhile are sent together, so the
 * page never falls behind. In the last step, preprocessing is followed by
 * the OCR, edge detection and all.
 */
function refresh({ preprocess = false, recognize = false }) {
  if (waiting?.image === current) {
    waiting.preprocess ||= preprocess;
    waiting.recognize ||= recognize;
    return;
  }
  const job = { image: current, preprocess, recognize };
  waiting = job;
  enqueue(async () => {
    if (waiting === job) {
      waiting = null;
    }
    if (current === job.image) {
      await runRefresh(job);
    }
  });
}

async function runRefresh({ image, preprocess: again, recognize: recognizeAgain }) {
  if (again) {
    setStatus('Updating…');
    image.pages = await preprocess(image);
    // Its boxes, and the corrections of them, are of the old page.
    image.result = null;
    image.edits = [];
    if (current !== image) {
      return;
    }
    if (step === Step.ADJUST) {
      showPages(image.pages);
    }
    setStatus(pagesStatus(image.pages));
  }
  if (step !== Step.RESULT || !(again || recognizeAgain) || current !== image) {
    return;
  }
  setStatus('Running OCR…');
  const result = await recognize(image);
  // The same page gives the same boxes, and so the same items: what was
  // corrected is corrected again. Not remembered twice.
  for (const edit of image.edits) {
    try {
      const { json } = await setItem(image, edit, false);
      applyChanges(result, json.changed);
    } catch (error) {
      console.warn(`Correction of #${edit.item} not made again: ${error.message}`);
    }
  }
  image.result = result;
  if (current === image && step === Step.RESULT) {
    showResult();
    // New boxes have new numbers; the same boxes keep theirs.
    select(again ? null : selection);
  }
  await sendAndReport(image, resultStatus(result));
}

// --- The score in Neanes --------------------------------------------------------
// Each time the OCR runs in the last step, the app puts the signs together into
// notes (GET_RESULT) and the whole result goes to the editor, where it replaces
// the score of the image's document. Each image has a document of its own,
// made the first time; one that was closed is made again.

/** The Neanes document of each image, by image id. */
const documents = new Map();

async function sendToEditor(image) {
  const { json } = await ocr.request(Request.GET_RESULT, { ids: [image.id] });
  const { info } = image;
  const answer = await neanes.editor.importOcr(json, {
    documentId: documents.get(image.id) ?? null,
    title: info.page === null ? info.filename : `${info.filename} (${info.page + 1})`,
  });
  documents.set(image.id, answer.documentId);
  // The groups, and the element in the editor each one became
  image.groups = json.pages.map((page) => ({ pageArea: page.page_area, groups: page.groups }));
  image.elements = new Map();
  image.groupOfElement = new Map();
  for (const { elementRef, pageArea, group } of answer.groups ?? []) {
    image.elements.set(groupKey(pageArea, group), elementRef);
    image.groupOfElement.set(elementRef, groupKey(pageArea, group));
  }
  // The new score has new elements: select the corrected box's again.
  if (current === image && selection) {
    await selectInEditor(selection);
  }
  return answer;
}

// --- Selection shared with the editor -------------------------------------------
// Selecting in the editor outlines the groups of the selected elements on the
// page and hides the other boxes, which can still be clicked. Clicking a box
// selects the element of its group in the editor; clicking the page clears it.

/** Keys of the groups selected in the editor, of the current image. */
let editorGroups = [];

function groupKey(pageArea, group) {
  return `${pageArea}:${group}`;
}

/** The numbers of the items a group was made of, its lyrics too. */
function groupItems(group) {
  const { items } = group;
  const numbers = Array.isArray(items)
    ? [...items]
    : [
        items.base,
        ...(items.joined ?? []),
        ...(items.support ?? []),
        ...(items.vareia === undefined ? [] : [items.vareia]),
      ];
  return group.lyrics ? [...numbers, ...group.lyrics.items] : numbers;
}

function pageGroups(image, pageArea) {
  return image?.groups?.find((page) => page.pageArea === pageArea)?.groups ?? [];
}

/**
 * The group of an item that is an element in the editor: the one it starts,
 * or else the first it is part of (an item can be in two).
 */
function groupOfItem(image, pageArea, item) {
  const linked = pageGroups(image, pageArea).filter((group) =>
    image.elements.has(groupKey(pageArea, group.group)),
  );
  return (
    linked.find((group) => !Array.isArray(group.items) && group.items.base === item) ??
    linked.find((group) => groupItems(group).includes(item)) ??
    null
  );
}

/** The groups of a page that are selected in the editor. */
function selectedGroups(pageArea) {
  return pageGroups(current, pageArea).filter((group) =>
    editorGroups.includes(groupKey(pageArea, group.group)),
  );
}

/** Selects the element of the group of a box in the editor, or nothing. */
async function selectInEditor(value) {
  const image = current;
  const documentId = documents.get(image?.id);
  if (documentId === undefined || !image.elements) {
    return;
  }
  const group = value && groupOfItem(image, value.pageArea, value.item);
  const elementRef = group && image.elements.get(groupKey(value.pageArea, group.group));
  try {
    await neanes.editor.select(documentId, elementRef ? [elementRef] : []);
  } catch (error) {
    setStatus(`Not selected in Neanes: ${describe(error)}`, true);
  }
}

neanes.editor.onSelectionChange(({ documentId, elementRefs = [] }) => {
  const image = current;
  editorGroups =
    image?.groupOfElement && documentId === documents.get(image.id)
      ? elementRefs.map((ref) => image.groupOfElement.get(ref)).filter(Boolean)
      : [];
  if (step !== Step.RESULT) {
    return;
  }
  // A box being corrected that is hidden now is let go.
  if (
    selection &&
    editorGroups.length > 0 &&
    !selectedGroups(selection.pageArea).some((group) => groupItems(group).includes(selection.item))
  ) {
    select(null);
  } else {
    drawResult();
  }
});

/** Sends the result, then shows `status` with how it went. */
async function sendAndReport(image, status, isError = false) {
  try {
    const { elementCount, created } = await sendToEditor(image);
    setStatus(
      `${status}; ${created ? 'made a score of' : 'score updated with'} ${elementCount} elements`,
      isError,
    );
  } catch (error) {
    setStatus(`${status}; not sent to Neanes: ${describe(error)}`, true);
  }
}

// --- Step 3: correct the signs ------------------------------------------------
// The boxes of what was found are drawn over the page; what each one is shows
// in its tooltip. Clicking one with the select tool opens the panel to correct
// it, as the OCR app's "Selected item" does. Each correction runs autofill and
// Tesseract again on the page; a stroke of a brush runs it all again.

const panel = document.getElementById('item-panel');
const itemTitle = document.getElementById('item-title');
const itemState = document.getElementById('item-state');
const itemModel = document.getElementById('item-model');
const sureButton = document.getElementById('item-sure');
const chooser = new Chooser(document.getElementById('item-choice'), choose);

/** {pageArea, item} of the selected box, or null. */
let selection = null;
/** GET_SUGGESTIONS for the selection, once it is answered. */
let suggestions = null;

function showResult() {
  showPages(current.pages);
  drawResult();
}

function drawResult() {
  const result = current?.result;
  const showLines = resultOptions.elements.lines.checked;
  for (const view of views) {
    const page = result?.pages.find((candidate) => candidate.page_area === view.page.page_area);
    if (page) {
      const selected = selection?.pageArea === page.page_area ? selection.item : null;
      const groups = selectedGroups(page.page_area);
      drawBoxes(view.boxes, page, {
        labels,
        showLines,
        selected,
        shown: editorGroups.length > 0 ? new Set(groups.flatMap(groupItems)) : null,
        groupBoxes: groups.map((group) => group.box),
      });
    } else {
      view.boxes.replaceChildren();
    }
  }
}

function clickBoxes(event, view) {
  if (step !== Step.RESULT || tool !== 'select' || isPanning(event)) {
    return;
  }
  const box = event.target.closest('[data-item]');
  const value = box ? { pageArea: view.page.page_area, item: Number(box.dataset.item) } : null;
  select(value);
  selectInEditor(value);
}

function select(value) {
  selection = value;
  suggestions = null;
  drawResult();
  showPanel();
  if (value) {
    loadSuggestions(value);
  }
}

/** Lets go of the box, here and in the editor. */
function deselect() {
  select(null);
  selectInEditor(null);
}

document.getElementById('item-close').addEventListener('click', deselect);
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && (selection || editorGroups.length > 0)) {
    deselect();
  }
});

function selectedItem() {
  const page = current?.result?.pages.find(
    (candidate) => candidate.page_area === selection?.pageArea,
  );
  return page?.items.find((item) => item.item === selection.item) ?? null;
}

async function loadSuggestions(wanted) {
  const image = current;
  try {
    const { json } = await ocr.request(Request.GET_SUGGESTIONS, {
      id: image.id,
      page_area: wanted.pageArea,
      item: wanted.item,
      limit: 3,
    });
    if (selection === wanted) {
      suggestions = json;
      showPanel();
    }
  } catch (error) {
    // Without the memory there are no suggestions; the list still works.
    if (selection === wanted) {
      suggestions = { suggestions: [], predicted: null };
      showPanel();
      setStatus(`No suggestions: ${describe(error)}`, true);
    }
  }
}

// The panel covers the bottom of the pages; they can scroll from under it.
new ResizeObserver(() =>
  stageArea.style.setProperty('--panel-height', `${panel.hidden ? 0 : panel.offsetHeight}px`),
).observe(panel);

function showPanel() {
  const item = step === Step.RESULT && selection ? selectedItem() : null;
  panel.hidden = item === null;
  stageArea.classList.toggle('has-panel', item !== null);
  if (item === null) {
    chooser.close();
    return;
  }

  const [x, y, w, h] = item.box;
  if (item.kind === 'lyric') {
    itemTitle.textContent = `Removed region #${item.item}`;
    const lines = [`At ${x}, ${y} (${w} × ${h}), removed as: ${item.reasons.join(', ')}`];
    if (item.text !== undefined) {
      lines.push(`Text: ${item.text} (${percent(item.confidence)})`);
    }
    itemState.textContent = lines.join('\n');
  } else {
    itemTitle.textContent = `Detection #${item.item}, line ${item.line}`;
    itemState.textContent = describeSignState(item);
  }

  // A region's prediction comes with its suggestions.
  const prediction = item.kind === 'lyric' ? suggestions?.predicted : item.predicted;
  itemModel.className = '';
  if (prediction === undefined) {
    itemModel.textContent = 'Model: …';
  } else if (prediction === null) {
    itemModel.textContent = 'Model: no prediction (not a detectable shape)';
  } else {
    itemModel.textContent = `Model: ${labels.name(prediction.label)} ${percent(prediction.confidence)}`;
    itemModel.className = `prediction ${confidenceClass(prediction.confidence)}`;
  }

  const sections = labels.sections();
  if (suggestions?.suggestions.length) {
    const texts = new Map(
      sections.flatMap((section) => section.options).map((option) => [option.value, option.text]),
    );
    sections.unshift({
      title: 'Suggested',
      className: 'suggested',
      options: suggestions.suggestions.map((suggestion) => ({
        value: suggestion.label,
        text: texts.get(suggestion.label) ?? labels.name(suggestion.label),
        hint: `Looks like ${suggestion.from_user ? 'one of your corrections' : 'a known sign'} (similarity ${suggestion.similarity.toFixed(2)})`,
      })),
    });
  }
  chooser.setSections(sections);
  const choice = currentChoice(item);
  chooser.setValue(choice, labels.name(choice));
  chooser.disabled = updating;
  sureButton.disabled = updating || !needsConfirmation(item);
}

function describeSignState(item) {
  if (item.kind === 'ignored') {
    return 'Ignored by you';
  }
  if (item.label === null) {
    return 'Not classified';
  }
  if (item.set_by === 'user') {
    return 'Set by you (100%)';
  }
  if (item.set_by === 'memory') {
    return `Filled in from your corrections (similarity ${item.similarity.toFixed(2)})`;
  }
  if (isLeftOut(item)) {
    return `Left out of the notes: ${percent(item.confidence)} is not above ${percent(MIN_CONFIDENCE)}`;
  }
  return `Kept (${percent(item.confidence)})`;
}

function confidenceClass(confidence) {
  if (confidence <= MIN_CONFIDENCE) {
    return 'low';
  }
  return confidence >= 0.9 ? 'high' : 'kept';
}

/** Whether "I'm sure" would change something: unsure, left out or removed. */
function needsConfirmation(item) {
  if (item.kind === 'lyric') {
    return Boolean(suggestions?.predicted);
  }
  if (item.kind === 'ignored') {
    return item.predicted !== null;
  }
  if (item.set_by === 'memory') {
    return true;
  }
  return item.label !== null && item.confidence < 1 && isLeftOut(item);
}

function choose(value) {
  const item = selectedItem();
  if (item === null || value === currentChoice(item)) {
    return;
  }
  if (value === LYRIC) {
    correct({ action: 'lyric' });
  } else if (value === IGNORE) {
    correct({ action: 'ignore' });
  } else {
    correct({ action: 'label', label: value });
  }
}

sureButton.addEventListener('click', () => correct({ action: 'confirm' }));

function setItem(image, edit, remember) {
  return ocr.request(Request.SET_ITEM, {
    id: image.id,
    page_area: edit.pageArea,
    item: edit.item,
    action: edit.action,
    label: edit.label,
    remember,
    ...recognitionFlags(),
  });
}

/** Puts the items SET_ITEM changed into the result; returns their numbers. */
function applyChanges(result, changed) {
  for (const { id, page_area: pageArea, ...item } of changed) {
    const page = result.pages.find((candidate) => candidate.page_area === pageArea);
    const index = page.items.findIndex((candidate) => candidate.item === item.item);
    if (index < 0) {
      page.items.push(item);
    } else {
      page.items[index] = item;
    }
  }
  return changed.map((item) => item.item);
}

/** Corrects the selected item, then autofill and Tesseract run again. */
function correct(action) {
  const image = current;
  const edit = { ...selection, ...action };
  enqueue(async () => {
    if (current !== image || image.result === null) {
      return;
    }
    setStatus(`Correcting #${edit.item}…`);
    const { json } = await setItem(image, edit, true);
    image.edits.push(edit);
    const others = applyChanges(image.result, json.changed).filter((n) => n !== edit.item);
    const parts = [`Corrected #${edit.item}`];
    if (others.length) {
      parts.push(`${others.length} more changed by autofill and lyrics`);
    }
    if (json.memory_error) {
      parts.push(`not remembered: ${json.memory_error}`);
    }
    if (current === image && step === Step.RESULT) {
      // Again for the new label: its suggestions are different.
      select(selection?.item === edit.item ? selection : null);
    }
    await sendAndReport(image, parts.join('; '), Boolean(json.memory_error));
  });
}

// --- Options of the OCR ---------------------------------------------------------

const RESULT_OPTIONS_KEY = 'ocr-result-options';

function saveResultOptions() {
  const values = {};
  for (const input of resultOptions.elements) {
    values[input.name] = input.checked;
  }
  localStorage.setItem(RESULT_OPTIONS_KEY, JSON.stringify(values));
}

for (const [name, checked] of Object.entries(
  JSON.parse(localStorage.getItem(RESULT_OPTIONS_KEY) ?? '{}'),
)) {
  if (resultOptions.elements[name]) {
    resultOptions.elements[name].checked = checked;
  }
}

resultOptions.addEventListener('change', (event) => {
  saveResultOptions();
  if (event.target.name === 'lines') {
    drawResult();
  } else if (step === Step.RESULT && current?.result) {
    refresh({ recognize: true });
  }
});

document.getElementById('refresh').addEventListener('click', loadList);
loadList();
loadNeumeNames();

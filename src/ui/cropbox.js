// A box over an image that can be moved and resized by its edges and corners.
// Its rectangle is [left, top, right, bottom] as fractions of the image, which
// is what PREPROCESS takes as `crop`.

const MIN_SIZE = 0.02;
const handles = ['n', 'e', 's', 'w', 'ne', 'nw', 'se', 'sw'];

export class CropBox {
  #box;
  #rect;

  /** `frame` is the element the image fills; the box is added to it. */
  constructor(frame, rect = [0, 0, 1, 1]) {
    this.#rect = [...rect];
    this.#box = document.createElement('div');
    this.#box.className = 'crop-box';
    this.#box.dataset.edges = 'move';
    for (const edges of handles) {
      const handle = document.createElement('div');
      handle.className = `crop-handle crop-${edges}`;
      handle.dataset.edges = edges;
      this.#box.append(handle);
    }
    this.#box.addEventListener('pointerdown', (event) => this.#drag(event, frame));
    frame.append(this.#box);
    this.#place();
  }

  get rect() {
    return [...this.#rect];
  }

  reset() {
    this.#rect = [0, 0, 1, 1];
    this.#place();
  }

  /** Whether the box is the whole image, so that there is nothing to crop. */
  get isWhole() {
    return this.#rect.every((value, i) => Math.abs(value - (i < 2 ? 0 : 1)) < 0.001);
  }

  #place() {
    const [left, top, right, bottom] = this.#rect;
    Object.assign(this.#box.style, {
      left: `${left * 100}%`,
      top: `${top * 100}%`,
      width: `${(right - left) * 100}%`,
      height: `${(bottom - top) * 100}%`,
    });
  }

  #drag(event, frame) {
    if (event.button !== 0) {
      return;
    }
    event.preventDefault();
    const edges = event.target.dataset.edges;
    const start = [...this.#rect];
    const bounds = frame.getBoundingClientRect();
    const target = event.target;
    target.setPointerCapture(event.pointerId);

    const move = (moveEvent) => {
      const dx = (moveEvent.clientX - event.clientX) / bounds.width;
      const dy = (moveEvent.clientY - event.clientY) / bounds.height;
      this.#rect = edges === 'move' ? moved(start, dx, dy) : resized(start, edges, dx, dy);
      this.#place();
    };
    const end = () => {
      target.removeEventListener('pointermove', move);
      target.removeEventListener('pointerup', end);
      target.removeEventListener('pointercancel', end);
    };
    target.addEventListener('pointermove', move);
    target.addEventListener('pointerup', end);
    target.addEventListener('pointercancel', end);
  }
}

function clamp(value, min, max) {
  return Math.min(Math.max(value, min), max);
}

function moved([left, top, right, bottom], dx, dy) {
  dx = clamp(dx, -left, 1 - right);
  dy = clamp(dy, -top, 1 - bottom);
  return [left + dx, top + dy, right + dx, bottom + dy];
}

function resized([left, top, right, bottom], edges, dx, dy) {
  if (edges.includes('w')) {
    left = clamp(left + dx, 0, right - MIN_SIZE);
  }
  if (edges.includes('e')) {
    right = clamp(right + dx, left + MIN_SIZE, 1);
  }
  if (edges.includes('n')) {
    top = clamp(top + dy, 0, bottom - MIN_SIZE);
  }
  if (edges.includes('s')) {
    bottom = clamp(bottom + dy, top + MIN_SIZE, 1);
  }
  return [left, top, right, bottom];
}

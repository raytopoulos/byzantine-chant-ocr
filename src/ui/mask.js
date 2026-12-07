// The mask of one image: what the user painted to ignore or to keep as faint
// strokes. It is kept at the size of the raw image, as PREPROCESS wants it,
// while the user paints on the preprocessed page; `transform` maps between them.
import { encodeGrayPng } from './png.js';

export const MaskValue = Object.freeze({ NONE: 0, FAINT: 1, IGNORE: 2 });

// Strokes are drawn in these colors and told apart by them when encoding;
// the edges a canvas smooths are rounded to the nearest.
const colors = {
  [MaskValue.FAINT]: [0, 170, 60],
  [MaskValue.IGNORE]: [230, 30, 30],
};

export class Mask {
  #base; // the mask saved with the image, if any
  #canvas;
  #context;
  #strokes = [];
  hasBase = false;

  constructor(width, height) {
    this.width = width;
    this.height = height;
    this.#base = createCanvas(width, height);
    this.#canvas = createCanvas(width, height);
    this.#context = this.#canvas.getContext('2d', { willReadFrequently: true });
  }

  /** The canvas to draw over a page, in raw image coordinates. */
  get canvas() {
    return this.#canvas;
  }

  get isEmpty() {
    return this.#strokes.length === 0 && !this.hasBase;
  }

  /** Starts from a mask the app gave back: gray8 with the values 0, 1 and 2. */
  setBase(values) {
    const image = new ImageData(this.width, this.height);
    for (let i = 0, j = 0; i < values.length; i++, j += 4) {
      const color = colors[values[i]];
      if (color) {
        image.data.set(color, j);
        image.data[j + 3] = 255;
      }
    }
    this.#base.getContext('2d').putImageData(image, 0, 0);
    this.hasBase = values.some((value) => value !== MaskValue.NONE);
    this.#redraw();
  }

  /**
   * Starts a stroke. `value` is FAINT, IGNORE, or NONE to erase; `width` and
   * the points are in raw image pixels.
   */
  begin(value, width, point) {
    const stroke = { value, width, points: [point] };
    this.#strokes.push(stroke);
    this.#draw(stroke);
  }

  extend(point) {
    const stroke = this.#strokes.at(-1);
    stroke.points.push(point);
    this.#draw(stroke, stroke.points.length - 2);
  }

  undo() {
    if (this.#strokes.pop()) {
      this.#redraw();
      return true;
    }
    return false;
  }

  clear() {
    this.#strokes = [];
    this.hasBase = false;
    this.#base.getContext('2d').clearRect(0, 0, this.width, this.height);
    this.#redraw();
  }

  /** The mask as PREPROCESS takes it. */
  toPng() {
    const { data } = this.#context.getImageData(0, 0, this.width, this.height);
    const values = new Uint8Array(this.width * this.height);
    for (let i = 0, j = 0; i < values.length; i++, j += 4) {
      if (data[j + 3] >= 128) {
        values[i] = data[j] > data[j + 1] ? MaskValue.IGNORE : MaskValue.FAINT;
      }
    }
    return encodeGrayPng(values, this.width, this.height);
  }

  #redraw() {
    this.#context.clearRect(0, 0, this.width, this.height);
    this.#context.drawImage(this.#base, 0, 0);
    for (const stroke of this.#strokes) {
      this.#draw(stroke);
    }
  }

  // Draws a stroke from its point `from` on.
  #draw(stroke, from = 0) {
    const context = this.#context;
    context.save();
    if (stroke.value === MaskValue.NONE) {
      context.globalCompositeOperation = 'destination-out';
      context.strokeStyle = context.fillStyle = 'black';
    } else {
      context.strokeStyle = context.fillStyle = `rgb(${colors[stroke.value].join(' ')})`;
    }
    context.lineWidth = stroke.width;
    context.lineCap = context.lineJoin = 'round';
    const points = stroke.points.slice(from);
    if (points.length === 1) {
      context.beginPath();
      context.arc(points[0].x, points[0].y, stroke.width / 2, 0, Math.PI * 2);
      context.fill();
    } else {
      context.beginPath();
      context.moveTo(points[0].x, points[0].y);
      for (const point of points.slice(1)) {
        context.lineTo(point.x, point.y);
      }
      context.stroke();
    }
    context.restore();
  }
}

function createCanvas(width, height) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

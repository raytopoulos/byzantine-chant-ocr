// The boxes of the recognized items, drawn over a page as SVG in page pixels.
// What each one is shows only in its tooltip; the colors are the OCR app's.

import { IGNORE, LYRIC } from './labels.js';

const SVG = 'http://www.w3.org/2000/svg';

/** As the OCR app's defaults: a sign at or below it is left out of the notes. */
export const MIN_CONFIDENCE = 0.7;
const HIGH_CONFIDENCE = 0.9;

/** Colors of the OCR app (detection_viewer.py), as CSS classes. */
export function itemClass(item) {
  if (item.kind === 'lyric') {
    return 'removed';
  }
  if (item.kind === 'ignored' || item.label === null) {
    return 'unclassified';
  }
  if (item.set_by === 'user') {
    return 'user';
  }
  if (item.set_by === 'memory') {
    return 'memory';
  }
  if (isLeftOut(item)) {
    return 'low';
  }
  return item.confidence >= HIGH_CONFIDENCE ? 'high' : 'kept';
}

/** A sign too unsure to be in the notes. */
export function isLeftOut(item) {
  return item.kind === 'sign' && item.label !== null && item.confidence <= MIN_CONFIDENCE;
}

export function percent(value) {
  return `${Math.round(value * 100)}%`;
}

/** The item's current choice in the list: a label, IGNORE or LYRIC. */
export function currentChoice(item) {
  if (item.kind === 'lyric') {
    return LYRIC;
  }
  return item.kind === 'ignored' || item.label === null ? IGNORE : item.label;
}

/** The tooltip of a box. */
export function describeItem(item, labels) {
  if (item.kind === 'lyric') {
    const lines = [`#${item.item} removed: ${item.reasons.join(', ')}`];
    if (item.text !== undefined) {
      lines.push(`Text: ${item.text} (${percent(item.confidence)})`);
    }
    if (item.set_by === 'user') {
      lines.push('removed by you');
    } else if (item.set_by === 'memory') {
      lines.push('removed from your corrections');
    }
    return lines.join('\n');
  }
  if (item.kind === 'ignored') {
    return `#${item.item} ignored by you`;
  }
  if (item.label === null) {
    return `#${item.item} unclassified`;
  }
  const lines = [`#${item.item} ${labels.name(item.label)} (${percent(item.confidence)})`];
  lines.push(`line ${item.line}`);
  if (item.set_by === 'user') {
    lines.push('set by you');
  } else if (item.set_by === 'memory') {
    lines.push(`filled in from your corrections (similarity ${item.similarity.toFixed(2)})`);
  } else if (isLeftOut(item)) {
    lines.push(`left out: not above ${percent(MIN_CONFIDENCE)}`);
  }
  return lines.join('\n');
}

function element(name, attributes) {
  const result = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) {
    result.setAttribute(key, String(value));
  }
  return result;
}

export function createBoxLayer(page) {
  return element('svg', {
    class: 'boxes',
    viewBox: `0 0 ${page.width} ${page.height}`,
    preserveAspectRatio: 'none',
  });
}

/**
 * Draws a recognized page: its lines if `showLines`, then its items, the
 * larger first so that a small box in a large one can be clicked. With
 * `shown` (a Set of item numbers), the other items are hidden but can still be
 * clicked, and `groupBoxes` are outlined: the groups selected in the editor.
 */
export function drawBoxes(
  svg,
  page,
  { labels, showLines, selected, shown = null, groupBoxes = [] },
) {
  svg.setAttribute('viewBox', `0 0 ${page.width} ${page.height}`);
  const children = [];
  if (showLines) {
    for (const [ys, className] of [
      [page.baselines, 'baseline'],
      [page.textlines, 'textline'],
    ]) {
      for (const y of ys) {
        children.push(element('line', { class: className, x1: 0, x2: page.width, y1: y, y2: y }));
      }
    }
  }
  for (const [x, y, w, h] of groupBoxes) {
    children.push(
      element('rect', { class: 'group', x: x - 6, y: y - 6, width: w + 13, height: h + 13 }),
    );
  }
  const items = [...page.items].sort((a, b) => b.box[2] * b.box[3] - a.box[2] * a.box[3]);
  for (const item of items) {
    const [x, y, w, h] = item.box;
    const hidden = shown !== null && !shown.has(item.item) ? ' hidden' : '';
    // A box covers its last pixels too, as the OCR app draws it.
    const rect = element('rect', {
      class: `box ${itemClass(item)}${hidden}`,
      x,
      y,
      width: w + 1,
      height: h + 1,
      'data-item': item.item,
    });
    const title = element('title', {});
    title.textContent = describeItem(item, labels);
    rect.append(title);
    children.push(rect);
  }
  const chosen = page.items.find((item) => item.item === selected);
  if (chosen) {
    const [x, y, w, h] = chosen.box;
    children.push(
      element('rect', { class: 'selection', x: x - 2, y: y - 2, width: w + 5, height: h + 5 }),
    );
  }
  svg.replaceChildren(...children);
}

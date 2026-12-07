// Client for the headless protocol (docs/headless-protocol.md). It only frames
// messages; sending the bytes and feeding back what arrives is up to the
// caller, so it runs both in the Neanes plugin page and in Node.

export const Request = Object.freeze({
  HELLO: 0x01,
  PING: 0x02,
  SHUTDOWN: 0x03,
  LOAD_MODEL: 0x10,
  UPDATE_MODEL: 0x11,
  LOAD_IMAGE: 0x20,
  REQUEST_IMAGE: 0x21,
  PREPROCESS: 0x30,
  RECOGNIZE: 0x31,
  GROUP: 0x32,
  SET_ITEM: 0x40,
  GET_SUGGESTIONS: 0x41,
  GET_RESULT: 0x50,
  SAVE_MEMORY: 0x51,
});

const OK = 0x80;
const ERROR = 0x81;
const PROGRESS = 0x82;
const HEADER_SIZE = 12;

/** An ERROR answer: `code` is for programs, `message` for people. */
export class OcrError extends Error {
  constructor(code, message) {
    super(message);
    this.name = 'OcrError';
    this.code = code;
  }
}

/** Builds one message: header, UTF-8 JSON, binary data. */
export function encodeMessage(type, id, json, data = new Uint8Array()) {
  const text =
    json === undefined ? new Uint8Array() : new TextEncoder().encode(JSON.stringify(json));
  const message = new Uint8Array(HEADER_SIZE + text.length + data.length);
  const view = new DataView(message.buffer);
  view.setUint8(0, type);
  view.setUint8(1, 0);
  view.setUint16(2, id, true);
  view.setUint32(4, text.length, true);
  view.setUint32(8, data.length, true);
  message.set(text, HEADER_SIZE);
  message.set(data, HEADER_SIZE + text.length);
  return message;
}

/**
 * Collects stdout chunks and returns the complete messages in them; a
 * message can span chunks, and a chunk can hold several messages.
 */
export class MessageReader {
  #chunks = [];
  #size = 0;

  push(chunk) {
    this.#chunks.push(chunk);
    this.#size += chunk.length;
    const messages = [];
    for (let message; (message = this.#next()); ) {
      messages.push(message);
    }
    return messages;
  }

  #next() {
    if (this.#size < HEADER_SIZE) {
      return null;
    }
    const header = this.#peek(HEADER_SIZE);
    const view = new DataView(header.buffer, header.byteOffset, HEADER_SIZE);
    const jsonSize = view.getUint32(4, true);
    const dataSize = view.getUint32(8, true);
    const total = HEADER_SIZE + jsonSize + dataSize;
    if (this.#size < total) {
      return null;
    }
    const bytes = this.#take(total);
    const text = bytes.subarray(HEADER_SIZE, HEADER_SIZE + jsonSize);
    return {
      type: view.getUint8(0),
      id: view.getUint16(2, true),
      json: jsonSize === 0 ? {} : JSON.parse(new TextDecoder().decode(text)),
      data: bytes.subarray(HEADER_SIZE + jsonSize),
    };
  }

  // The first `size` bytes, joining chunks only when needed.
  #peek(size) {
    if (this.#chunks[0].length >= size) {
      return this.#chunks[0];
    }
    this.#chunks = [this.#concat()];
    return this.#chunks[0];
  }

  #take(size) {
    const first = this.#peek(size);
    const bytes = first.slice(0, size);
    if (first.length === size) {
      this.#chunks.shift();
    } else {
      this.#chunks[0] = first.subarray(size);
    }
    this.#size -= size;
    return bytes;
  }

  #concat() {
    const all = new Uint8Array(this.#size);
    let offset = 0;
    for (const chunk of this.#chunks) {
      all.set(chunk, offset);
      offset += chunk.length;
    }
    return all;
  }
}

/**
 * Sends requests and resolves each with its answer, `{json, data}`, or
 * rejects it with an OcrError. `write(bytes)` delivers bytes to the app.
 */
export class OcrClient {
  #write;
  #reader = new MessageReader();
  #pending = new Map();
  #lastId = 0;

  constructor(write) {
    this.#write = write;
  }

  /** `onProgress({done, total, text})` gets PROGRESS answers, if any. */
  request(type, json, { data, onProgress } = {}) {
    // Ids are 16 bits; 0 is the app's id for a broken stream.
    this.#lastId = (this.#lastId % 0xffff) + 1;
    const id = this.#lastId;
    return new Promise((resolve, reject) => {
      this.#pending.set(id, { resolve, reject, onProgress });
      this.#write(encodeMessage(type, id, json, data));
    });
  }

  /** Feed every stdout chunk of the app to this. */
  receive(chunk) {
    for (const message of this.#reader.push(chunk)) {
      if (message.id === 0 && message.type === ERROR) {
        this.close(new OcrError(message.json.code, message.json.message));
        continue;
      }
      const call = this.#pending.get(message.id);
      if (!call) {
        continue;
      }
      if (message.type === PROGRESS) {
        call.onProgress?.(message.json);
        continue;
      }
      this.#pending.delete(message.id);
      if (message.type === OK) {
        call.resolve({ json: message.json, data: message.data });
      } else {
        call.reject(
          new OcrError(
            message.json.code ?? 'internal',
            message.json.message ?? 'The OCR app reported an error.',
          ),
        );
      }
    }
  }

  /** Rejects every request still waiting, such as when the app stopped. */
  close(error) {
    for (const call of this.#pending.values()) {
      call.reject(error);
    }
    this.#pending.clear();
    this.#reader = new MessageReader();
  }
}

/** Turns `gray8` pixels into RGBA, for an ImageData. */
export function grayToRgba(gray) {
  const rgba = new Uint8ClampedArray(gray.length * 4);
  for (let i = 0, j = 0; i < gray.length; i++, j += 4) {
    rgba[j] = rgba[j + 1] = rgba[j + 2] = gray[i];
    rgba[j + 3] = 255;
  }
  return rgba;
}

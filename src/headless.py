"""
The app without its window, driven by another program over stdin and stdout.
It answers one message after another until it is told to stop, so the model and
the pages stay in memory. See docs/headless-protocol.md.

Every message, in both directions, is a 12-byte header, then JSON (UTF-8), then
binary data. Either of the two can be empty. Numbers are little-endian:

    offset  size  field
    0       1     type     what the message is, see Request and Response
    1       1     reserved always 0
    2       2     id       chosen by the client; the answer has the same one
    4       4     size of the JSON
    8       4     size of the binary data
"""

import json
import os
import struct
import sys
import traceback
from enum import IntEnum
from typing import NamedTuple

import cv2
import numpy as np

PROTOCOL_VERSION = 1

HEADER = struct.Struct("<BBHII")

# Anything larger is not a message but a client that lost count
MAX_JSON_SIZE = 64 * 1024 * 1024
MAX_DATA_SIZE = 1024 * 1024 * 1024


class Request(IntEnum):
    """From the client. All are below 0x80."""

    HELLO = 0x01
    PING = 0x02
    SHUTDOWN = 0x03
    PREPROCESS = 0x30


class Response(IntEnum):
    """To the client."""

    OK = 0x80
    ERROR = 0x81


class Message(NamedTuple):
    type: int
    id: int
    json: dict | None  # None if it could not be read
    data: bytes | bytearray = b""


class RequestError(Exception):
    """A request that can't be done. `code` is for the client's code to check."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class ProtocolError(Exception):
    """The stream makes no sense anymore, so the next message can't be found."""


# ---- messages --------------------------------------------------------------


def read_message(stream) -> Message | None:
    """Waits for the next message. Returns None if the client closed the pipe."""
    header = stream.read(HEADER.size)
    if not header:
        return None
    if len(header) < HEADER.size:
        raise ProtocolError("The stream ended inside a header")

    type, reserved, id, json_size, data_size = HEADER.unpack(header)
    if reserved != 0 or json_size > MAX_JSON_SIZE or data_size > MAX_DATA_SIZE:
        raise ProtocolError(f"Not a message header: {header.hex(' ')}")

    # Both are read before the JSON is looked at, so that a mistake in it
    # doesn't lose the start of the next message
    text = read_exactly(stream, json_size)
    data = read_exactly(stream, data_size)
    try:
        content = json.loads(text) if text else {}
    except ValueError:  # UnicodeDecodeError too
        content = None
    return Message(type, id, content, data)


def read_exactly(stream, size) -> bytearray:
    buffer = bytearray(size)
    if stream.readinto(buffer) < size:
        raise ProtocolError("The stream ended inside a message")
    return buffer


def write_message(stream, message: Message):
    text = b""
    if message.json:
        text = json.dumps(
            message.json, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
    stream.write(HEADER.pack(message.type, 0, message.id, len(text), len(message.data)))
    stream.write(text)
    stream.write(message.data)
    stream.flush()


# ---- the loop --------------------------------------------------------------


class Session:
    """
    What is kept between messages. Each request has a method that gets its
    Message and returns the (JSON, data) of the answer, or raises RequestError.
    """

    def __init__(self, app_version):
        self.app_version = app_version
        self.running = True
        self.handlers = {
            Request.HELLO: self.hello,
            Request.PING: self.ping,
            Request.SHUTDOWN: self.shutdown,
            Request.PREPROCESS: self.preprocess,
        }

    def answer(self, request: Message) -> Message:
        try:
            handler = self.handlers.get(request.type)
            if handler is None:
                raise RequestError(
                    "unknown_request", f"There is no request 0x{request.type:02x}"
                )
            if not isinstance(request.json, dict):
                raise RequestError("bad_json", "The JSON is not a valid object")
            content, data = handler(request)
            return Message(Response.OK, request.id, content, data)
        except RequestError as e:
            error = {"code": e.code, "message": str(e)}
        except Exception as e:
            traceback.print_exc()
            error = {"code": "internal", "message": f"{type(e).__name__}: {e}"}
        return Message(Response.ERROR, request.id, error)

    def hello(self, request):
        """The client should send this first, to see if they can talk."""
        wanted = request.json.get("protocol")
        if wanted != PROTOCOL_VERSION:
            raise RequestError(
                "wrong_protocol",
                f"This app speaks protocol {PROTOCOL_VERSION}, not {wanted}",
            )
        content = {
            "protocol": PROTOCOL_VERSION,
            "app_version": self.app_version,
            "requests": [int(type) for type in self.handlers],
        }
        return content, b""

    def ping(self, request):
        """Sends everything back, to test a client."""
        return request.json, request.data

    def shutdown(self, request):
        self.running = False
        return {}, b""

    def preprocess(self, request):
        """Gets an image file, returns the black-and-white page as pixels."""
        # Not at the top: it loads the model's libraries, and clients written in
        # Python only need the messages from this file
        from ocr import preprocess_image_with_transform

        options = read_preprocess_options(request.json.get("options", {}))
        image = decode_image(request.data)
        binary, transform, angle = preprocess_image_with_transform(image, options)

        height, width = binary.shape
        content = {
            "width": width,
            "height": height,
            "format": "gray8",
            "deskew_angle": None if angle is None else float(angle),
            "transform": transform.tolist(),
        }
        # The ink is white in the app; everyone else expects it to be black
        return content, cv2.bitwise_not(binary).tobytes()


# ---- what comes with a request ---------------------------------------------


def decode_image(data):
    """Reads the contents of an image file as greyscale."""
    image = None
    if data:
        try:
            image = cv2.imdecode(
                np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE
            )
        except cv2.error as e:  # too large, for example
            raise RequestError("bad_image", f"The image can't be read: {e}")
    if image is None:
        raise RequestError("bad_image", "The data is not an image that can be read")
    return image


def read_preprocess_options(values):
    """Makes PreprocessOptions of the JSON. Methods that aren't in it are off."""
    from ocr import PreprocessOptions

    if not isinstance(values, dict):
        raise RequestError("bad_options", "The options are not an object")

    options = PreprocessOptions()
    options.deskew = options.despeckle = options.close = False

    # name -> (attribute, is it valid, what it should be)
    known = {
        "deskew": ("deskew", is_bool, "true or false"),
        "deskew_max_angle": (
            "deskew_max_angle",
            lambda v: is_int(v) and 1 <= v <= 90,
            "a whole number from 1 to 90",
        ),
        "despeckle": ("despeckle", is_bool, "true or false"),
        "despeckle_size": (
            "despeckle_kernel_size",
            lambda v: is_int(v) and 3 <= v <= 99 and v % 2 == 1,
            "an odd number from 3 to 99",
        ),
        "close": ("close", is_bool, "true or false"),
        "close_size": (
            "close_kernel_size",
            lambda v: is_int(v) and 2 <= v <= 99,
            "a whole number from 2 to 99",
        ),
    }
    for name, value in values.items():
        if name not in known:
            raise RequestError("bad_options", f"There is no option {name!r}")
        attribute, is_valid, expected = known[name]
        if not is_valid(value):
            raise RequestError("bad_options", f"{name} must be {expected}")
        setattr(options, attribute, value)
    return options


def is_bool(value):
    return isinstance(value, bool)


def is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def serve(session: Session, requests, responses) -> int:
    """Answers messages until SHUTDOWN or the end. Returns the exit code."""
    while session.running:
        try:
            request = read_message(requests)
        except ProtocolError as e:
            print(f"Protocol error: {e}", file=sys.stderr)
            error = {"code": "protocol", "message": str(e)}
            write_message(responses, Message(Response.ERROR, 0, error))
            return 1
        if request is None:
            break
        write_message(responses, session.answer(request))
    return 0


def run(app_version) -> int:
    if sys.stdin is None or sys.stdin.isatty():
        print(
            "Without an input file (-i), --headless is for other programs, which "
            "talk to it over stdin and stdout.",
            file=sys.stderr,
        )
        return 1

    requests, responses = take_over_stdio()
    try:
        return serve(Session(app_version), requests, responses)
    except OSError as e:
        # The client is gone, so nobody is waiting for the answer
        print(f"The connection was lost: {e}", file=sys.stderr)
        return 1


def take_over_stdio():
    """
    Returns stdin and stdout as binary streams that nothing else can use. A
    print() anywhere, or a program started by a library, would corrupt them:
    from now on those write to stderr and read nothing.
    """
    requests = os.fdopen(os.dup(0), "rb")
    responses = os.fdopen(os.dup(1), "wb")
    if sys.platform == "win32":
        import msvcrt

        for stream in (requests, responses):
            msvcrt.setmode(stream.fileno(), os.O_BINARY)

    nothing = os.open(os.devnull, os.O_RDWR)
    os.dup2(nothing, 0)
    if sys.stderr is None:
        # The built app has no console, and the client may not want stderr
        os.dup2(nothing, 2)
        sys.stderr = open(os.devnull, "w")
    os.dup2(2, 1)
    os.close(nothing)
    sys.stdin = open(os.devnull)
    sys.stdout = sys.stderr
    return requests, responses

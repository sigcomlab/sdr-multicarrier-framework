"""What is transmitted: an image, a text or arbitrary data."""

import os

import numpy as np
from PIL import Image

KINDS = ("image", "text", "data")
EXTENSIONS = {"image": ".png", "text": ".txt", "data": ".bin"}
MAX_BYTES = 25000                       # Longer payloads would make a single frame too long

EXAMPLES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")
EXAMPLES = {"image": os.path.join(EXAMPLES_DIR, "hen.png"),
            "text": os.path.join(EXAMPLES_DIR, "lorem_ipsum.txt"),
            "data": os.path.join(EXAMPLES_DIR, "random_bits.bin")}


class Payload:
    """
    Content of a frame.

    - kind : "image", "text" or "data"
    - size : number of bytes (text, data) or (width, height, channels) (image)
    - bits : the bits of the content; None at a receiver which only knows what to expect
    """

    def __init__(self, kind, size, bits=None):
        self.kind, self.size, self.bits = kind, size, bits
        self.num_bytes = int(np.prod(size))
        if not 0 < self.num_bytes <= MAX_BYTES:
            raise ValueError(f"The payload is {self.num_bytes} bytes long, the allowed range is 1 to {MAX_BYTES} "
                             "bytes: use a smaller file (or a smaller/grayscale image)")
        self.num_bits = 8 * self.num_bytes

    @classmethod
    def from_file(cls, kind, path=None):
        """Reads the content from a file (default: the example of the given kind)."""
        path = path or EXAMPLES[kind]
        if kind == "image":
            with Image.open(path) as img:
                pixels = np.array(img.convert("RGB"), dtype=np.uint8)
            if np.all(pixels == pixels[:, :, :1]):   # Gray image: a single channel is enough
                pixels = pixels[:, :, :1]
            size = (pixels.shape[1], pixels.shape[0], pixels.shape[2])
            raw = pixels.reshape(-1)
        else:
            raw = np.fromfile(path, dtype=np.uint8)
            size = len(raw)
        return cls(kind, size, np.unpackbits(raw).astype(int))

    @classmethod
    def expected(cls, kind, size):
        """
        Describes a content which is not known in advance, only its kind and size are.
        size is a string: "WIDTHxHEIGHTxCHANNELS" for an image, the number of bytes otherwise.
        """
        try:
            values = tuple(int(v) for v in size.lower().split("x"))
        except ValueError:
            values = ()
        if len(values) != (3 if kind == "image" else 1) or (kind == "image" and values[2] not in (1, 3)):
            example = "50x33x1 (width x height x channels, 1 or 3)" if kind == "image" else "1000 (bytes)"
            raise ValueError(f"Invalid size '{size}' for the payload '{kind}'. Example: {example}")
        return cls(kind, values if kind == "image" else values[0])

    @property
    def size_str(self):
        """Size in the format accepted by expected()."""
        return "x".join(str(v) for v in self.size) if self.kind == "image" else str(self.size)

    def to_image(self, bits):
        """Bits -> array of pixels."""
        width, height, channels = self.size
        pixels = np.packbits(bits.astype(np.uint8)).reshape(height, width, channels)
        return pixels[:, :, 0] if channels == 1 else pixels

    def to_text(self, bits):
        """Bits -> string. The characters damaged by the errors are replaced by a placeholder."""
        return np.packbits(bits.astype(np.uint8)).tobytes().decode("utf-8", errors="replace")

    def save(self, bits, path):
        """Saves the received content to a file."""
        if self.kind == "image":
            Image.fromarray(self.to_image(bits)).save(path)
        else:
            np.packbits(bits.astype(np.uint8)).tofile(path)

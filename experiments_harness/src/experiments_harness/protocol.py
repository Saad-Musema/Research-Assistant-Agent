"""Length-prefixed messages between the trusted parent and the sandboxed child.

A message is a 4-byte big-endian header length, a JSON header, then the raw .npy bytes of each
array listed in header["sizes"]. The receiver bounds every length before it reads."""

import io
import json
import struct
from typing import IO, Any

import numpy as np

MAX_HEADER_BYTES = 64_000
_LEN = struct.Struct(">I")


class ProtocolError(Exception):
    pass


def _npy(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.lib.format.write_array(buf, np.ascontiguousarray(arr), allow_pickle=False)
    return buf.getvalue()


def send(w: IO[bytes], header: dict[str, Any], arrays: tuple[np.ndarray, ...] = ()) -> None:
    blobs = [_npy(a) for a in arrays]
    head = json.dumps({**header, "sizes": [len(b) for b in blobs]}, allow_nan=False).encode()
    w.write(_LEN.pack(len(head)) + head)
    w.writelines(blobs)
    w.flush()


def _read(r: IO[bytes], n: int) -> bytes:
    chunks: list[bytes] = []
    while n > 0:
        chunk = r.read(n)
        if not chunk:
            raise EOFError("stream closed mid-message" if chunks else "stream closed")
        chunks.append(chunk)
        n -= len(chunk)
    return b"".join(chunks)


def recv(r: IO[bytes], max_bytes: int) -> tuple[dict[str, Any], list[np.ndarray]]:
    """One message; raises EOFError on a closed stream and ProtocolError on anything malformed."""
    (n,) = _LEN.unpack(_read(r, _LEN.size))
    if n > MAX_HEADER_BYTES:
        raise ProtocolError(f"message header of {n} bytes exceeds {MAX_HEADER_BYTES}")
    try:
        header = json.loads(_read(r, n))
    except ValueError as e:
        raise ProtocolError(f"message header is not JSON: {e}") from None
    sizes = header.get("sizes") if isinstance(header, dict) else None
    if not isinstance(sizes, list) or not all(
        isinstance(s, int) and not isinstance(s, bool) and s >= 0 for s in sizes
    ):
        raise ProtocolError("message header has no valid sizes")
    if sum(sizes) > max_bytes:
        raise ProtocolError(f"message of {sum(sizes)} bytes exceeds {max_bytes}")
    arrays: list[np.ndarray] = []
    for size in sizes:
        try:
            arr = np.lib.format.read_array(io.BytesIO(_read(r, size)), allow_pickle=False)
        except (ValueError, OSError) as e:
            raise ProtocolError(f"message array is unreadable: {type(e).__name__}") from None
        arrays.append(arr)
    return header, arrays

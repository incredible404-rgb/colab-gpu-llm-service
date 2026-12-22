"""Read the header of a GGUF file on Hugging Face without downloading it: metadata, tensor sizes, chat template.

Standard library only. A header is read with HTTP ranges that grow as the parser asks for more, so a file of
100 GB costs a few MB. Everything read is data from a stranger: lengths are checked before they are trusted.
"""
from __future__ import annotations

import struct
import urllib.request

MAX_HEADER = 96 * 1024 * 1024
_SCALARS = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
_STRING, _ARRAY = 8, 9
PLE_TENSOR = 'per_layer_token_embd.weight'


class GGUFError(ValueError):
    pass


def request(url: str, headers: dict) -> urllib.request.Request:
    """A request whose token stays with the host it was made for: urllib copies ordinary headers to wherever a
    redirect leads, and Hugging Face redirects every file to a CDN."""
    req = urllib.request.Request(url, headers={k: v for k, v in headers.items() if k != 'Authorization'})
    if 'Authorization' in headers:
        req.add_unredirected_header('Authorization', headers['Authorization'])
    return req


def http_fetcher(url: str, headers: dict | None = None, timeout: float = 30):
    """fetch(start, end) -> the bytes [start, end) of url (fewer at the end of the file)."""
    def fetch(start: int, end: int) -> bytes:
        req = request(url, {**(headers or {}), 'Range': f'bytes={start}-{end - 1}'})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 206 and start:
                raise GGUFError('the server ignored the byte range')
            return resp.read(end - start)
    return fetch


class _Reader:
    def __init__(self, fetch, first: int):
        self.fetch, self.buf, self.pos, self.step = fetch, b'', 0, first

    def need(self, n: int) -> None:
        end = self.pos + n
        if end > MAX_HEADER:
            raise GGUFError('the header is larger than %d MiB' % (MAX_HEADER // 2 ** 20))
        while len(self.buf) < end:
            want = min(MAX_HEADER, max(end, len(self.buf) + self.step))
            more = self.fetch(len(self.buf), want)
            if not more:
                raise GGUFError('the file ends inside its header')
            self.buf += more
            self.step = min(self.step * 2, 16 * 1024 * 1024)

    def unpack(self, fmt: str):
        size = struct.calcsize('<' + fmt)
        self.need(size)
        out = struct.unpack_from('<' + fmt, self.buf, self.pos)
        self.pos += size
        return out if len(out) > 1 else out[0]

    def text(self) -> str:
        n = self.unpack('Q')
        self.need(n)
        raw = self.buf[self.pos:self.pos + n]
        self.pos += n
        return raw.decode('utf-8', 'replace')

    def skip_text(self) -> None:
        n = self.unpack('Q')
        self.need(n)
        self.pos += n

    def value(self, kind: int, depth: int = 0):
        if kind in _SCALARS:
            return self.unpack(_SCALARS[kind])
        if kind == _STRING:
            return self.text()
        if kind != _ARRAY or depth > 2:
            raise GGUFError('unknown metadata type %d' % kind)
        inner, count = self.unpack('IQ')
        if inner in _SCALARS:
            fmt = _SCALARS[inner]
            size = struct.calcsize('<' + fmt) * count
            self.need(size)
            start, self.pos = self.pos, self.pos + size
            return list(struct.unpack_from('<%d%s' % (count, fmt), self.buf, start)) if count <= 4096 else None
        if inner == _STRING:  # the vocabulary: nothing here needs it
            for _ in range(count):
                self.skip_text()
            return None
        for _ in range(count):
            self.value(inner, depth + 1)
        return None


def read_header(fetch, size: int, first: int = 1024 * 1024) -> dict:
    """{'kv', 'tensors': {name: bytes}, 'template_end'} of one GGUF file of `size` bytes."""
    r = _Reader(fetch, first)
    r.need(24)
    if r.buf[:4] != b'GGUF':
        raise GGUFError('not a GGUF file')
    r.pos = 4
    version, n_tensors, n_kv = r.unpack('IQQ')
    if version not in (2, 3) or n_tensors > 1_000_000 or n_kv > 100_000:
        raise GGUFError('unsupported GGUF header (version %d)' % version)
    kv, template_end = {}, 0
    for _ in range(n_kv):
        key = r.text()
        kv[key] = r.value(r.unpack('I'))
        if key == 'tokenizer.chat_template':
            template_end = r.pos
    offsets = []
    for _ in range(n_tensors):
        name, dims = r.text(), r.unpack('I')
        if dims > 8:
            raise GGUFError('a tensor with %d dimensions' % dims)
        r.need(8 * dims + 12)
        r.pos += 8 * dims + 4
        offsets.append((r.unpack('Q'), name))
    align = kv.get('general.alignment') or 32
    data = (r.pos + align - 1) // align * align
    offsets.sort()
    ends = [o for o, _ in offsets[1:]] + [size - data]
    return {'kv': kv, 'tensors': {name: end - off for (off, name), end in zip(offsets, ends)},
            'template_end': template_end}

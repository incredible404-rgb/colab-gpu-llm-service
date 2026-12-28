"""The model at http://127.0.0.1:3428 on this PC, through Colab's own port proxy: no tailnet, no public tunnel.

The keep-alive process serves it for as long as it keeps the machine. Colab's proxy hands a stream on in pieces of
4 KiB, so with fast models tokens arrive a few at a time; what is said is the same.

It answers this PC only and asks for no key, hence the two checks: a request must be for this address (a page
could otherwise reach it through a DNS name of its own) and must not come from a page of another site.
"""
from __future__ import annotations

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

PORT = int(os.environ.get('COLAB_LLM_PORT') or 3428)
MODEL_PORT = 8081  # on the machine
RENEW_S = 300  # a pass is renewed this long before it ends
LOOPBACK = ('127.0.0.1', 'localhost', '[::1]')
# Hop-by-hop, set anew, or none of the machine's business. Google's proxy drops Authorization by itself.
KEPT_BACK = {'host', 'connection', 'keep-alive', 'proxy-connection', 'te', 'trailer', 'transfer-encoding', 'upgrade',
             'content-length', 'authorization', 'cookie', 'origin', 'referer', 'accept-encoding'}
NOT_PASSED_ON = {'connection', 'keep-alive', 'transfer-encoding', 'content-length', 'set-cookie'}


def address(port: int = PORT) -> str:
    return 'http://127.0.0.1:%d' % port


class Forwarder(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != 'nt'  # on Windows it would let a second one listen on the same port

    def __init__(self, find_way, port: int = PORT):
        """find_way() -> colab_account.Way; asked again before the pass ends and after the proxy refused it."""
        import requests
        super().__init__(('127.0.0.1', port), _Handler)
        self._find, self._way, self._lock = find_way, None, threading.Lock()
        self.http = requests.Session()
        self.http.mount('https://', requests.adapters.HTTPAdapter(pool_maxsize=32))

    def start(self) -> 'Forwarder':
        threading.Thread(target=self.serve_forever, args=(0.1,), name='local-address', daemon=True).start()
        return self

    def stop(self) -> None:
        self.shutdown()
        self.server_close()

    def way(self, refused=None):
        with self._lock:
            if self._way is None or self._way is refused or self._way.expires - time.time() < RENEW_S:
                self._way = self._find()
            return self._way

    def handle_error(self, request, client_address):
        pass  # the client went away in the middle of an answer


class _Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *_args):
        pass

    def _own_site(self, value: str) -> bool:
        return urlsplit(value if '//' in value else '//' + value).netloc.lower().rpartition(':')[0] in LOOPBACK

    def _say(self, status: int, message: str) -> None:
        body = json.dumps({'error': {'message': message, 'type': 'colab_llm', 'code': status}}).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _pass_on(self) -> None:
        length = self.headers.get('Content-Length')
        if self.headers.get('Transfer-Encoding') or (length and not length.isdigit()):
            self.close_connection = True
            return self._say(411, 'send the request with a Content-Length')
        body = self.rfile.read(int(length)) if length else None
        origin = self.headers.get('Origin')
        if not self._own_site(self.headers.get('Host') or '') or (origin and not self._own_site(origin)):
            return self._say(403, 'this address answers programs and pages of this PC only')
        headers = {k: v for k, v in self.headers.items() if k.lower() not in KEPT_BACK}
        headers['Accept-Encoding'] = 'identity'
        answer = way = None
        try:
            for _ in range(2):
                way = self.server.way(refused=way)
                answer = self.server.http.request(
                    self.command, way.url.rstrip('/') + self.path, data=body, stream=True, allow_redirects=False,
                    timeout=(15, None), headers={**headers, 'X-Colab-Runtime-Proxy-Token': way.token})
                if answer.status_code not in (401, 403):
                    break
                answer.close()  # the pass was withdrawn before its time: once more with a new one
        except Exception as err:
            return self._say(502, 'the Colab machine cannot be reached (%s); see `colab-llm status`' % type(err).__name__)
        with answer:
            self._hand_back(answer)

    def _hand_back(self, answer) -> None:
        self.send_response(answer.status_code)
        for key, value in answer.headers.items():
            if key.lower() not in NOT_PASSED_ON:
                self.send_header(key, value)
        length = answer.headers.get('Content-Length')
        bare = self.command == 'HEAD' or answer.status_code in (204, 304)
        if length is not None:
            self.send_header('Content-Length', length)
        elif not bare:
            self.send_header('Transfer-Encoding', 'chunked')
        self.end_headers()
        if bare:
            return
        while True:
            piece = answer.raw.read1(65536)
            if not piece:
                break
            self.wfile.write(piece if length is not None else b'%x\r\n%s\r\n' % (len(piece), piece))
            self.wfile.flush()
        if length is None:
            self.wfile.write(b'0\r\n\r\n')

    do_GET = do_POST = do_PUT = do_DELETE = do_HEAD = do_OPTIONS = _pass_on

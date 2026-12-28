"""Colab's /tun/m endpoints and its port proxy on 127.0.0.1, for the real google-colab-cli client to talk to."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit


class FakeColab(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(('127.0.0.1', 0), _Handler)
        self.url = 'http://127.0.0.1:%d' % self.server_port
        self.answers = []  # for each request for a machine: 'ok' (also when empty), 'lost', or an HTTP status
        self.machines = {}  # notebook -> endpoint
        self.asked = []  # the notebook of each request for a machine
        self.kept = set()  # endpoints whose release fails
        self.ignored = set()  # and those whose release is answered as done, but is not
        self.on_ask = lambda: None  # called with each request for a machine
        self.passes = 0
        self.refuse_pass = None  # a pass the proxy no longer takes
        self.seen = []  # (path, headers, body) of what reached the model
        threading.Thread(target=self.serve_forever, args=(0.02,), daemon=True).start()

    def handle_error(self, *_):
        pass

    def close(self):
        self.shutdown()
        self.server_close()


class _Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *_):
        pass

    def _json(self, data, status=200, prefix=")]}'\n"):
        body = (prefix + json.dumps(data)).encode()
        self.send_response(status)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _proxy(self, token='proxy-token'):
        return {'token': token, 'tokenExpiresInSeconds': 3600, 'url': self.server.url + '/vm'}

    def _handle(self):
        colab, url = self.server, urlsplit(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        body = self.rfile.read(int(self.headers.get('Content-Length') or 0))
        if url.path.startswith('/vm/'):
            return self._model(url.path[3:], body)
        what = url.path.removeprefix('/tun/m/')
        if what == 'ccu-info':
            return self._json({'currentBalance': 100.0, 'consumptionRateHourly': 12.35 * len(colab.machines),
                               'assignmentsCount': len(colab.machines)})
        if what == 'assignments':
            return self._json({'assignments': [
                {'accelerator': 'T4' if 't4' in e else 'G4', 'endpoint': e, 'variant': 1, 'machineShape': 0, 'runtimeProxyInfo': self._proxy()}
                for e in colab.machines.values()]})
        if what == 'assign' and self.command == 'GET':
            there = colab.machines.get(query['nbh'])
            return self._json({'endpoint': there, 'runtimeProxyInfo': self._proxy()} if there else
                              {'acc': 'G4', 'nbh': query['nbh'], 'token': 'xsrf', 'variant': 'GPU'})
        if what == 'assign':
            colab.asked.append(query['nbh'])
            colab.on_ask()
            answer = colab.answers.pop(0) if colab.answers else 'ok'
            if isinstance(answer, int):
                return self._json({}, answer)
            endpoint = colab.machines[query['nbh']] = 'gpu-g4-%d' % len(colab.asked)
            if answer == 'lost':
                self.close_connection = True
                return self.connection.close()
            return self._json({'accelerator': 'G4', 'endpoint': endpoint, 'variant': 1, 'runtimeProxyInfo': self._proxy()})
        if what.startswith('unassign/'):
            endpoint = what.removeprefix('unassign/')
            if self.command == 'GET':
                return self._json({'token': 'xsrf'})
            if endpoint in colab.kept:
                return self._json({}, 500)
            colab.machines = {n: e for n, e in colab.machines.items() if e != endpoint or e in colab.ignored}
            return self._json({})
        if what == 'runtime-proxy-token':
            colab.passes += 1
            return self._json(self._proxy('pass-%d' % colab.passes))
        if what.endswith('/keep-alive/'):
            return self._json({})
        self._json({}, 404)

    def _model(self, path, body):
        colab = self.server
        if self.headers.get('X-Colab-Runtime-Proxy-Token') in (None, colab.refuse_pass):
            return self._json({}, 401, '')
        colab.seen.append((path, dict(self.headers), body))
        if path != '/v1/chat/completions':
            return self._json({'data': [{'id': 'a-model'}]}, prefix='')
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Transfer-Encoding', 'chunked')
        self.end_headers()
        for word in ('one', 'two', 'three'):
            piece = b'data: %s\n\n' % word.encode()
            self.wfile.write(b'%x\r\n%s\r\n' % (len(piece), piece))
            self.wfile.flush()
            time.sleep(0.15)
        self.wfile.write(b'0\r\n\r\n')

    do_GET = do_POST = _handle

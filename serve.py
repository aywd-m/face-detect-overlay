#!/usr/bin/env python3
"""Local test server: 127.0.0.1 ONLY (not reachable from the network), no caching, and the same strict
Content-Security-Policy as the app, sent as a header so it also covers the workers."""
import http.server, socketserver, sys
CSP = ("default-src 'none'; script-src 'self' 'wasm-unsafe-eval' blob:; worker-src 'self' blob:; "
       "connect-src 'self' blob: data:; img-src 'self' data: blob:; media-src 'self' blob:; style-src 'self' 'unsafe-inline'; "
       "font-src 'self'; form-action 'none'; base-uri 'none'; frame-src 'none'; object-src 'none'")
class H(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Content-Security-Policy', CSP)
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()
    def log_message(self, *a): pass
port = int(sys.argv[1]) if len(sys.argv) > 1 else 5173
with socketserver.TCPServer(('127.0.0.1', port), H) as s:
    s.serve_forever()

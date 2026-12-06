"""Static server for the web viewer under test, plus the screenshot hold: in shot mode the
page GETs /__hold, which blocks until the page GETs /__release once the scene is drawn (or
120 s pass), so a headless screenshot is not taken of the loading screen.

    scripts/viewer-serve.py <site-root> <port>
"""
import sys, threading, functools
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
root, port = sys.argv[1], int(sys.argv[2])
gate = threading.Event()
PNG = bytes.fromhex("89504e470d0a1a0a0000000d4948445200000001000000010806000000"
                    "1f15c4890000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082")
class H(SimpleHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path.startswith("/__hold"):
            gate.wait(120); gate.clear()
            self.send_response(200); self.send_header("Content-Type", "image/png"); self.end_headers(); self.wfile.write(PNG); return
        if self.path.startswith("/__release"):
            gate.set(); self.send_response(204); self.end_headers(); return
        return super().do_GET()
ThreadingHTTPServer(("127.0.0.1", port), functools.partial(H, directory=root)).serve_forever()

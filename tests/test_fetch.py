import hashlib
import http.server
import threading

import pytest

from voice_restore import fetch
from voice_restore.audio import UserError

DATA = bytes(range(256)) * 20000


@pytest.fixture
def server():
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.headers.get("Range"))
            start = int(seen[-1][6:-1]) if seen[-1] else 0
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(DATA) - start))
            self.end_headers()
            self.wfile.write(DATA[start:])

        def log_message(self, *a):
            pass

    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}/x", seen
    s.shutdown()


def test_download_resumes_and_checks(tmp_path, server):
    url, seen = server
    good, dst = hashlib.sha256(DATA).hexdigest(), tmp_path / "m" / "x.pt"
    dst.parent.mkdir()
    dst.with_name("x.pt.part").write_bytes(DATA[:1000])
    fetch.download(url, dst, len(DATA), good, say=lambda m: None)
    assert dst.read_bytes() == DATA and seen == ["bytes=1000-"]
    fetch.download(url, dst, len(DATA), good, say=lambda m: None)
    assert len(seen) == 1  # already there


def test_wrong_content_is_rejected(tmp_path, server):
    with pytest.raises(UserError):
        fetch.download(server[0], tmp_path / "x.pt", len(DATA), "0" * 64, say=lambda m: None)
    assert list(tmp_path.iterdir()) == []


def test_missing_model_says_what_to_do(tmp_path, monkeypatch):
    monkeypatch.setenv("VRESTORE_HOME", str(tmp_path))
    with pytest.raises(UserError, match="vrestore setup"):
        fetch.require("unipase")

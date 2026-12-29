"""The review page. Double-click "start-worst-tech-support.command" to open it.

Runs only on your own computer. Every Keep or Bin is saved straight away.
"""
import json
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_drafts
from pack_for_colab import pack

ROOT = Path(__file__).resolve().parent.parent
ANSWERS = ROOT / "data" / "answers"
PORT = int(os.environ.get("PORT", 8791))
LOCK = threading.Lock()


def read(name, default):
    path = ANSWERS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def save(change):
    with LOCK:
        rows = read("review.json", [])
        row = next(r for r in rows if r["id"] == change["id"])
        if change["status"] not in ("keep", "bin", "todo"):
            raise ValueError("unknown status")
        text = str(change["answer"]).strip()
        if change["status"] == "keep" and not text:
            raise ValueError("an empty answer can't be kept")
        if text and text != row["answer"]:
            row.setdefault("draft", row["answer"])  # remember the first version
            row["answer"] = text
        row["status"] = change["status"]
        tmp = ANSWERS / "review.json.tmp"
        tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, ANSWERS / "review.json")
        return row


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, kind="application/json", code=200):
        body = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.reply((ROOT / "src/review.html").read_bytes(), "text/html")
        elif self.path == "/data":
            self.reply({"rows": read("review.json", []), "reference": read("reference.json", {}),
                        "voice": read("voice_scores.json", {})})
        else:
            self.reply({"error": "not found"}, code=404)

    def do_POST(self):
        # Only accept requests from the page itself, not from other websites.
        if self.headers.get("Origin") not in (f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"):
            return self.reply({"error": "refused"}, code=403)
        try:
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if self.path == "/save":
                self.reply(save(json.loads(body)))
            elif self.path == "/pack":
                target, kept = pack()
                self.reply({"file": target.name, "folder": str(target.parent), "kept": kept})
            else:
                self.reply({"error": "not found"}, code=404)
        except Exception as err:
            self.reply({"error": str(err)}, code=400)

    def log_message(self, *args):
        pass


def main():
    build_drafts.main()
    url = f"http://127.0.0.1:{PORT}"
    try:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:
        print(f"Already running. Opening {url}")
        webbrowser.open(url)
        return
    print(f"Review page: {url}\nLeave this window open while you work. Close it when you're done.")
    if not os.environ.get("NO_BROWSER"):
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

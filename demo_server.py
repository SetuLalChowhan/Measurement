"""
Body measurement demo server.

Runs the Python AI engine (app.py) and serves the SAME web UI that is
deployed on Vercel (vercel-web/). The page asks /health which engine is
available: here it gets "python" and sends photos to /upload_images; on
Vercel there is no /health, so the page measures inside the browser.
Both use the same pose_landmarker_heavy model, so results match.

    python demo_server.py   ->  http://localhost:8001/
"""
import os
import sys
import webbrowser
from threading import Timer

from flask import abort, send_from_directory

# Windows consoles default to cp1252, which cannot print Bangla
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

print("AI মডেল লোড হচ্ছে... (MediaPipe Pose Landmarker heavy)")
from app import app  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(HERE, "vercel-web")
PORT = int(os.environ.get("PORT", 8001))
STATIC_FILES = {"index.html", "measure-engine.js", "camera.js"}


@app.route("/")
def demo_page():
    return send_from_directory(WEB_DIR, "index.html")


@app.route("/<path:name>")
def web_file(name):
    if name not in STATIC_FILES:
        abort(404)
    return send_from_directory(WEB_DIR, name)


@app.route("/health")
def health():
    return {"status": "ok", "engine": "python"}


@app.after_request
def allow_cors(response):
    # Lets the page also work if it is opened from another port (?api=...).
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


if __name__ == "__main__":
    url = f"http://localhost:{PORT}/"
    print(f"\nডেমো চালু হয়েছে: {url}\n(বন্ধ করতে Ctrl+C চাপুন)\n")
    Timer(1.5, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=PORT, debug=False)

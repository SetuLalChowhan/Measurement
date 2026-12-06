"""
Body measurement demo server.

Wraps the original app.py from JavTahir/Live-Measurements-Api without
changing it: it reuses the same Flask app (the same AI models and the same
/upload_images endpoint) and adds the demo page at http://localhost:8001/

Put this file and index.html in the same folder as app.py, then run:
    python demo_server.py
"""
import os
import webbrowser
from threading import Timer

from flask import send_from_directory

print("AI মডেল লোড হচ্ছে... (স্ট্যাটলেস MediaPipe Pose + Segmentation)")
from app import app  # noqa: E402  (loads MediaPipe Pose + Segmentation)

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("PORT", 8001))


@app.route("/")
def demo_page():
    return send_from_directory(HERE, "index.html")


@app.route("/health")
def health():
    return {"status": "ok"}


@app.after_request
def allow_cors(response):
    # Lets the page also work if it is opened as a file or from another port.
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


if __name__ == "__main__":
    url = f"http://localhost:{PORT}/"
    print(f"\nডেমো চালু হয়েছে: {url}\n(বন্ধ করতে Ctrl+C চাপুন)\n")
    Timer(1.5, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=PORT, debug=False)

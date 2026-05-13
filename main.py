import os
import threading
import time
import webbrowser

from uvicorn import run as app_run

from app import app
from src.constants import APP_HOST, APP_PORT


def open_browser():
    time.sleep(2)
    webbrowser.open(f"http://127.0.0.1:{APP_PORT}/")


if __name__ == "__main__":
    print("Signature Recognition API running")
    print(f"Server bind: http://{APP_HOST}:{APP_PORT}")
    print(f"Local App: http://127.0.0.1:{APP_PORT}/")
    print(f"Swagger UI: http://127.0.0.1:{APP_PORT}/docs")
    print(f"Health Check: http://127.0.0.1:{APP_PORT}/health")

    if os.getenv("AUTO_OPEN_BROWSER", "false").lower() == "true":
        threading.Thread(target=open_browser, daemon=True).start()

    app_run(
        app,
        host=APP_HOST,
        port=APP_PORT,
    )
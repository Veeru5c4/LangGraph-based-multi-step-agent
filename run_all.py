import os
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    """Run FastAPI backend and Streamlit frontend from a single script.

    Usage:
        python run_all.py
    """

    root = Path(__file__).resolve().parent
    env = os.environ.copy()

    # Backend: uvicorn backend:app --host localhost --port 8000 --reload
    backend_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "backend:app",
        "--host",
        "localhost",
        "--port",
        "8000",
        "--reload",
    ]

    # Frontend: streamlit run streamlit_app.py
    frontend_cmd = [
        "streamlit",
        "run",
        str(root / "streamlit_app.py"),
    ]

    print("Starting FastAPI backend on http://localhost:8000 ...")
    backend_proc = subprocess.Popen(
        backend_cmd,
        cwd=str(root),
        env=env,
    )

    # Give the backend a moment to start up before launching Streamlit
    time.sleep(2)

    try:
        print("Starting Streamlit frontend ...")
        frontend_proc = subprocess.Popen(
            frontend_cmd,
            cwd=str(root),
            env=env,
        )

        # Wait for the Streamlit process to exit (Ctrl+C in its terminal)
        frontend_proc.wait()
    except KeyboardInterrupt:
        print("\nReceived KeyboardInterrupt, shutting down...")
    finally:
        # Ensure backend is terminated when frontend stops
        backend_proc.terminate()
        try:
            backend_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            backend_proc.kill()


if __name__ == "__main__":
    main()



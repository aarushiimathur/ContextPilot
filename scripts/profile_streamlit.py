"""Measure the real Streamlit server process tree during the Edge workflow."""
import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import psutil


def snapshot(process):
    total = 0
    for member in [process, *process.children(recursive=True)]:
        try:
            total += member.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scanned", action="store_true")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    environment = os.environ | {
        "CP_STREAMLIT_LOCAL": "1", "CP_STREAMLIT_TEST_URL": url,
        "CP_STREAMLIT_E2E_SCANNED": str(int(args.scanned)),
        "CP_STREAMLIT_E2E_LIVE": str(int(args.live)),
        "CONTEXTPILOT_E2E_PYTHON": sys.executable, "OMP_NUM_THREADS": "2",
    }
    start = time.monotonic()
    with subprocess.Popen([
        sys.executable, "-m", "streamlit", "run", "streamlit_app.py",
        "--server.address", "127.0.0.1", "--server.port", str(port),
    ], cwd=root, env=environment) as server:
        browser = None
        try:
            process = psutil.Process(server.pid)
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline and server.poll() is None:
                try:
                    with urlopen(url + "/_stcore/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except (URLError, TimeoutError):
                    time.sleep(.1)
            else:
                raise RuntimeError("The Streamlit server did not become healthy.")
            ready = time.monotonic() - start
            idle = peak = snapshot(process)
            browser = subprocess.Popen(["node", "scripts/verify_streamlit.mjs"], cwd=root, env=environment)
            while browser.poll() is None:
                peak = max(peak, snapshot(process))
                time.sleep(.05)
            if browser.returncode:
                raise SystemExit(browser.returncode)
            cpu = process.cpu_times()
            print(json.dumps({
                "scanned_pdf": args.scanned, "ollama": args.live,
                "server_ready_seconds": round(ready, 2),
                "idle_server_mib": round(idle / 1024**2, 1),
                "peak_server_tree_mib": round(peak / 1024**2, 1),
                "server_process_cpu_seconds": round(cpu.user + cpu.system, 2),
                "elapsed_seconds": round(time.monotonic() - start, 2),
            }, indent=2))
        finally:
            if browser is not None and browser.poll() is None:
                browser.terminate()
                browser.wait()
            server.terminate()


if __name__ == "__main__":
    main()

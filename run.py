"""Launch the demo API and Gradio in one terminal. Ctrl+C stops both."""
import argparse
from contextlib import ExitStack
import os
import secrets
import signal
import socket
import subprocess
import sys
import time

import requests

from src.config import ROOT, load_config


def wait_for_api(process, port, token, timeout=120):
    # /catalog is available while the models warm up, so the UI can show progress.
    deadline = time.monotonic() + timeout
    with requests.Session() as session:
        session.trust_env = False
        while process.poll() is None:
            if time.monotonic() >= deadline:
                raise SystemExit("Timed out waiting for the backend.")
            try:
                response = session.get(f"http://127.0.0.1:{port}/catalog",
                                       headers={"Authorization": f"Bearer {token}"},
                                       timeout=1, allow_redirects=False)
            except requests.ConnectionError:
                time.sleep(0.15)
                continue
            except requests.Timeout:
                continue
            if response.status_code != 200:
                raise SystemExit(f"Backend readiness check failed (HTTP {response.status_code}).")
            return
    raise SystemExit(process.returncode or 1)


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend-port", type=int, default=7861)
    parser.add_argument("--port", type=int, default=load_config()["demo"]["port"])
    parser.add_argument("--host")
    parser.add_argument("--auth", help="UI login (or set IR_DEMO_AUTH)")
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--no-warmup", action="store_true")
    args = parser.parse_args(argv)
    if not all(0 < p < 65536 for p in (args.backend_port, args.port)) or args.port == args.backend_port:
        parser.error("Choose two distinct ports between 1 and 65535.")
    with socket.socket() as probe:
        if os.name == "posix":
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", args.backend_port))
        except OSError:
            parser.error(f"Backend port {args.backend_port} unavailable. Try --backend-port 7862.")

    token = secrets.token_hex(32)
    env = dict(os.environ, IR_BACKEND_TOKEN=token)
    backend = ["app.backend", "--port", str(args.backend_port)]
    frontend = ["app.app", "--backend-port", str(args.backend_port), "--port", str(args.port)]
    if args.offline:
        backend.append("--offline")
    if args.no_warmup:
        backend.append("--no-warmup")
    if args.host:
        frontend.extend(["--host", args.host])
    if args.share:
        frontend.append("--share")

    def launch(command, child_env):
        return subprocess.Popen([sys.executable, "-u", "-m", *command], cwd=ROOT, env=child_env)

    try:
        with ExitStack() as cleanup:
            api = launch(backend, env)
            cleanup.callback(stop, api)
            wait_for_api(api, args.backend_port, token)
            ui = launch(frontend, dict(env, IR_DEMO_AUTH=args.auth) if args.auth else env)
            cleanup.callback(stop, ui)
            print("Starting Gradio. Press Ctrl+C to stop both services.", flush=True)
            while True:
                for child in (api, ui):
                    code = child.poll()
                    if code is not None:
                        return code
                time.sleep(0.25)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    sys.exit(main())

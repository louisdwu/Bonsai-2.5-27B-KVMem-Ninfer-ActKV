"""Safe single-arm GPU runner for 127.0.0.1:8081 (never touches port 8080)."""
from __future__ import annotations

import argparse
import json
import secrets
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVER_EXE = ROOT / "build" / "ninfer-sm75" / "portable" / "ninfer-serve.exe"
SETTINGS = json.loads((ROOT / "local.settings.json").read_text(encoding="utf-8"))


def port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def wait_ready(base_url: str, proc: subprocess.Popen[bytes], timeout_s: int = 120) -> dict:
    deadline = time.time() + timeout_s
    last_err = ""
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"ninfer-serve exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{base_url}/v1/load", timeout=2) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if resp.status == 200 and data.get("loaded", True):
                    return data
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.5)
    raise TimeoutError(f"Server not ready within {timeout_s}s: {last_err}")


def shutdown_server(base_url: str, admin_token: str, proc: subprocess.Popen[bytes]) -> None:
    try:
        req = urllib.request.Request(
            f"{base_url}/shutdown",
            data=b"{}",
            headers={"Authorization": f"Bearer {admin_token}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10):
            pass
    except Exception:
        pass
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.terminate()
        proc.wait(timeout=10)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--server-args", nargs=argparse.REMAINDER, required=True)
    parser.add_argument("--mode", choices=["g2", "g3"], default="g2")
    parser.add_argument("--target-tokens", type=int, default=45000)
    parser.add_argument("--turns", type=int, default=30)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    host = SETTINGS["experimental_host"]
    port = int(SETTINGS["experimental_port"])
    if port == int(SETTINGS["existing_service_port_do_not_touch"]):
        raise RuntimeError("Refusing to use protected port 8080")
    if port_open(host, port):
        raise RuntimeError(f"Port {host}:{port} is already occupied; aborting")

    server_args = list(args.server_args)
    if server_args and server_args[0] == "--":
        server_args = server_args[1:]

    admin_token = secrets.token_hex(12)
    log_path = ROOT / args.log
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(SERVER_EXE),
        SETTINGS["model_path"],
        "--model-id", SETTINGS["model_id"],
        "--host", host,
        "--port", str(port),
        "--admin-token", admin_token,
        *server_args,
    ]
    base_url = f"http://{host}:{port}"

    with log_path.open("wb") as log_f:
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, cwd=str(ROOT))
        try:
            load_info = wait_ready(base_url, proc, timeout_s=120)
            print(f"[{args.name}] ready; /v1/load={json.dumps(load_info, ensure_ascii=False)}")
            eval_cmd = [
                sys.executable,
                str(ROOT / "scripts" / "eval_suite.py"),
                "--base-url", base_url,
                "--model", SETTINGS["model_id"],
                "--mode", args.mode,
                "--target-tokens", str(args.target_tokens),
                "--turns", str(args.turns),
                "--out", args.out,
            ]
            res = subprocess.run(eval_cmd, cwd=str(ROOT), check=False)
            return res.returncode
        finally:
            shutdown_server(base_url, admin_token, proc)


if __name__ == "__main__":
    raise SystemExit(main())

"""Prepare pinned sources inside this workspace; never build or start a model."""
from __future__ import annotations

import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / "provenance.lock.json"
LOG_PATH = ROOT / "logs" / "source-prepare.log"
RESULT_PATH = ROOT / "results" / "source-preparation.json"
GIT = shutil.which("git")
ENV = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"}


def inside(path: Path) -> Path:
    path = path.resolve()
    if not path.is_relative_to(ROOT):
        raise RuntimeError(f"Refusing a write outside the workspace: {path}")
    return path


def log(message: str) -> None:
    print(message, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as stream:
        stream.write(message + "\n")


def git(repo: Path, *args: str, capture: bool = False, check: bool = True) -> subprocess.CompletedProcess:
    inside(repo)
    command = [GIT, "-C", str(repo), *args]
    log("$ git " + " ".join(args))
    if capture:
        result = subprocess.run(command, env=ENV, text=True, encoding="utf-8", errors="replace", capture_output=True)
        if check and result.returncode:
            raise RuntimeError(result.stderr.strip() or result.stdout.strip())
        return result
    with subprocess.Popen(command, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace", bufsize=1) as process:
        assert process.stdout is not None
        for line in process.stdout:
            log(line.rstrip())
        code = process.wait()
    if check and code:
        raise RuntimeError(f"git {' '.join(args)} exited with {code}; see {LOG_PATH}")
    return subprocess.CompletedProcess(command, code)


def checkout(name: str, repository: str, revision: str, allow_staged: bool = False) -> Path:
    dest = inside(ROOT / "sources" / name)
    if not dest.exists():
        git(ROOT, "-c", "core.autocrlf=false", "-c", "core.longpaths=true", "clone",
            "--depth", "1", "--filter=blob:none", "--no-checkout", repository, str(dest))
    if not (dest / ".git").is_dir():
        raise RuntimeError(f"Not an independent Git checkout: {dest}")
    remote = git(dest, "remote", "get-url", "origin", capture=True).stdout.strip()
    if remote != repository:
        raise RuntimeError(f"Unexpected source repository at {dest}: {remote}")
    git(dest, "config", "core.autocrlf", "false")
    git(dest, "config", "core.longpaths", "true")
    available = git(dest, "rev-parse", "--verify", revision + "^{commit}", capture=True, check=False)
    if available.returncode:
        git(dest, "fetch", "--depth", "1", "--filter=blob:none", "origin", revision)
    # A new --no-checkout clone has no worktree files and may report every path deleted.
    # Populate only when the directory contains nothing except Git metadata.
    if all(child.name == ".git" for child in dest.iterdir()):
        git(dest, "checkout", "--detach", revision)
    head = git(dest, "rev-parse", "--verify", "HEAD", capture=True, check=False)
    head_value = head.stdout.strip() if head.returncode == 0 else None
    status = git(dest, "status", "--porcelain", "--untracked-files=all", capture=True).stdout
    if head_value != revision:
        if status:
            raise RuntimeError(f"Source has changes; refusing to replace checkout at {dest}")
        git(dest, "checkout", "--detach", revision)
    elif not status:
        # A no-checkout clone can have HEAD at the requested commit and an empty index.
        indexed = git(dest, "ls-files", capture=True).stdout
        if not indexed.strip():
            git(dest, "checkout", "--detach", revision)
    elif not allow_staged:
        raise RuntimeError(f"Source has changes; refusing to overwrite them at {dest}")
    # Never hide edits in a partially prepared tree.
    if git(dest, "diff", "--quiet", capture=True, check=False).returncode:
        raise RuntimeError(f"Unstaged source changes found at {dest}")
    if git(dest, "ls-files", "--others", "--exclude-standard", capture=True).stdout.strip():
        raise RuntimeError(f"Untracked source files found at {dest}")
    return dest


def main() -> None:
    if GIT is None:
        raise RuntimeError("git is required")
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    settings = json.loads((ROOT / "local.settings.json").read_text(encoding="utf-8"))
    original = Path(settings["original_project"]).resolve()
    if ROOT == original or ROOT.is_relative_to(original) or original.is_relative_to(ROOT):
        raise RuntimeError("Workspace and original project must be separate sibling trees")
    # Check trusted local patch copies before network activity or index modifications.
    for patch in lock["ninfer"]["patches"]:
        path = inside(ROOT / patch["local_path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != patch["sha256"]:
            raise RuntimeError(f"Patch checksum mismatch: {path.name}")
    log("Preparing pinned sources only. No build, model load, or service operations.")
    kvmem = checkout("kvmem", lock["kvmem"]["repository"], lock["kvmem"]["revision"])
    metadata = json.loads((kvmem / "backends" / "versions.json").read_text(encoding="utf-8"))["ninfer"]
    if metadata["base_commit"] != lock["ninfer"]["base_revision"] or metadata["patched_tree"] != lock["ninfer"]["patched_tree"]:
        raise RuntimeError("Pinned KVMem manifest differs from the workspace lock")
    if [(p["id"], p["sha256"], p["after_tree"]) for p in metadata["patches"]] != [
            (p["id"], p["sha256"], p["after_tree"]) for p in lock["ninfer"]["patches"]]:
        raise RuntimeError("Pinned upstream patch order/checksums differ from the workspace lock")
    ninfer = checkout("ninfer", lock["ninfer"]["repository"], lock["ninfer"]["base_revision"], allow_staged=True)
    base_tree = git(ninfer, "rev-parse", lock["ninfer"]["base_revision"] + "^{tree}", capture=True).stdout.strip()
    stages = [base_tree] + [p["after_tree"] for p in lock["ninfer"]["patches"]]
    tree = git(ninfer, "write-tree", capture=True).stdout.strip()
    if tree not in stages:
        raise RuntimeError("Unknown staged source state; refusing to reset or replace it")
    completed = stages.index(tree)
    for index, patch in enumerate(lock["ninfer"]["patches"], start=1):
        if index <= completed:
            log(f"Verified completed stage {index}: {patch['id']}")
            continue
        path = inside(ROOT / patch["local_path"])
        log(f"Checking stage {index}: {patch['id']}")
        git(ninfer, "apply", "--check", "--index", str(path))
        git(ninfer, "apply", "--index", str(path))
        tree = git(ninfer, "write-tree", capture=True).stdout.strip()
        if tree != patch["after_tree"]:
            raise RuntimeError(f"Unexpected tree after {patch['id']}: {tree}")
        log(f"Verified stage {index}: {tree}")
    final_tree = git(ninfer, "write-tree", capture=True).stdout.strip()
    if final_tree != lock["ninfer"]["patched_tree"]:
        raise RuntimeError("Prepared tree does not match the locked upstream integration")
    result = {
        "status": "prepared",
        "completed_local_time": datetime.datetime.now().astimezone().isoformat(),
        "workspace": str(ROOT),
        "kvmem_revision": lock["kvmem"]["revision"],
        "ninfer_base_revision": lock["ninfer"]["base_revision"],
        "ninfer_index_tree": final_tree,
        "verified_patch_stages": len(lock["ninfer"]["patches"]),
        "custom_actkv_port_completed": False,
        "compiled": False,
        "model_run": False,
        "service_started": False,
        "kvmem_cmake_source_dir": str(kvmem / "kvmem"),
        "note": "Independent clones. Upstream patches retained in NInfer index. No GPU work."
    }
    RESULT_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log("DONE: pinned source integration reproduced; all patch-stage trees match.")


if __name__ == "__main__":
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        main()
    except Exception as exc:
        message = f"STOPPED: {type(exc).__name__}: {exc}"
        log(message)
        RESULT_PATH.write_text(json.dumps({"status": "failed", "error": message, "workspace": str(ROOT),
            "compiled": False, "model_run": False, "service_started": False}, indent=2) + "\n", encoding="utf-8")
        sys.exit(1)

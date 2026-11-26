"""Build CPU-only port regression tests with workspace-local portable tools.

No CUDA context, model loads, services or protected-project writes.
Install tools separately with pip --target tools/python --cache-dir cache/pip.
"""
from __future__ import annotations
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools/python"
BUILD = ROOT / "build/host"
LOG = ROOT / "logs/host-tests.log"
RESULT = ROOT / "results/host-tests.json"
TARGETS = ["actkv_policy_test", "actkv_render_test", "query_policy_test",
           "token_options_test", "memory_contract_test", "kvmem_store_test",
           "generated_history_test"]
COMPILE_TARGETS = ["actkv_host_integration"]


def main() -> int:
    for directory in (BUILD, LOG.parent, RESULT.parent, ROOT / "cache/tmp",
                      ROOT / "cache/zig-global", ROOT / "cache/zig-local"):
        directory.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    for key in ("TEMP", "TMP", "TMPDIR"):
        env[key] = str(ROOT / "cache/tmp")
    env["ZIG_GLOBAL_CACHE_DIR"] = str(ROOT / "cache/zig-global")
    env["ZIG_LOCAL_CACHE_DIR"] = str(ROOT / "cache/zig-local")
    zig = TOOLS / "ziglang/zig.exe"
    cmake = TOOLS / "cmake/data/bin/cmake.exe"
    ninja = TOOLS / "bin/ninja.exe"
    ctest = cmake.with_name("ctest.exe")
    result = {"started_local_time": datetime.datetime.now().astimezone().isoformat(),
              "workspace": str(ROOT), "scope": "CPU policies, native Jinja rendering and shared KVMem tests",
              "cuda_engine_compiled": False, "model_run": False, "service_started": False,
              "targets": TARGETS, "compile_only_targets": COMPILE_TARGETS,
              "status": "running", "commands": []}
    def run(args: list[str]) -> None:
        result["commands"].append(args)
        RESULT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print("$ " + subprocess.list2cmdline(args), flush=True)
        with LOG.open("a", encoding="utf-8") as out:
            out.write("$ " + subprocess.list2cmdline(args) + "\n")
            out.flush()
            process = subprocess.run(args, cwd=ROOT, env=env, stdout=out,
                                     stderr=subprocess.STDOUT, check=False)
        if process.returncode:
            raise RuntimeError(f"Command exited {process.returncode}; inspect {LOG.relative_to(ROOT)}")
    LOG.write_text("CPU-only regression build\n", encoding="utf-8")
    try:
        for tool in (zig, cmake, ninja, ctest):
            if not tool.is_file():
                raise RuntimeError(f"Missing workspace tool: {tool}")
        dependency = json.loads((ROOT / "tests/host/dependencies.lock.json").read_text(encoding="utf-8"))["nvtx"]
        dependency_path = ROOT / dependency["path"]
        if not (dependency_path / "include/nvtx3/nvToolsExt.h").is_file():
            raise RuntimeError("Missing official NVTX headers; see tests/host/dependencies.lock.json")
        revision = subprocess.check_output(["git", "-C", str(dependency_path), "rev-parse", "HEAD"],
                                           cwd=ROOT, env=env, text=True).strip()
        if revision != dependency["revision"]:
            raise RuntimeError("NVTX header revision differs from the CPU test lock")
        result["nvtx_revision"] = revision
        run([str(zig), "version"])
        run([str(cmake), "-S", str(ROOT / "tests/host"), "-B", str(BUILD), "-G", "Ninja",
             "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_MAKE_PROGRAM={ninja.as_posix()}",
             f"-DCMAKE_C_COMPILER={zig.as_posix()}", "-DCMAKE_C_COMPILER_ARG1=cc -target x86_64-windows-gnu",
             f"-DCMAKE_CXX_COMPILER={zig.as_posix()}", "-DCMAKE_CXX_COMPILER_ARG1=c++ -target x86_64-windows-gnu"])
        run([str(cmake), "--build", str(BUILD), "--parallel", "2", "--target", *TARGETS, *COMPILE_TARGETS])
        expression = "^(" + "|".join(TARGETS) + ")$"
        junit = BUILD / "host-tests.junit.xml"
        run([str(ctest), "--test-dir", str(BUILD), "--output-on-failure", "--no-tests=error",
             "--output-junit", str(junit), "--timeout", "120", "-R", expression])
        suite = ET.parse(junit).getroot()
        cases = list(suite.iter("testcase"))
        result["tests"] = [{"name": case.attrib["name"], "status": case.attrib.get("status"),
                            "seconds": float(case.attrib.get("time", 0))} for case in cases]
        if {case.attrib["name"] for case in cases} != set(TARGETS):
            raise RuntimeError("CTest did not execute exactly the requested regression targets")
        result["status"] = "pass"
        return 0
    except Exception as error:
        result["status"] = "failed"
        result["error"] = str(error)
        print(str(error), flush=True)
        return 1
    finally:
        result["completed_local_time"] = datetime.datetime.now().astimezone().isoformat()
        RESULT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Result: {RESULT.relative_to(ROOT)} ({result['status']})", flush=True)


if __name__ == "__main__":
    sys.exit(main())

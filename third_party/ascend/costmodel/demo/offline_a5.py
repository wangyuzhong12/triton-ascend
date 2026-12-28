"""CPU-only A5 compiler driver for the UB example. No device or wheel changes."""
import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import triton
import triton.language as tl
from triton._C.libtriton import ir
from triton._C.libtriton.ascend import ir as ascend_ir
from triton.backends.ascend import _apply_ascend_patch
from triton.compiler.code_generator import ast_to_ttir
from triton.compiler.compiler import ASTSource

ROOT = Path(__file__).resolve().parents[4]
TARGET = "Ascend950PR_9579"
CACHE = Path(os.environ.get("A5_CACHE", "/root/a5-offline-ub-d64f4a5"))
IMAGE = os.environ.get("A5_IMAGE",
                       "quay.io/ascend/cann@sha256:cb62c2e7152c2aaa575b7f90fd7f34a205d32f977875c582a34c94ea392c03d9")
OPT = CACHE / "tools/bin/bishengir-opt"


def local_backend(name):
    # Pair the installed native extension with the Python files under test.
    path = ROOT / "third_party/ascend/backend" / (name.replace(".", "/") + ".py")
    spec = importlib.util.spec_from_file_location("triton.backends.ascend." + name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_apply_ascend_patch()
import triton.backends.ascend.runtime  # noqa: E402

local_backend("ub_recovery")
capture = local_backend("ub_capture")
compiler = local_backend("compiler")
runtime = local_backend("runtime.costmodel_runtime")
rescue = local_backend("runtime.ub_rescue")


def read_kernel(workspace, case):
    """Use the actual JIT body without importing device fixtures or invoking pytest."""
    path = workspace / (case["suite"] + "TritonKernel") / case["path"]
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    names = {case["kernel"], *case.get("helpers", [])}
    nodes = []
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef) and fn.name in names:
            # The profile already provides one fully bound original config.
            fn.decorator_list = [d for d in fn.decorator_list if ast.unparse(d).startswith("triton.jit")]
            nodes.append(fn)
    ns = dict(__file__=str(path), __name__="offline_ub_kernel", triton=triton, tl=tl)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    kernel = ns[case["kernel"]]
    types, constants = case["types"], case["constants"]
    if set(kernel.arg_names) != set(types) | set(constants) or set(types) & set(constants):
        raise ValueError(f"Static signature does not match {path.name}")
    attrs = {(i, ): [["tt.divisibility", 16]]
             for i, n in enumerate(kernel.arg_names)
             if types.get(n, "").startswith("*")}
    return kernel, ASTSource(kernel, types, constants, attrs=attrs)


def emit_command(text, meta, options, directory):
    # Intercept only command construction. The container runs the emitted
    # MLIR and real compiler flags with the archived A5 device limits.
    class CommandReady(Exception):
        pass

    result = []

    def emit(cmd, env, opt, metadata, tmpdir, bin_path, **kwargs):
        (directory / "input.mlir").write_bytes(Path(cmd[1]).read_bytes())
        flags = cmd[2:-2]
        if not flags[0].startswith("--target="):
            raise RuntimeError("unexpected TA compiler command")
        flags[0] = "--target=" + TARGET
        result.extend(re.sub(r"/[^ ]+/libdevice\.10\.bc", "/eval/libdevice.10.bc", v) for v in flags)
        raise CommandReady

    with patch.multiple(compiler, _get_npucompiler_path=lambda:
                        (str(CACHE / "tools/bin/bishengir-compile"), os.environ.copy()), _compile_device_limit=lambda _:
                        (False, 28, 56), is_cann_version_at_least=lambda *args: False,
                        _check_bishengir_api_change=lambda: True, _enable_print_ub_bits=lambda: True,
                        _is_debug_line_info_disabled=lambda: True, _run_vendor_npubin=emit):
        try:
            compiler.linalg_to_bin_enable_npu_compile_910_95(text, meta, options)
        except CommandReady:
            return result
    raise RuntimeError("TA did not emit the expected A5 compiler command")


def storage_end(directory):
    ends = [
        8 * max(obj["offset"]) + obj["extent"]
        for path in directory.glob("memory_info_*.json")
        for record in json.loads(path.read_text())["Record"] if record["scope"] == "ub"
        for obj in record["memory_info_array"]
    ]
    return max(ends, default=0)


def verify_backup_failure(directory, output):
    """Validation only. Require independent agreement with the unmodified failed allocation."""
    before = "// -----// IR Dump Before PlanMemory (hivm-plan-memory)"
    after = "// -----// IR Dump After PlanMemory Failed (hivm-plan-memory)"
    if output.count(after) != 1 or "error:" in output.lower():
        return None
    body = output.split(after)[0]
    if before not in body:
        return None
    module = body.rsplit(before, 1)[1].partition("\n")[2]
    # The isolated pass cannot process a backup dispatch function. Only
    # omit it from a diagnostic copy if it has no references in this module.
    backups = re.findall(r"(?m)^  func\.func @([\w.$-]+)\(.*hivm\.backup_function.*$", module)
    if len(backups) != 1 or not backups[0].endswith("_backup") or module.count("@" + backups[0]) != 1:
        return None
    start = module.index("  func.func @" + backups[0])
    end = module.find("\n  func.func ", start)
    if end < 0 or module[start:end].count("\n  }") != 1:
        return None
    opt = subprocess.run([str(OPT), "--hivm-plan-memory", "-o", os.devnull], text=True,
                         input=module[:start] + module[end:], capture_output=True, timeout=30)
    if not 0 < opt.returncode < 125:
        return None
    evidence = capture.parse_ub_overflow(opt.stderr)
    if evidence and storage_end(directory) == evidence[0] * 8:
        return evidence
    return None


def vendor(directory, flags, validation):
    # Capture the failed local planning pass even for validation controls.
    # Its output can establish a reference, never a model input for candidates.
    cmd, reason = capture.capture_command(["/eval/tools/bin/bishengir-compile", "input.mlir", *flags, "-o", "kernel"],
                                          (CACHE / "help").read_text())
    if reason or "--enable-tuning-mode=true" not in cmd:
        raise RuntimeError(f"Cannot isolate A5 trials ({reason})")
    args = [
        "docker", "run", "--pull=never", "--rm", "--network", "none", "--cpus=6", "-v", f"{directory}:/eval/run", "-w",
        "/eval/run", "-v", f"{CACHE}/tools:/eval/tools:ro", "-v", f"{CACHE}/libdevice.10.bc:/eval/libdevice.10.bc:ro",
        IMAGE, "bash", "-c", 'source /usr/local/Ascend/cann/set_env.sh || exit 1; '
        'export PATH=/eval/tools/bin:$PATH; ulimit -c 0; exec "$@"', "sh", *cmd
    ]
    t = time.perf_counter()
    proc = subprocess.run(args, capture_output=True, timeout=180)
    duration = round((time.perf_counter() - t) * 1000, 3)
    output = (proc.stdout + b"\n" + proc.stderr).decode(errors="replace")
    if re.search(r"retrying (?:compilation|with)|fallback with .*mode|fallback with all-op|compilation then succeeded",
                 output, re.I):
        raise RuntimeError("Compiler retry would invalidate the requested parameters")
    if proc.returncode == 0:
        return check_success(directory, output), None, None, None, duration, "allocation"
    error = subprocess.CalledProcessError(proc.returncode, cmd, output=proc.stdout, stderr=proc.stderr)
    before, why = capture.extract_snapshot(error, str(OPT))
    evidence = error.ascend_plan_evidence or capture.parse_ub_overflow(error.stderr)
    source = "plan_replay" if error.ascend_plan_evidence else "diagnostic"
    if validation and not evidence and why == "missing_local_snapshot" and proc.returncode == 1:
        evidence = verify_backup_failure(directory, output)
        source = "verified_backup_replay"
    if not evidence or not 0 < proc.returncode < 125:
        raise RuntimeError(f"Unconfirmed UB failure ({why}, rc={proc.returncode}): {output[-600:]}")
    return evidence[0], evidence[1], before, error.ascend_before_vf, duration, source


def check_success(directory, output):
    if not any(
        (directory / name).is_file() and (directory / name).stat().st_size for name in ("kernel.o", "kernel_reloc.o")):
        raise RuntimeError("Missing kernel binary")
    # Compare the compiler summary with the largest aligned end across cores.
    bits = [int(x) for x in re.findall(r"Allocated UB size\s*=\s*(\d+) bits", output)]
    if not bits or max(bits) <= 0 or max(bits) != (storage_end(directory) + 255) // 256 * 256:
        raise RuntimeError("UB allocation summary and PlanMemory records are missing or inconsistent")
    return max(bits) // 8


class Kernel:

    def __init__(self, workspace, case):
        self.fn, self.src = read_kernel(workspace, case)
        self.warps = case["warps"]

    def front(self, settings, seed=None):
        opts = dict(settings)
        if opts.get("multibuffer_mode"):
            opts["multibuffer_mode"] = dict(opts["multibuffer_mode"])
        backend = compiler.AscendBackend(compiler.GPUTarget("npu", TARGET, 32))
        options = backend.parse_options(dict(num_warps=self.warps, enable_graph_optimize=False, **opts))
        meta = dict(vars(options), target=SimpleNamespace(arch=TARGET))
        context = ir.context()
        ir.load_dialects(context)
        ascend_ir.load_dialects(context)

        def build():
            module = ast_to_ttir(self.fn, self.src, context, options, {"min_dot_size": compiler.min_dot_size(None)}, {})
            return compiler.make_ttir(module, meta, options)

        module = runtime._adapter_ttir(self.src, options, TARGET, context, ir, build, seed)
        return compiler.ttir_to_linalg(module, meta, options), meta, options

    def lower(self, settings, seed):
        text, meta, _ = self.front(settings, seed)
        return text, meta["enable_dynamic_cv_pipeline"]

    def compile(self, settings, *, validation=False):
        text, meta, options = self.front(settings)
        with tempfile.TemporaryDirectory(prefix="ub-demo-") as tmp:
            d = Path(tmp)
            flags = emit_command(text, meta, options, d)
            size, capacity, pre, vf, ms, evidence = vendor(d, flags, validation)
        return SimpleNamespace(size=size, capacity=capacity, pre=pre, vf=vf, ms=ms, evidence=evidence, text=text,
                               meta=meta)

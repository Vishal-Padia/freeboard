"""Native prime-rl Gate 0 harness on Modal (capstan profile).

Entrypoints:
  scripts/run-modal modal_app.py::validate
  scripts/run-modal modal_app.py::pilot [--limit 32] [--group-size 4]
  scripts/run-modal modal_app.py::rl --arm E_ipo_free --data gsm8k --max-steps 4 --run-name smoke-e
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import modal

PRIME_COMMIT = "a38e62800099e5f7a485a0d767c94afee782da22"
MODEL_ID = "arcee-ai/Trinity-Nano-Preview"
MODEL_REVISION = "e2ef4a3bebfb265283736454a24c8fb07cd30e75"

HF_CACHE = modal.Volume.from_name("freeboard-checkpoints", create_if_missing=True)
RUNS_VOL = modal.Volume.from_name("freeboard-runs", create_if_missing=True)

app = modal.App("freeboard-gate0")

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install(
        "git",
        "libnuma1",
        "libibverbs1",
        "libibverbs-dev",
        "libcurl4t64",
        "librdmacm1t64",
    )
    .uv_pip_install("uv==0.11.9")
    .run_commands(
        f"git init /opt/prime && cd /opt/prime && "
        f"git fetch --depth 1 https://github.com/PrimeIntellect-ai/prime-rl {PRIME_COMMIT} && "
        f"git checkout --detach FETCH_HEAD",
        "cd /opt/prime && git -c url.https://github.com/.insteadOf=git@github.com: "
        "submodule update --init --recursive --depth 1",
        "cd /opt/prime && uv sync --frozen --no-dev "
        "--extra gpu --extra flash-attn --extra disagg "
        "--package prime-rl --package gsm8k --package math-env --package math500 "
        "--python 3.12",
    )
    .add_local_dir("configs", "/root/configs")
)

PRIME_BIN = "/opt/prime/.venv/bin"


def _prime_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = f"{PRIME_BIN}:{env.get('PATH', '')}"
    env["TOKENIZERS_PARALLELISM"] = "false"
    return env


def _download_pinned_model() -> str:
    """Resolve the exact pinned HF revision into the shared cache volume."""
    out = subprocess.check_output(
        [
            f"{PRIME_BIN}/python",
            "-c",
            (
                "from huggingface_hub import snapshot_download; "
                f"print(snapshot_download({MODEL_ID!r}, revision={MODEL_REVISION!r}, "
                "allow_patterns=['*.json', '*.safetensors', '*.jinja', '*.txt', '*.model']))"
            ),
        ],
        text=True,
    ).strip()
    return out.splitlines()[-1]


def _collect_file_metrics(run_dir: Path) -> dict:
    """Read all trainer/orchestrator/eval scalar metric rows emitted by prime-rl's file monitor."""
    summary: dict = {"run_dir": str(run_dir), "files": []}
    for path in sorted(run_dir.rglob("*.jsonl")):
        rel = str(path.relative_to(run_dir))
        summary["files"].append(rel)
        if path.name == "metrics.jsonl":
            rows = []
            for line in path.read_text().splitlines():
                row = json.loads(line)
                if row.get("step") is not None or any(
                    k.startswith(("eval/", "train/", "mismatch_kl", "score_centering", "is_masked"))
                    for k in row
                ):
                    rows.append({k: v for k, v in row.items() if not k.startswith("inference/")})
            summary[rel] = rows
    return summary


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=300,
    retries=0,
    volumes={"/root/.cache/huggingface": HF_CACHE},
)
def validate_configs_remote(data: str = "gsm8k") -> dict:
    """Dry-run validate all 6 arms against prime-rl's RLConfig schema."""
    snapshot = _download_pinned_model()
    HF_CACHE.commit()
    arms = sorted(p.stem for p in Path("/root/configs/arms").glob("*.toml"))
    results = {}
    for arm in arms:
        cmd = [
            f"{PRIME_BIN}/rl",
            "@",
            "/root/configs/trinity_base.toml",
            "@",
            f"/root/configs/data/{data}.toml",
            "@",
            f"/root/configs/arms/{arm}.toml",
            "--model.name",
            snapshot,
            "--output-dir",
            "/tmp/dry-runs",
            "--run.name",
            f"dry-{arm}",
            "--dry-run",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        results[arm] = {
            "returncode": proc.returncode,
            "stderr_tail": proc.stderr[-1000:] if proc.returncode else "",
        }
        print(f"[validate] {arm}: rc={proc.returncode}", flush=True)
        if proc.returncode != 0:
            print(proc.stdout[-1500:], flush=True)
            print(proc.stderr[-1500:], flush=True)
    return {"model_snapshot": snapshot, "prime_commit": PRIME_COMMIT, "arms": results}


@app.function(
    image=image,
    gpu="H100",
    cpu=8,
    memory=65536,
    timeout=1200,
    retries=0,
    scaledown_window=2,
    volumes={
        "/root/.cache/huggingface": HF_CACHE,
        "/runs": RUNS_VOL,
    },
)
def run_pilot_remote(
    tasksets: list[str],
    limit: int = 32,
    group_size: int = 4,
    max_tokens: int = 1536,
) -> dict:
    """Difficulty pilot: serve pinned Trinity-Nano via prime-rl inference and run native eval."""
    import urllib.error
    import urllib.request

    snapshot = _download_pinned_model()
    HF_CACHE.commit()

    print(f"Starting prime-rl inference server for {MODEL_ID}@{MODEL_REVISION}", flush=True)
    server = subprocess.Popen(
        [
            f"{PRIME_BIN}/inference",
            "--vllm.model",
            snapshot,
            "--vllm.max-model-len",
            "4096",
            "--vllm.gpu-memory-utilization",
            "0.85",
            "--vllm.reasoning-parser",
            "None",
            "--vllm.tool-call-parser",
            "None",
        ],
        env=_prime_env(),
    )
    t0 = time.monotonic()
    try:
        for _ in range(180):
            if server.poll() is not None:
                raise RuntimeError(f"Inference server exited early with code {server.returncode}")
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except (urllib.error.URLError, TimeoutError, OSError):
                pass
            time.sleep(2)
        else:
            raise TimeoutError("Inference server did not become ready within 6 minutes")
        print(f"Inference server ready in {time.monotonic() - t0:.1f}s", flush=True)

        report: dict = {
            "model": MODEL_ID,
            "revision": MODEL_REVISION,
            "prime_commit": PRIME_COMMIT,
            "limit": limit,
            "group_size": group_size,
            "max_tokens": max_tokens,
            "tasksets": {},
        }
        out_root = Path("/runs/pilots")
        out_root.mkdir(parents=True, exist_ok=True)
        for taskset in tasksets:
            run_name = f"pilot-{taskset}-n{limit}-g{group_size}"
            eval_toml = Path(f"/tmp/{run_name}.toml")
            eval_toml.write_text(
                f'model = "{snapshot}"\n'
                f"group_size = {group_size}\n\n"
                "[select]\n"
                f"limit = {limit}\n\n"
                "[client]\n"
                'base_url = "http://127.0.0.1:8000/v1"\n\n'
                "[concurrency]\n"
                "min_inflight = 8\n"
                "max_inflight = 64\n\n"
                "[sampling]\n"
                "temperature = 1.0\n"
                "top_p = 0.99\n"
                "top_k = 512\n"
                f"max_completion_tokens = {max_tokens}\n\n"
                "[[source]]\n"
                f'env.taskset.id = "{taskset}"\n'
                'env.agent.harness.id = "null"\n'
                'env.agent.runtime.type = "subprocess"\n'
            )
            ts_start = time.monotonic()
            print(f"\n=== Running eval pilot: {taskset} (n={limit}, g={group_size}) ===", flush=True)
            subprocess.run(
                [
                    f"{PRIME_BIN}/eval",
                    "@",
                    str(eval_toml),
                    "--output-dir",
                    str(out_root),
                    "--run.name",
                    run_name,
                    "--clean",
                ],
                env=_prime_env(),
                check=True,
            )
            elapsed = time.monotonic() - ts_start
            run_dir = out_root / run_name
            report["tasksets"][taskset] = {
                "elapsed_seconds": round(elapsed, 2),
                "metrics": _collect_file_metrics(run_dir),
            }
        RUNS_VOL.commit()
        return report
    finally:
        server.terminate()
        try:
            server.wait(15)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


@app.function(
    image=image,
    gpu="H200:2",
    cpu=12,
    memory=163840,
    timeout=3600,
    retries=0,
    scaledown_window=2,
    volumes={
        "/root/.cache/huggingface": HF_CACHE,
        "/runs": RUNS_VOL,
    },
)
def run_rl_remote(
    arm: str,
    data: str,
    run_name: str,
    max_steps: int = 4,
    extra_args: list[str] | None = None,
) -> dict:
    """Run native prime-rl on 2xH200 (1 trainer + 1 inference) and persist outputs."""
    snapshot = _download_pinned_model()
    HF_CACHE.commit()

    out_root = Path("/runs/rl")
    out_root.mkdir(parents=True, exist_ok=True)
    cmd = [
        f"{PRIME_BIN}/rl",
        "@",
        "/root/configs/trinity_base.toml",
        "@",
        f"/root/configs/data/{data}.toml",
        "@",
        f"/root/configs/arms/{arm}.toml",
        "--model.name",
        snapshot,
        "--max-steps",
        str(max_steps),
        "--output-dir",
        str(out_root),
        "--run.name",
        run_name,
        "--no-dashboard",
        *(extra_args or []),
    ]
    print("Launching native prime-rl:", " ".join(cmd), flush=True)
    t0 = time.monotonic()
    run_dir = out_root / run_name

    import threading

    stop_tail = threading.Event()

    def _tail_trainer_log() -> None:
        log_file = run_dir / "logs" / "attempt_1" / "trainer.log"
        pos = 0
        while not stop_tail.is_set():
            if log_file.exists():
                try:
                    with log_file.open("r", errors="replace") as fh:
                        fh.seek(pos)
                        for line in fh:
                            if "Step " in line or "Mismatch" in line or "ERROR" in line or "CRITICAL" in line:
                                print(f"[trainer] {line.rstrip()}", flush=True)
                        pos = fh.tell()
                except OSError:
                    pass
            stop_tail.wait(5.0)

    tailer = threading.Thread(target=_tail_trainer_log, daemon=True)
    tailer.start()
    try:
        subprocess.run(cmd, env=_prime_env(), check=True)
    finally:
        stop_tail.set()
        tailer.join(timeout=5)
    elapsed = time.monotonic() - t0
    RUNS_VOL.commit()
    manifest = {
        "run_name": run_name,
        "arm": arm,
        "data": data,
        "max_steps": max_steps,
        "extra_args": extra_args or [],
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "prime_commit": PRIME_COMMIT,
        "elapsed_seconds": round(elapsed, 2),
        "metrics": _collect_file_metrics(run_dir),
    }
    (run_dir / "freeboard_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    RUNS_VOL.commit()
    return manifest


@app.local_entrypoint()
def validate(data: str = "gsm8k"):
    res = validate_configs_remote.remote(data=data)
    print(json.dumps(res, indent=2))
    failed = [k for k, v in res["arms"].items() if v["returncode"] != 0]
    if failed:
        raise SystemExit(f"Config validation failed for arms: {failed}")


@app.local_entrypoint()
def pilot(
    tasksets: str = "gsm8k,math500",
    limit: int = 32,
    group_size: int = 4,
    max_tokens: int = 1536,
):
    report = run_pilot_remote.remote(
        tasksets=[t.strip() for t in tasksets.split(",") if t.strip()],
        limit=limit,
        group_size=group_size,
        max_tokens=max_tokens,
    )
    out = Path("artifacts/difficulty-pilot.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved pilot report to {out}")


@app.local_entrypoint()
def rl(
    arm: str = "E_ipo_free",
    data: str = "gsm8k",
    run_name: str = "smoke-e-ipo-free",
    max_steps: int = 4,
    lr: str = "",
    max_staleness: int = -1,
    save_ckpt_interval: int = 0,
):
    extra: list[str] = []
    if lr:
        extra += ["--trainer.optim.lr", lr]
    if max_staleness >= 0:
        extra += ["--orchestrator.max-staleness", str(max_staleness)]
    if save_ckpt_interval > 0:
        extra += ["--ckpt.interval", str(save_ckpt_interval)]
    manifest = run_rl_remote.remote(
        arm=arm,
        data=data,
        run_name=run_name,
        max_steps=max_steps,
        extra_args=extra,
    )
    out = Path(f"artifacts/runs/{run_name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved run manifest to {out} (elapsed={manifest['elapsed_seconds']}s)")

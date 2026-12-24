"""Score the saved Trinity rollout on one Modal GPU."""

import json
from pathlib import Path

import modal

from trinity_rollout import base_image
from trinity_rollout import verify_capture

app = modal.App("freeboard-trainer-replay")
image = (
    base_image.run_commands(
        "cd /opt/prime && uv sync --frozen --no-dev --extra gpu --extra flash-attn"
    )
    .add_local_python_source("trinity_rollout")
    .add_local_file("trainer_probe.py", "/root/trainer_probe.py")
)


@app.function(
    image=image,
    gpu="H100",
    timeout=900,
    retries=0,
    memory=65536,
    volumes={
        "/root/.cache/huggingface": modal.Volume.from_name(
            "freeboard-checkpoints", create_if_missing=True
        )
    },
)
def score(rollout):
    import subprocess

    Path("/tmp/input.json").write_text(json.dumps(rollout))
    print("Starting single-GPU fixed-weight trainer replay", flush=True)
    subprocess.run(
        [
            "/opt/prime/.venv/bin/torchrun",
            "--standalone",
            "--nproc-per-node=1",
            "/root/trainer_probe.py",
        ],
        check=True,
    )
    return json.loads(Path("/tmp/result.json").read_text())


@app.local_entrypoint()
def main():
    rollout = json.loads(Path("artifacts/trinity-nano-top20-rollout.json").read_text())
    verify_capture(rollout)
    result = score.remote(rollout)
    Path("artifacts/trinity-trainer-replay.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(result["summary"])

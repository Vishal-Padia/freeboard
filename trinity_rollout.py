"""Capture one fixed-checkpoint rollout with the pinned prime-rl engine on Modal."""

import base64
import json
from pathlib import Path

import modal

PRIME = "a38e62800099e5f7a485a0d767c94afee782da22"
MODEL = "arcee-ai/Trinity-Nano-Preview"
REVISION = "e2ef4a3bebfb265283736454a24c8fb07cd30e75"
app = modal.App("freeboard-trinity")
image = (
    modal.Image.from_registry("nvidia/cuda:13.0.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "libnuma1", "libibverbs1", "libibverbs-dev")
    .uv_pip_install("uv==0.11.9")
    .run_commands(
        "git init /opt/prime && cd /opt/prime && git fetch --depth 1 https://github.com/PrimeIntellect-ai/prime-rl "
        + PRIME + " && git checkout --detach FETCH_HEAD",
        "cd /opt/prime && git -c url.https://github.com/.insteadOf=git@github.com: "
        "submodule update --init --recursive --depth 1",
        "cd /opt/prime && uv sync --frozen --no-dev --extra inference --python 3.12",
    )
)


base_image = image.apt_install("libcurl4t64", "librdmacm1t64")
image = base_image.add_local_file("trinity_probe.py", "/root/trinity_probe.py")

@app.function(image=image, gpu="H100", timeout=900, retries=0)
def capture():
    import subprocess

    print(f"Starting Trinity capture on H100: model={MODEL}@{REVISION} prime-rl={PRIME}", flush=True)
    subprocess.run(
        ["/opt/prime/.venv/bin/python", "-u", "/root/trinity_probe.py", MODEL, REVISION],
        check=True,
    )
    result = json.loads(Path("/tmp/freeboard-rollout.json").read_text())
    print(f"Returning capture: {result['checks']}", flush=True)
    return result


def verify_capture(result):
    checks = result["checks"]
    if result["prime_commit"] != PRIME or not checks["valid_logprobs"] or not checks["aligned_rows"]:
        raise ValueError(f"Unexpected revision, probabilities or token alignment: {checks}")
    routes = result["routed_experts"]
    positions = len(result["prompt_ids"]) + len(result["token_ids"]) - 1
    if routes["shape"] != [positions, 56, 8] or routes["dtype"] != "uint8" or not result["token_ids"]:
        raise ValueError("Unexpected Trinity route dimensions or empty completion")
    data = base64.b64decode(routes["data"], validate=True)
    if len(data) != positions * 56 * 8:
        raise ValueError("Incomplete route payload")
    for position in range(positions):
        # Trinity layers 0 and 1 are dense. Layers 2 through 55 each select 8 of 128 experts.
        for layer in range(2, 56):
            start = (position * 56 + layer) * 8
            experts = data[start:start + 8]
            if max(experts) >= 128 or len(set(experts)) != 8:
                raise ValueError(f"Invalid experts at position {position}, layer {layer}")


@app.local_entrypoint()
def main():
    result = capture.remote()
    verify_capture(result)
    path = Path("artifacts/trinity-nano-top20-rollout.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Verified and saved {path}: {result['checks']}")

"""Runs inside the pinned prime-rl virtual environment."""
import base64
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import requests
from transformers import AutoTokenizer


log = logging.getLogger("freeboard.trinity")


def unpack(field):
    return np.frombuffer(base64.b64decode(field["data"]), dtype=field["dtype"]).reshape(field["shape"])


def main(model, revision):
    from prime_rl.configs.components.engine import EngineConfig

    config = EngineConfig.model_validate({
        "enable_return_sampling_mask": True,
        "server": {"host": "127.0.0.1", "port": 8000},
        "vllm": {"model": model, "revision": revision, "tokenizer_revision": revision,
                 "enable_return_routed_experts": True, "max_model_len": 512,
                 "reasoning_parser": None, "tool_call_parser": None,
                 "max_num_seqs": 1, "enforce_eager": True, "logprobs_mode": "processed_logprobs"},
    })
    log.info("Loading tokenizer %s at %s", model, revision)
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": "What is 6 + 1? Answer briefly."}],
                                           tokenize=False, add_generation_prompt=True)
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    log.info("Starting engine for %d prompt tokens with expert and sampling-mask capture enabled", len(ids))
    server = subprocess.Popen(
        [sys.executable, "-u", __file__, "--engine", config.model_dump_json()]
    )
    url = "http://127.0.0.1:8000"
    try:
        started = time.monotonic()
        for attempt in range(300):
            if attempt % 15 == 0:
                log.info("Waiting for engine readiness (%.0fs elapsed)", time.monotonic() - started)
            if server.poll() is not None:
                raise RuntimeError(f"engine exited with {server.returncode}")
            try:
                if requests.get(url + "/health", timeout=2).ok:
                    break
            except requests.ConnectionError:
                pass
            time.sleep(2)
        else:
            raise TimeoutError("engine did not become ready")
        params = {"max_tokens": 16, "temperature": 1.0, "top_k": 20, "seed": 1, "logprobs": 1,
                  "extra_args": {"prl_replay": True}}
        log.info("Engine ready. Submitting one generation request with %s", params)
        response = requests.post(url + "/inference/v1/generate",
                                 json={"model": model, "token_ids": ids, "sampling_params": params}, timeout=120)
        if not response.ok:
            raise RuntimeError(response.text[:2000])
        log.info("Generation returned HTTP %d. Decoding sampled logprobs and expert routes", response.status_code)
        choice = response.json()["choices"][0]
        tokens = choice["token_ids"]
        mask = choice["sampling_mask"]
        counts = unpack(mask["counts"])
        candidates = unpack(mask["ids"])
        k = params["top_k"]
        if counts.shape != (len(tokens),) or not np.all(counts == k):
            raise ValueError(f"Unexpected sampling-mask row sizes: {counts.tolist()}")
        if candidates.shape != (len(tokens) * k,) or not np.issubdtype(candidates.dtype, np.integer):
            raise ValueError(f"Unexpected sampling-mask IDs: {candidates.shape}, {candidates.dtype}")
        supports = candidates.reshape(len(tokens), k).tolist()
        for step, (token, support) in enumerate(zip(tokens, supports, strict=True)):
            if len(set(support)) != k or token not in support:
                raise ValueError(f"Invalid support at step {step}: sampled={token}, support={support}")
        log.info("Verified %d sampled tokens against their %d-ID supports", len(tokens), k)
        lp = unpack(choice["completion_logprobs"])
        routes = unpack(choice["routed_experts"])
        start = choice["routed_experts"]["start"]
        checks = {"tokens": len(tokens), "route_shape": list(routes.shape), "route_start": start,
                  "valid_logprobs": bool(lp.shape == (len(tokens),) and np.all(np.isfinite(lp) & (lp <= 0) & (lp > -9999))),
                  "aligned_rows": start == 0 and routes.shape[0] == len(ids) + len(tokens) - 1}
        result = dict(model=model, revision=revision, prime_commit=subprocess.check_output(
            ["git", "-C", "/opt/prime", "rev-parse", "HEAD"], text=True).strip(),
            prompt_ids=ids, sampling_support_ids=supports, sampling_params=params, token_ids=tokens, completion=tokenizer.decode(tokens),
            sampled_logprobs=lp.tolist(), probabilities=np.exp(lp.astype(float)).tolist(),
            routed_experts=choice["routed_experts"], checks=checks)
        log.info("Capture checks: %s", checks)
        Path("/tmp/freeboard-rollout.json").write_text(json.dumps(result))
    finally:
        log.info("Stopping inference engine")
        server.terminate()
        try:
            server.wait(15)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    if sys.argv[1] == "--engine":
        from prime_rl.configs.components.engine import EngineConfig
        from prime_rl.inference.server import setup_vllm_env

        config = EngineConfig.model_validate_json(sys.argv[2])
        setup_vllm_env(config)
        from prime_rl.inference.vllm.server import server

        server(config)
    else:
        main(*sys.argv[1:])

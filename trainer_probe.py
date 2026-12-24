"""Compare teacher-forced token scores and router decisions at fixed weights."""

import base64
import json
from pathlib import Path

import torch
import torch.distributed as dist
from huggingface_hub import snapshot_download
from prime_rl.configs.components.trainer.model import TrainerModelConfig
from prime_rl.trainer.model import forward, setup_model
from prime_rl.trainer.parallel_dims import get_parallel_dims


def run():
    record = json.loads(Path("/tmp/input.json").read_text())
    print(f"Loading {record['model']} at {record['revision']}", flush=True)
    snapshot = snapshot_download(
        record["model"],
        revision=record["revision"],
        allow_patterns=["*.json", "*.safetensors"],
    )
    config = TrainerModelConfig(
        name=snapshot,
        ep=1,
        attn="flash_attention_2",
        compile=None,
        ac=None,
        ac_offloading=None,
        fused_lm_head_token_chunk_size="disabled",
    )
    dims = get_parallel_dims(config)
    model = setup_model(config, dims).eval()
    prompt = record["prompt_ids"]
    tokens = record["token_ids"]
    x = torch.tensor([prompt + tokens[:-1]], device="cuda")
    positions = torch.arange(x.shape[1], device="cuda")[None]
    lengths = torch.tensor([x.shape[1]], dtype=torch.int32, device="cuda")
    payload = record["routed_experts"]
    routes = torch.frombuffer(
        bytearray(base64.b64decode(payload["data"])), dtype=torch.uint8
    )
    routes = routes.reshape(1, *payload["shape"]).to(device="cuda", dtype=torch.long)
    supports = record["sampling_support_ids"]
    if len(supports) != len(tokens) or any(
        len(set(s)) != 20 or len(s) != 20 for s in supports
    ):
        raise ValueError("Expected one 20-candidate set per generated token")
    support = torch.tensor(supports, device="cuda")
    slots = torch.tensor(
        [s.index(t) for s, t in zip(supports, tokens, strict=True)], device="cuda"
    )

    def score(saved_routes):
        seen = []

        def capture_router(module, inputs, output):
            seen.append(output[1].detach().clone())

        hooks = [
            layer.mlp.router.register_forward_hook(capture_router)
            for layer in model.model.layers
            if layer.moe_enabled
        ]
        try:
            with torch.no_grad():
                output = forward(
                    model, x, positions, seq_lens=lengths, routed_experts=saved_routes
                )
                logits = output["logits"][0, len(prompt) - 1 :].float()
                logps = (
                    logits.gather(1, support).log_softmax(-1).gather(1, slots[:, None])
                )
        finally:
            for hook in hooks:
                hook.remove()
        return logps.flatten().cpu(), torch.stack(seen, dim=1)

    print("Scoring with trainer-selected experts", flush=True)
    free, observed = score(None)
    print("Scoring with saved sampler routes", flush=True)
    replay, forced = score(routes)
    expected = routes[0, :, model.config.num_dense_layers :]
    if not torch.equal(forced, expected):
        raise ValueError("Forced trainer routes differ from the saved sampler routes")
    mismatched = (observed.sort(-1).values != expected.sort(-1).values).any(-1)
    different = mismatched.sum(-1).tolist()
    sampler = torch.tensor(record["sampled_logprobs"])
    rows = []
    summary = {
        "route_sets_changed": sum(different),
        "route_sets_checked": mismatched.numel(),
    }
    for name, scores in [("free", free), ("replay", replay)]:
        gap = (scores - sampler).abs()
        if not gap.isfinite().all():
            raise ValueError(f"Nonfinite scores in {name} pass")
        summary[name + "_mean_abs_logp_gap"] = gap.mean().item()
        summary[name + "_max_abs_logp_gap"] = gap.max().item()
    summary["forced_routes_match_exactly"] = True
    for i, token in enumerate(tokens):
        rows.append(
            dict(
                token_id=token,
                sampler_logp=sampler[i].item(),
                free_logp=free[i].item(),
                replay_logp=replay[i].item(),
                route_sets_changed=different[len(prompt) - 1 + i],
            )
        )
    result = dict(
        model=record["model"],
        revision=record["revision"],
        prime_commit=record["prime_commit"],
        input="trinity-nano-top20-rollout.json",
        summary=summary,
        tokens=rows,
        changed_layers_per_input=different,
        trainer_routes={
            "first_layer": model.config.num_dense_layers,
            "dtype": "uint8",
            "shape": list(observed.shape),
            "data": base64.b64encode(
                observed.to(torch.uint8).cpu().numpy().tobytes()
            ).decode("ascii"),
        },
    )
    Path("/tmp/result.json").write_text(json.dumps(result))
    print(summary, flush=True)


if __name__ == "__main__":
    torch.cuda.set_device(0)
    dist.init_process_group("nccl", device_id=torch.device("cuda:0"))
    try:
        run()
    finally:
        dist.destroy_process_group()

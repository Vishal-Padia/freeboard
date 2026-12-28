# freeboard

Independent investigation of asynchronous RL stability on mixture-of-experts (MoE) models using pinned [`prime-rl`](https://github.com/PrimeIntellect-ai/prime-rl) (`a38e628`).

Freeboard compares **IPO** against **IcePop** (with and without **exact score centering** and **router replay**) under controlled policy staleness on `arcee-ai/Trinity-Nano-Preview` (6B total / 1B active), measuring held-out math accuracy per GPU-dollar and early-warning diagnostics (`mismatch_kl_by_staleness`, masking rates, importance ratios, and centering norms).

## Layout

- `configs/trinity_base.toml` — Base native `prime-rl` 2×H200 single-node config (1 trainer GPU + 1 vLLM inference GPU, GRPO, truncated sampling with automatic support replay).
- `configs/data/` — Verifiable math taskset overlays (`gsm8k.toml`, `math.toml`).
- `configs/arms/` — Six pre-registered Gate 0 arm overlays (`A`–`F`: IcePop / centered IcePop / IPO × router replay off/on).
- `modal_app.py` — Unified Modal app (`freeboard-gate0`) running native `prime-rl` on the `capstan` profile.
- `scripts/run-modal` — Runs Modal commands with `MODAL_PROFILE=capstan` and tees output to `logs/`.

## Quickstart

```sh
uv sync --locked

# 1. Dry-run validate all 6 native prime-rl arm configs on CPU ($0 GPU)
scripts/run-modal modal_app.py::validate

# 2. Run difficulty pilot on 1xH100 (gsm8k and math500) to select a task with RL headroom
scripts/run-modal modal_app.py::pilot --limit 32 --group-size 4

# 3. Run native prime-rl on 2xH200 (1 trainer + 1 inference)
scripts/run-modal modal_app.py::rl --arm E_ipo_free --data gsm8k --max-steps 4 --run-name smoke-e
```

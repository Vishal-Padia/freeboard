# freeboard

Independent investigation of asynchronous RL stability on mixture-of-experts (MoE) models using pinned [`prime-rl`](https://github.com/PrimeIntellect-ai/prime-rl) (`a38e628`).

Freeboard compares **IPO** against **IcePop** (with and without **exact score centering** and **router replay**) under natural policy staleness on `arcee-ai/Trinity-Nano-Preview` (6B total / 1B active, revision `e2ef4a3b`) on `gsm8k` using 2×H200 (1 trainer GPU + 1 vLLM inference GPU).

> **Status:** Concluded after Gate 0. All configs, Modal harness code, and scalar run manifests are preserved here for reproducibility.

## Gate 0 Results (`gsm8k`, 32 GRPO steps, `batch_size=64`, `group_size=8`)

### 1. Calibrated regime (`lr = 5e-7`, `max_staleness = 32`)

| Arm | Recipe | Held-out `gsm8k` (`s0 → s8 → s16 → s24 → s32`) | Mean / Max KL | Bin `0` KL | Bin `4–7` KL | Mean Mask | Wall-clock / Cost |
|---|---|---|---:|---:|---:|---:|---:|
| **Arm D** | IcePop + Exact SC + Replay | `68.0 → 72.7 → 76.6 → 80.1 → 78.1%` | `0.0046 / 0.0200` | `0.00055` | `0.00425` | `0.093%` | `2570s` (~$7.13) |
| **Arm E** | IPO (`eps=0.3`), Free | `72.7 → 75.0 → 75.0 → 79.3 → 80.5%` | `0.0106 / 0.0304` | `0.00472` | `0.01213` | `0.242%` | `2342s` (~$6.49) |

- Router replay cut mismatch KL **8.6× at lag 0** and **2.3× overall**, at **+9.8% wall-clock cost**.
- Simpler IPO without replay matched/beat held-out `gsm8k` accuracy (**80.5%** vs. **78.1–80.1%**) at lower cost.

### 2. High-drift stress test (`lr = 1.5e-6`, `max_staleness = 64`)

| Arm | Recipe | Held-out `gsm8k` (`s0 → s8 → s16 → s24 → s32`) | Step-32 Trunc. | Mean / Max / End KL | Mean / Max Mask | End Entropy | Wall-clock / Cost |
|---|---|---|---:|---:|---:|---:|---:|
| **Arm A** | Uncentered IcePop, Free | `71.5 → 39.5 → 10.2 → 5.9 → 9.4%` | `0.0%` | `0.1097 / 0.2241 / 0.0343` | `2.26% / 5.25%` | `0.874` | `3101s` (~$8.60) |
| **Arm D** | IcePop + Exact SC + Replay | `71.1 → 49.2 → 48.1 → 48.8 → 18.8%` | `75.0%` | `0.0961 / 0.3299 / 0.3299` | `2.05% / 6.05%` | `0.327` | `2321s` (~$6.43) |
| **Arm E** | **IPO (`eps=0.3`), Free** | `73.4 → 66.0 → 57.8 → 56.6 → 48.1%` | `4.7%` | `0.0596 / 0.1889 / 0.0322` | `2.35% / 7.45%` | `0.375` | `2517s` (~$6.98) |

- Uncentered IcePop (Arm A) collapsed by step 16 (`10.2% → 5.9% → 9.4%`) and slowed down due to `solved_none` batch retries.
- Centered IcePop + router replay (Arm D) rescued Arm A through step 24 (`~48–49%`), but collapsed by step 32 (`18.8%`, 75% truncated, `KL = 0.330`).
- Simpler IPO without replay (Arm E) held **+29.3 pp above Arm D** at step 32 (`48.1%`, 4.7% truncated) with **38% lower mean KL** and **10× lower step-32 KL**, because its probability-shift mask (`|p - q| > 0.3`) rejected up to `7.45%` of large-shift tokens early.

## Layout

- `configs/trinity_base.toml` — Base native `prime-rl` 2×H200 single-node config (1 trainer GPU + 1 vLLM GPU, GRPO, truncated sampling with automatic support replay).
- `configs/data/` — Verifiable math taskset overlays (`gsm8k.toml`, `math.toml`).
- `configs/arms/` — Six Gate 0 arm overlays (`A`–`F`: IcePop / centered IcePop / IPO × router replay off/on).
- `modal_app.py` — Unified Modal app (`freeboard-gate0`) running native `prime-rl` on the `capstan` profile, with live `trainer.log` step streaming.
- `artifacts/runs/` — Scalar run manifests for all Gate 0 runs.
- `scripts/run-modal` — Runs Modal commands with `MODAL_PROFILE=capstan` and tees output to `logs/`.

## Reproduce

```sh
uv sync --locked

# 1. Dry-run validate all 6 native prime-rl arm configs on CPU ($0 GPU)
scripts/run-modal modal_app.py::validate

# 2. Run difficulty pilot on 1xH100
scripts/run-modal modal_app.py::pilot --limit 32 --group-size 4

# 3. Run native prime-rl on 2xH200 (1 trainer + 1 inference)
scripts/run-modal modal_app.py::rl --arm E_ipo_free --data gsm8k --max-steps 32 --run-name gate0-32-e-ipo-free
```

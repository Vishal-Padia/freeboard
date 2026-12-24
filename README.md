# freeboard

In asynchronous reinforcement learning, the policy can change while a model is still generating a response. By the time the trainer uses that response, it may be learning from decisions an older policy made.

Freeboard studies how this lag affects training in mixture-of-experts models. We compare IPO and IcePop and test whether reusing the original expert choices during training helps. The goal is to find which approach improves accuracy most per GPU-dollar and which signals warn of instability.

## Run the CPU replay check on Modal

With the `capstan` Modal profile configured, run these commands from the repository root. The first creates the local `.venv` and installs the locked dependencies. The second runs the two-token replay fixture on a remote CPU.

```sh
uv sync --locked
scripts/run-modal modal_replay.py::check_replay
```

To check a pretrained model, run:

```sh
scripts/run-modal modal_replay.py::check_model_replay
```

This CPU check samples up to 16 tokens from SmolLM2-135M-Instruct, then scores the saved sequence in one pass using the same weights and recorded top-20 token sets. It prints each sampled token’s two log-probabilities and fails if any absolute difference exceeds `1e-4`.

For a pinned Trinity-Nano-Preview rollout on one H100, run `scripts/run-modal trinity_rollout.py`. The capture includes the 20 candidate token IDs for every generation step and is written to `artifacts/trinity-nano-top20-rollout.json`. Each invocation of `scripts/run-modal` streams stdout and stderr to a unique file under the gitignored `logs/` directory.

## Compare trainer-selected and replayed expert routes

Run `scripts/run-modal trainer_replay.py` to rescore the [saved Trinity rollout](artifacts/trinity-nano-top20-rollout.json) on one H100. The trainer loads the same checkpoint for both passes and normalizes each sampled token’s probability over its original 20 candidates.

The [result](artifacts/trinity-trainer-replay.json) contains one row per generated token and the trainer-selected expert IDs. Route counts compare unordered sets of eight experts across 34 input positions and 54 routed layers. The first 19 input positions are the prompt. Its last position predicts the first generated token.

On this 16-token rollout, replay reduced the mean absolute difference from the sampler’s log-probabilities from 0.04315 to 0.02030. This measures fixed-weight scoring agreement on one prompt. Training stability requires runs with actual policy updates.

"""Check filtered token replay against a two-step policy with known probabilities."""

import math
import random
from dataclasses import dataclass


# Each row gives the next-token probabilities for the preceding token.
POLICY = {
    "=": {"7": 0.10, "8": 0.30, "?": 0.60},
    "7": {".": 0.60, "!": 0.20, "?": 0.20},
    "8": {".": 0.20, "!": 0.60, "?": 0.20},
}


@dataclass(frozen=True)
class Draw:
    token: str
    support: tuple[str, ...]
    logprob: float


def generate(rng):
    prefix = "="
    draws = []
    for _ in range(2):
        row = POLICY[prefix[-1]]
        support = tuple(token for token in row if token != "?")
        weights = [row[token] for token in support]
        token = rng.choices(support, weights=weights)[0]
        draws.append(Draw(token, support, math.log(row[token] / sum(weights))))
        prefix += token
    return draws


def main():
    draws = generate(random.Random(1))
    prefix = "="
    for draw in draws:
        row = POLICY[prefix[-1]]
        raw = row[draw.token]
        replay = raw / sum(row[token] for token in draw.support)
        sampled = math.exp(draw.logprob)
        print(f"{prefix!r} -> {draw.token!r}  sampled={sampled:.3f}  "
              f"replayed={replay:.3f}  unfiltered={raw:.3f}")
        if not math.isclose(replay, sampled):
            raise ValueError(f"Replay disagrees at prefix {prefix!r}")
        prefix += draw.token


if __name__ == "__main__":
    main()

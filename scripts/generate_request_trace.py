#!/usr/bin/env python3
"""Generate a BurstGPT-like request trace fixture for Hummingbird experiments.

Schema per JSONL row:
  request_id: stable string id
  arrival_us: request arrival time from trace start
  priority: "high" or "low"
  input_tokens/output_tokens: synthetic model workload size
  slo_us: high-priority latency target; 0 for low-priority background jobs

Data flow: deterministic RNG parameters -> JSONL request trace consumed by workload runners.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def positive_lognormal(rng: random.Random, mu: float, sigma: float, lo: int, hi: int) -> int:
    value = int(rng.lognormvariate(mu, sigma))
    return max(lo, min(hi, value))


def generate(count: int, seed: int, hp_ratio: float) -> list[dict]:
    rng = random.Random(seed)
    now_us = 0
    rows: list[dict] = []
    for i in range(count):
        # Bursty arrivals: many short gaps, occasional large idle bubbles.
        if rng.random() < 0.12:
            gap_us = rng.randint(50_000, 500_000)
        else:
            gap_us = rng.randint(200, 8_000)
        now_us += gap_us

        priority = "high" if rng.random() < hp_ratio else "low"
        input_tokens = positive_lognormal(rng, 4.2, 0.55, 8, 2048)
        output_tokens = positive_lognormal(rng, 3.6, 0.50, 4, 512)
        slo_us = 25_000 + output_tokens * 350 if priority == "high" else 0
        rows.append(
            {
                "request_id": f"req-{i + 1:06d}",
                "arrival_us": now_us,
                "priority": priority,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "slo_us": slo_us,
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260507)
    parser.add_argument("--hp-ratio", type=float, default=0.7)
    args = parser.parse_args()

    rows = generate(args.count, args.seed, args.hp_ratio)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

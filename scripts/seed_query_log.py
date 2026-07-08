#!/usr/bin/env python3
"""Seed the query_log table by answering a sample of golden questions.

Used to populate the /admin dashboard with realistic data for a demo.
"""

from __future__ import annotations

import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from uae_copilot.agent.graph import answer_question, build_default_deps  # noqa: E402

GOLDEN = os.path.join(os.path.dirname(__file__), "..", "eval", "golden_set.jsonl")


def main(n: int = 24) -> None:
    deps = build_default_deps()
    rows = [json.loads(line) for line in open(GOLDEN, encoding="utf-8")]
    random.seed(7)
    sample = random.sample(rows, min(n, len(rows)))
    for g in sample:
        answer_question(g["question"], deps=deps, persist=True)
    print(f"Seeded {len(sample)} queries into query_log.")


if __name__ == "__main__":
    main()

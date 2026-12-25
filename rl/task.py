"""FR-701/FR-703 synthetic verifiable-reward task (deterministic, pure stdlib).

Task: "Compute {a} + {b}. Reply with the integer only." with a, b drawn from a
fixed variant range.  Reward = 1.0 if the LAST integer in the completion equals
a + b, else 0.0 (the base model echoes the expression, e.g. " 14 + 86 = 100",
so the first integer is the echoed operand a -- the last integer is the answer).
"""

from __future__ import annotations

import random
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from rl import EVAL_N, PRIMARY_TASK, PROMPT_TEMPLATE, SEED, TASK_RANGES, TRAIN_N

_INT_RE = re.compile(r"-?\d+")


def make_prompts(
    n: int,
    seed: int,
    variant: str,
    exclude: Optional[Set[Tuple[int, int]]] = None,
) -> List[Dict[str, object]]:
    """Deterministic (a, b) prompt set: unique pairs, random.Random(seed)."""
    if variant not in TASK_RANGES:
        raise ValueError("unknown task variant: %r" % (variant,))
    lo, hi = TASK_RANGES[variant]
    rng = random.Random(seed)
    seen: Set[Tuple[int, int]] = set(exclude or ())
    prompts: List[Dict[str, object]] = []
    while len(prompts) < n:
        a = rng.randint(lo, hi)
        b = rng.randint(lo, hi)
        pair = (a, b)
        if pair in seen:
            continue
        seen.add(pair)
        prompts.append({
            "prompt_id": "p%03d" % len(prompts),
            "prompt": PROMPT_TEMPLATE.format(a=a, b=b),
            "a": a,
            "b": b,
            "answer": a + b,
        })
    return prompts


def train_prompts(
    variant: str = PRIMARY_TASK,
    n: int = TRAIN_N,
    seed: int = SEED,
) -> List[Dict[str, object]]:
    return make_prompts(n, seed, variant)


def eval_prompts(
    variant: str = PRIMARY_TASK,
    n: int = EVAL_N,
    seed: int = SEED,
    train: Optional[Sequence[Dict[str, object]]] = None,
) -> List[Dict[str, object]]:
    """Fixed eval set (seed+1000), disjoint from train pairs when given."""
    exclude: Optional[Set[Tuple[int, int]]] = None
    if train is not None:
        exclude = set((int(p["a"]), int(p["b"])) for p in train)
    return make_prompts(n, seed + 1000, variant, exclude=exclude)


def parse_answer(completion: str) -> Tuple[Optional[int], bool]:
    """Answer extraction rule: LAST integer in the completion."""
    ms = _INT_RE.findall(completion or "")
    if not ms:
        return None, False
    return int(ms[-1]), True


def reward(completion: str, answer: int) -> Dict[str, object]:
    """Verifiable reward: 1.0 iff parsed last integer == answer, else 0.0."""
    parsed, parse_ok = parse_answer(completion)
    return {
        "reward": 1.0 if (parse_ok and parsed == answer) else 0.0,
        "parsed": parsed,
        "parse_ok": parse_ok,
    }

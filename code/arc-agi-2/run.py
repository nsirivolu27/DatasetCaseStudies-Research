"""Small deterministic program search for labeled ARC tasks. Standard library only."""

import argparse
import json
from fractions import Fraction
from pathlib import Path
from random import Random


def grid(rows):
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Expected a nonempty rectangular grid")
    if any(type(c) is not int or not 0 <= c <= 9 for row in rows for c in row):
        raise ValueError("Expected ARC colors 0 through 9")
    return tuple(map(tuple, rows))


def rotate(g):
    return tuple(zip(*g[::-1]))


def crop(g):
    cells = [(i, j) for i, row in enumerate(g) for j, c in enumerate(row) if c]
    if not cells:
        return g
    rows, cols = zip(*cells)
    return tuple(row[min(cols) : max(cols) + 1] for row in g[min(rows) : max(rows) + 1])


def programs(demos):
    # Simpler hypotheses come first. Every color mapping is learned from examples only.
    for name, transform in [
        ("identity", lambda g: g),
        ("flip rows", lambda g: g[::-1]),
        ("flip columns", lambda g: tuple(r[::-1] for r in g)),
        ("rotate 90", rotate),
        ("rotate 180", lambda g: rotate(rotate(g))),
        ("rotate 270", lambda g: rotate(rotate(rotate(g)))),
        ("transpose", lambda g: tuple(zip(*g))),
        ("anti-transpose", lambda g: rotate(rotate(tuple(zip(*g))))),
        ("crop", crop),
    ]:
        yield name, transform
        pairs = [(transform(x), y) for x, y in demos]
        if any(len(a) != len(b) or len(a[0]) != len(b[0]) for a, b in pairs):
            continue
        mapping = {u: v for a, b in pairs for r, s in zip(a, b) for u, v in zip(r, s)}
        if any(u != v for u, v in mapping.items()):

            def recolor(g, op=transform, colors=mapping):
                return tuple(tuple(colors.get(c, c) for c in row) for row in op(g))

            yield name + " + recolor", recolor


def solve(demos, inputs, budget):
    """Only the evaluator sees target outputs. Keep every consistent candidate for diagnostics."""
    if not demos or not inputs or budget < 1:
        raise ValueError("Need demonstrations, queries and a positive budget")
    pools = [{} for _ in inputs]
    tried = 0
    for name, fn in programs(demos):
        if tried == budget:
            break
        tried += 1
        if all(fn(x) == y for x, y in demos):
            for x, pool in zip(inputs, pools):
                pool.setdefault(fn(x), name)
    return tried, pools


def evaluate(task, budget):
    demos = [(grid(p["input"]), grid(p["output"])) for p in task["train"]]
    inputs = [grid(p["input"]) for p in task["test"]]
    tried, pools = solve(demos, inputs, budget)
    first = either = oracle = 0
    for pair, pool in zip(task["test"], pools):
        target = grid(pair["output"])
        choices = list(pool)[
            :2
        ]  # No guess earns zero. Duplicating a guess cannot improve it.
        first += target in choices[:1]
        either += target in choices
        oracle += target in pool
    return len(inputs), first, either, oracle, tried


def summarize(rows):
    n, first, either, oracle, cost = map(sum, zip(*rows))
    rng = Random(42)
    # Sample entire tasks so that related queries always stay together.
    deltas = []
    for _ in range(1000):
        sample = rng.choices(rows, k=len(rows))
        deltas.append(
            Fraction(sum(r[2] - r[1] for r in sample), sum(r[0] for r in sample))
        )
    deltas.sort()
    return {
        "tasks": len(rows),
        "queries": n,
        "first_correct": first,
        "either_correct": either,
        "rescued": either - first,
        "S1": str(Fraction(first, n)),
        "S2": str(Fraction(either, n)),
        "gain": str(Fraction(either - first, n)),
        "gain_bootstrap_95_nearest_rank": [str(deltas[24]), str(deltas[974])],
        "all_queries_correct": sum(r[0] == r[2] for r in rows),
        "correct_below_top_two": oracle - either,
        "absent_from_pool": n - oracle,
        "programs_checked": cost,
        "mean_programs_per_task": str(Fraction(cost, len(rows))),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tasks", type=Path, default=Path(__file__).with_name("examples")
    )
    parser.add_argument("--budget", type=int, default=18)
    args = parser.parse_args()
    files = sorted(args.tasks.glob("*.json"))
    if not files:
        parser.error("Provide a directory of labeled task JSON files")
    rows = [
        evaluate(json.loads(f.read_text(encoding="utf-8")), args.budget) for f in files
    ]
    print(json.dumps(dict(budget=args.budget, **summarize(rows)), indent=2))

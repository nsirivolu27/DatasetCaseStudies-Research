# Learning Rules from Examples

[Paper](../../papers/arc-agi-2-research.pdf) · [Example results](../../results/arc-agi-2/demo.json) · [Public training results](../../results/arc-agi-2/training.json)

The paper reviews published reasoning systems. This companion adds a small, deterministic solver to illustrate its evaluation method. It runs locally with Python 3.12 or later and the standard library. Run all commands from the repository root.

```sh
python code/arc-agi-2/run.py
python code/arc-agi-2/run.py --budget 1
```

In the [ambiguous example](examples/ambiguity.json), swapping colors and reversing the columns both fit the demonstration. The two rules disagree on longer rows. Across both bundled examples, the first attempt solves **1 of 3 queries** and the second recovers the other two.

## Run on public tasks

Use the [ARC Prize training data](https://github.com/arcprize/ARC-AGI-2/tree/f3283f727488ad98fe575ea6a5ac981e4a188e49/data/training) at the revision used for the local run.

```sh
git clone https://github.com/arcprize/ARC-AGI-2.git artifacts/arc-public
git -C artifacts/arc-public checkout f3283f727488ad98fe575ea6a5ac981e4a188e49
python code/arc-agi-2/run.py --tasks artifacts/arc-public/data/training
```

**12 of 1,076 queries** were solved across 1,000 public training tasks. No second attempt rescued a miss. For the other 1,064 queries, none of the consistent programs produced the target. Expanding the set of rules is the first improvement to test. These counts describe this local baseline only. The paper’s historical leaderboard results belong to the cited teams.

## How the code maps to the paper

| Section | [Implementation](run.py) |
|---|---|
| 2 · Exact match | `grid` and `evaluate` check dimensions and every cell for each test output. |
| 3 · Prior work | The paper compares published systems. This solver uses no pretrained model. |
| 4 · Rule search | `programs` enumerates geometric transforms, cropping and optional color maps. `solve` requires a match on every demonstration and keeps the first two distinct grids in enumeration order. Missing guesses score zero. |
| 5 · Comparison | `summarize` computes first and either-attempt success, rescued queries and average programs checked per task. The 95% interval for the gain uses 1,000 whole-task bootstrap samples with seed 42. |
| 6 · Errors | Separate counts show answers ranked below the first two and answers missing from the candidate pool. |

Use one labeled JSON file per task, each with `train` and `test` pairs. The solver receives only demonstration pairs and query inputs. The evaluator reads the query answers separately. The program budget counts candidate rules, including rejected ones. Run `python code/check.py` for the offline checks.

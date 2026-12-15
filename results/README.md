# Results

One JSON record per line. `SUMMARY.md` collects the main figures (`python experiments/summarize.py`). Times are wall
clock seconds on one computer (Intel Core i9-13900, 32 GB, 64-bit Windows, Gurobi 13.0).

| File | Contents | Produced by |
|---|---|---|
| `fixing_repair_two_types.jsonl` | fixing and repair, two types, 5 standard cases x 4 cities | `run_fixing_repair.py --types 2` |
| `fixing_repair_two_types_highs.jsonl` | the same with HiGHS for the small LPs | `run_fixing_repair.py --types 2 --backend highs` |
| `fixing_repair_three_types.jsonl` | fixing and repair, three types | `run_fixing_repair.py --types 3` |
| `fixing_repair_two_types_fresh.jsonl`, `fixing_repair_three_types_fresh.jsonl` | fresh label seeds | `run_fixing_repair.py --label-seeds ...` |
| `structured.jsonl` | twelve structured two-type labelings x 4 cities | `run_labelings.py --source structured` |
| `realistic.jsonl` | four realistic three-type labelings x 4 cities | `run_labelings.py --source realistic` |
| `lp_rounding.jsonl` | LP bound, LP rounding and local search, two types | `run_lp_rounding.py` |
| `mip.jsonl` | the integer program solved directly, 1 hour limit | `run_mip.py` |
| `priority_rule.jsonl` | the priority rule (no LP) and the fleet without types | `run_priority_rule.py` |
| `wright.jsonl`, `wright_long.jsonl` | the heuristics of Wright (1989), 180 s and 1800 s | `run_wright.py` |
| `scaling.jsonl` | route subsets of 1,000 trips to the full day | `run_scaling.py` |
| `settle.jsonl` | the instances that the certificate of fixing and repair left open, settled exactly | `settle.py` |
| `worst_case.jsonl` | checks of the worst-case instances | `check_worst_case.py` |
| `worst_case_opt.jsonl` | the optimal fleet of I_{2,3} by an integer program | `check_worst_case.py --parts I23 --opt-large --solver gurobi` |
| `certificates/` | full solutions: labels, type of every trip, fleet, and the integer price certificate | `--save-dir` of the scripts |

Fields used throughout: `cost` and `lower` are the fleet and the lower bound reported by the solver; `check_cost`,
`check_lower` and `verified_optimal` come from the independent check (`fleetsize/check.py`); `t_solve` is the solver's
running time. Cases 1 to 5 are the standard labelings: by route 25%/25% (label seeds 1 and 2), by route 40%/40%, by
trip 25%/25%, by trip 10%/10%.

A certificate file has `labels` (allowed types of every trip as a bitmask: 1 = A, 2 = B, 4 = C), `assignment` (the type
of every trip: 0, 1, 2), `cost`, `lower`, and `dual` with integer trip prices `weights` and a `scale`: no vehicle path
through trips that allow one type collects more than `scale`, so the fleet is at least `sum(weights) / scale`. The
files of `settle.py` have no prices; their bound comes from the LP or an integer program. `experiments/verify_certificates.py`
re-checks every file.

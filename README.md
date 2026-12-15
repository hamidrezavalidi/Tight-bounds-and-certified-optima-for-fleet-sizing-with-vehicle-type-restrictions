# Tight bounds and certified optima for fleet sizing with vehicle-type restrictions

A bus timetable has to be covered by vehicles, and every trip may be served only by some of the vehicle types (size,
depot, fuel, ...). How many vehicles are needed? This repository contains the code, the data and the results of a
study of that question:

- **fixing and repair**, a matching-based solver for two and three vehicle types that returns a schedule together with
  an integer price certificate proving a lower bound on the fleet;
- an **independent checker** that recomputes every fleet by maximum flow and verifies every certificate;
- the **baselines**: the LP relaxation of the time-space network model with rounding, the integer program solved
  directly, the priority rule, and the heuristics of Wright (1989), "Applying stochastic algorithms to a locomotive
  scheduling problem", *Journal of the Operational Research Society* 40(2), 187-192;
- an **exact settling procedure** for the instances that the certificate leaves open;
- the **worst-case instances** on which the LP relaxation is off by a factor approaching 3/2 (two types) and 2 (three
  types), with a computational check;
- full-day bus timetables of Brisbane, Helsinki, Melbourne and Montreal (18,125 to 23,665 trips), and all results.

## Layout

```
data/trips/          one weekday of bus trips per city (gzipped CSV) and how they were extracted, see data/README.md
fleetsize/           the Python package
  timetable.py       trip tables and route subsets
  labels.py          type restrictions: standard, structured and realistic labelings
  instances.py       an instance = trips of a city + one labeling
  network.py         time-space network, fleets by maximum flow, the multi-type model, LP and integer programs
  check.py           independent check of schedules and price certificates
  solver/            fixing and repair (two_types.py, three_types.py) with native routines
  native/            C++ sources of the native routines (built by build.cmd or build.sh)
  wright.py          bindings of the native heuristics of Wright (1989)
  worst_case.py      the worst-case instances
experiments/         one script per experiment (run with --help for all options)
results/             result files, certificates and SUMMARY.md, see results/README.md
```

## Setup

1. Python 3.10 or later with NumPy, SciPy and HiGHS:

   ```
   pip install -r requirements.txt
   ```

2. Build the native libraries. On Windows, from a command prompt in the repository folder (needs Visual Studio or the
   Build Tools for Visual Studio with "Desktop development with C++"):

   ```
   build.cmd
   ```

   On Linux or macOS (needs a C++17 compiler):

   ```
   sh build.sh
   ```

3. Optional: [Gurobi](https://www.gurobi.com) with a license (`pip install gurobipy`). The three-type solver needs
   it; everything else also runs with HiGHS (`--backend highs` or `--solver highs`).

## Quick start

These commands run in a few minutes and need no Gurobi:

```
python experiments/run_fixing_repair.py --cities montreal --types 2 --backend highs --max-trips 2000 --out runs/try.jsonl
python experiments/settle.py --city brisbane --types 2 --max-trips 1000 --solver highs --out runs/try_settle.jsonl
python experiments/verify_certificates.py --match montreal_k2
python experiments/summarize.py
```

Their output goes to `runs/`, which git ignores. The first solves two type restrictions on a 2,000-trip part of the Montreal timetable and checks the results; the second
settles the one instance of the study on which the rounded LP value is below the optimal fleet (88 against 89); the
third re-checks five saved full-day certificates; the last prints the summary tables of `results/`.

The solver can also be called directly:

```python
from fleetsize.timetable import load_trips
from fleetsize.labels import standard
from fleetsize.solver import Graph, solve_two

trips, day = load_trips('montreal')
labels = standard(trips, 2, 'trip', 0.25, 0.25, seed=1)   # 1 = type A only, 2 = type B only, 3 = either
result = solve_two(Graph(trips), labels.astype('int32'), backend='highs')
print(result['cost'], result['lower'])                    # fleet and certified lower bound
```

## Reproducing the experiments

All scripts skip runs that are already in their output file, so an interrupted batch can be restarted. Run times are
those of the recorded results (Intel Core i9-13900, 32 GB, Windows, Gurobi 13.0).

| Experiment | Command | Output | Run time |
|---|---|---|---|
| Fixing and repair, two types | `python experiments/run_fixing_repair.py --types 2 --out results/fixing_repair_two_types.jsonl --save-dir results/certificates` | `fixing_repair_two_types.jsonl` | seconds per instance |
| The same with HiGHS | `python experiments/run_fixing_repair.py --types 2 --backend highs --out results/fixing_repair_two_types_highs.jsonl` | `fixing_repair_two_types_highs.jsonl` | seconds per instance |
| Fixing and repair, three types | `python experiments/run_fixing_repair.py --types 3 --out results/fixing_repair_three_types.jsonl --save-dir results/certificates` | `fixing_repair_three_types.jsonl` | up to 6 minutes per instance |
| Fresh label seeds | `python experiments/run_fixing_repair.py --types 2 --cases 1 3 4 5 --label-seeds 101 102 103 --out results/fixing_repair_two_types_fresh.jsonl` and `--types 3 --label-seeds 101 102 --out results/fixing_repair_three_types_fresh.jsonl` | `fixing_repair_*_fresh.jsonl` | minutes |
| Structured labelings | `python experiments/run_labelings.py --source structured` | `structured.jsonl` | minutes |
| Realistic labelings | `python experiments/run_labelings.py --source realistic --save-dir results/certificates` | `realistic.jsonl` | minutes |
| Settling the open instances | the commands at the top of `experiments/settle.py` | `settle.jsonl` | up to an hour each |
| LP rounding | `python experiments/run_lp_rounding.py --solver gurobi` | `lp_rounding.jsonl` | 5 to 110 minutes per instance |
| Integer program, 1 hour | `python experiments/run_mip.py --solver gurobi --time-limit 3600` | `mip.jsonl` | about 20 hours |
| Priority rule | `python experiments/run_priority_rule.py` | `priority_rule.jsonl` | seconds |
| Wright (1989) | `python experiments/run_wright.py` and `python experiments/run_wright.py --realistic` | `wright.jsonl` | about 6 minutes per instance |
| Wright, long annealing | `python experiments/run_wright.py --types 2 --cases 4 --algos a --seconds 1800 --out results/wright_long.jsonl` | `wright_long.jsonl` | 2 hours |
| Scaling | `python experiments/run_scaling.py --lp-cities brisbane` | `scaling.jsonl` | about an hour |
| Worst-case instances | `python experiments/check_worst_case.py` | `worst_case.jsonl` | about 10 minutes |
| Optimal fleet of I_{2,3} | `python experiments/check_worst_case.py --parts I23 --opt-large --solver gurobi --out results/worst_case_opt.jsonl` | `worst_case_opt.jsonl` | unknown; needs plenty of memory |
| Re-check all certificates | `python experiments/verify_certificates.py` | printed | about 10 minutes |
| Summary tables | `python experiments/summarize.py` | `SUMMARY.md` | seconds |

To rerun an experiment from scratch, write to a new output file (`--out`) or delete the old one.

## How the pieces fit

**Instances.** Trip j can follow trip i on one vehicle if the vehicle, after a 3-minute layover, can drive from the last
stop of i to the first stop of j (great-circle distance at 25 km/h) before j departs. Type restrictions are generated
from the trips with fixed seeds (`fleetsize/labels.py`): five standard random cases, twelve structured two-type
labelings tied to time, geography, trip length and route, and four realistic three-type labelings (an operator's
profile of one, two and three allowed types, vehicle-size windows, and depots).

**Fixing and repair** (`fleetsize/solver`). A maximum matching over links between trips that share an allowed type
gives a lower bound (the pair bound) and a start; trips are then fixed to a type one at a time in departure order, and
the matchings are repaired by augmenting paths after every choice; a local search, a price refinement and a
cut-guided repair follow. The result is a schedule and integer trip prices that prove a lower bound: no vehicle path
through trips that allow one type collects more than the scale of the prices.

**Independent check** (`fleetsize/check.py`). Every reported schedule and bound is checked on a time-space network built
separately from the solver's graph: allowed types, the fleet of every type by maximum flow, and the price certificate by
longest paths for every type.

**Settling** (`experiments/settle.py`). For an instance where the certificate stops one vehicle short, the LP of the
time-space network model with one budget per type, an enumeration of the integer budget splits it allows, and integer
programs with a cutoff decide whether the schedule or the bound is off.

## License

The code is released under the MIT License (see `LICENSE`). The trip tables in `data/trips` are adapted from the
transit agencies' feeds and remain under the Creative Commons Attribution 4.0 license; see `data/README.md` for the
required attribution.

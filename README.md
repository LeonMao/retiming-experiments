# Multi-robot retiming experiments

This repository contains the experimental implementation for *Sign-Dependent Supports for Joint Retiming of Multi-Robot Plans with Fixed Routes and Passage Orders*. The fixed-domain benchmark compares the full temporal model, sign-aware bound propagation (B-sign), direct support reduction (ULB), and a two-stage method with a minimum-cut stopping test. The NetworkSimplex comparison uses the first three methods.

## Run a fixed-domain experiment

The native programs use Windows timing APIs and 128-bit integers. The reported build used MinGW-w64 GCC 8.1.0, CMake 3.31.6, HiGHS 1.12.0, Boost 1.85.0 and nlohmann/json headers. Use a 64-bit Release build. Put CMake and MinGW on PATH. In PowerShell, set `$highs` to the HiGHS installation directory built with the same compiler, `$boost` to the directory containing `boost/`, and `$json` to the directory containing `nlohmann/`. An ASCII checkout path works with older MinGW toolchains.

```powershell
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$highs" "-DBOOST_HEADERS=$boost" "-DJSON_HEADERS=$json"
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
python scripts/run_domain.py build/native_retiming.exe
```

The last command generates one robot with a feasible goal arrival at step 3. It checks that all four methods advance the arrival to step 1 and return a cost of 1. The example uses only Python's standard library. With your own input, run `python scripts/run_domain.py build/native_retiming.exe --input domains.jsonl`. Select `--mode benchmark` for the two warmups and 24 balanced measurement blocks. The program writes JSON Lines to standard output.

Each input line is one object. The generated example in `scripts/run_domain.py` gives a complete record. Visit identifiers are zero-based and flattened in robot/route order.

| Fields | Meaning |
| --- | --- |
| `id`, `x`, `lo`, `hi`, `A` | Domain label, reference visit times, lower and upper time windows, and adjustable visit IDs |
| `cells`, `routes`, `orders` | Grid coordinates, each robot's sequence of cell IDs, and the ordered visit IDs at each cell |
| `c`, `offset`, `weights` | Integral affine cost vector and constant, and positive per-robot weights for independent sum-of-loss validation |
| `extra`, `old_rows`, `delayed` | Additional hard constraints, original temporal rows for validation, and the delayed robot's initial visit ID (`-1` when absent). A row `[u,v,w]` means that visit v follows visit u by at least w steps. |

For the matched flow comparison, build LEMON 1.3.1 with the same compiler. Set `$lemonHeaders` to the include root containing both `lemon/network_simplex.h` and the generated `lemon/config.h`, and `$lemonLibrary` to the compiled static library.

```powershell
cmake -S . -B build -DRETIMING_WITH_LEMON=ON "-DLEMON_INCLUDE=$lemonHeaders" "-DLEMON_LIBRARY=$lemonLibrary"
cmake --build build --target retiming_lemon --parallel 4
python scripts/run_domain.py build/retiming_lemon.exe
```

## Prepare a domain from a plan

The candidate ranker, local repair, and physical checks are in `scripts/repair/`. They operate on a Moving AI grid map and a feasible LaCAM trace including the solution frames. For the repair path, use Python 3.9 and the numerical dependencies in `requirements.txt`. The original numerical environment used Python 3.9.23.

```powershell
py -3.9 -m pip install -r requirements.txt
cmake -S . -B build -DRETIMING_WITH_REPAIR=ON
cmake --build build --parallel 4
cmake --install build --prefix output/independent48_source
```

Supply the CBC C-interface library `cbc-c-windows-x86-64.dll` and its runtime DLLs in `output/independent48_source/tmp/order_milp_v1/deps/mip/libraries/win64/`. The install step places the three compiled experiment DLLs and the temporal adapter in their expected directories.

```powershell
py -3.9 scripts/prepare_domains.py example.map trace.txt domains.jsonl
python scripts/run_domain.py build/native_retiming.exe --input domains.jsonl
```

The first command reports the repair status. A feasible first repair produces two records, one for three hops and one for the full suffix. An event-free trace or infeasible first candidate produces the corresponding status and no domains file.

## Experiments in the manuscript

| Experiment | Source entry points | Additional inputs |
| --- | --- | --- |
| Small-graph enumeration and clipping | `src/certificates.py`, function `check_small_graphs(records, projections)` | Model records and saved projection records |
| Formal first repairs, domains and objectives | `scripts/native_retiming_v1/formal_inputs.py`, `formal_generate.py`, `formal_repair.py`, `formal_measure.py`, `formal_objectives.py` in the same directory | Cohort manifests, maps, scenarios and upstream planner or frozen traces |
| Online candidate search and timings | `scripts/native_retiming_v1/followups/topk_events.py`, `measure_plain_topk.py`, CMake target `retiming_online` | Prepared plans, reference repairs, the subset manifest and the online DLL |
| Fixed-domain timing and flow comparison | `scripts/native_retiming_v1/followups/measure_plain_fixed.py` and `lemon/measure_lemon.py` in that directory | Canonical input records, accepted quality records and experimental batch definitions |
| Reference certificate, radius, presolve and movement | `src/run_reference_study.py`, `run_presolve_study.py`, `study_support_tightness.py` | Frozen fixed-domain inputs and comparison records |
| Historical suites, ablations and objective verification | `src/run_retiming_scaling.py`, `run_retiming_ablations.py`, `run_suite_timings.py`, `compare_retiming_solvers.py`, `replay_frozen.py` | The corresponding historical inputs and records |

The cohort drivers expect separately supplied files under `experiments/protocols/`, `experiments/results/`, `data/` and `output/`, relative to this checkout. Run replays in a disposable working copy. The formal planning path uses the original LaCAM planner, CBC runtime, and restoration manifest. `src/restore_independent_driver.py` supports the original upstream archive. The two quick-start paths above use generated or caller-supplied inputs. Archived observations, paper sources, binaries and third-party packages are excluded from this source distribution.

## Release status

Local review copy. The authors will select a distribution license before public release.

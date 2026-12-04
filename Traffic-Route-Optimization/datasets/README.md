# Dataset sources

This folder keeps source data separate from derived tables. The routing benchmarks
are independent test problems; their coordinates are not geographic road locations.

## CVRP / OR-Library

- `cvrp/benchmark_instances/vrpnc1.txt` through `vrpnc14.txt` are the 14 OR-Library
  single-period vehicle-routing test problems. The source format stores the customer
  count, vehicle capacity, route-time limit, drop time, depot coordinates, and each
  customer's coordinates and demand.
- `cvrp/benchmark_instances/X-n101-k25.vrp` and `.sol` were already present and are
  retained as a CVRPLIB-format instance and reference solution.
- Source: [OR-Library VRP instances](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/vrpinfo.html)
  and [CVRPLIB](https://vrp.atd-lab.inf.puc-rio.br/index.php/en/).
- Compare the five route optimizers on these OR-Library instances with
  `python -m evaluation.vrpnc_algorithm_comparison`. The parser normalizes the
  header's customer count, capacity, maximum route duration, and drop time; normalized
  CSVs go to `cvrp/processed/`. By default all 14 instances run with 500 candidate
  evaluations per optimizer and three deterministic seeds. Since VRPNC does not
  provide a fixed fleet size, the comparison minimizes route count first and distance
  second, while enforcing each route's capacity and duration (including return to
  depot). Detailed and summary results are saved under `evaluation/`.

## Solomon VRPTW

- `solomon/vrptw_instances/` contains the 56 standard 100-customer Solomon instances
  across the C, R, and RC families, including both 100- and 200-series files.
- The files were downloaded from the
  [iRB-Lab mirror](https://github.com/iRB-Lab/py-ga-VRPTW/tree/a853ce2a5bce7ca04a33e8d8293b3ebab913e725/data/text).
  The mirror's license is retained as `solomon/vrptw_instances/SOURCE_MIRROR_LICENSE.txt`.
  The original benchmark reference is the
  [SINTEF Solomon benchmark page](https://www.sintef.no/projectweb/top/vrptw/solomon-benchmark/).

## Road network and intersections

- `road_network/road_data/hyderabad_hitechcity_roads.osm` is the raw OpenStreetMap
  extract for longitude 78.375–78.390 and latitude 17.448–17.455 (Hyderabad, India),
  downloaded 2026-11-30.
- `road_network/road_data/hyderabad_hitechcity_road_segments.csv` is derived from
  highway-tagged OSM ways, with one row per consecutive node pair and the original
  way/node identifiers, coordinates, road class, name, and one-way tag.
- `road_network/intersection_data/hyderabad_hitechcity_intersections.csv` contains
  candidate junction nodes shared by at least two highway ways. It is derived from
  the raw extract; it is not a surveyed intersection inventory.
- `road_network/intersection_data/hyderabad_hitechcity_traffic_signals.json` contains
  OSM nodes tagged `highway=traffic_signals` for the same bounding box.
- OpenStreetMap data is available under the
  [ODbL 1.0](https://www.openstreetmap.org/copyright). Attribution:
  © OpenStreetMap contributors.
- `road_network/intersection_data/intersection_traffic_data.csv` is a project example
  copied from `signal_optimization/signal_data.py`; its volumes are not observed or
  downloaded traffic counts.

## Traffic

- `traffic/raw/Metro_Interstate_Traffic_Volume.csv` was already present and is retained.
  It contains 48,204 hourly records from 2012-10-02 through 2018-09-30.
- Cleaned, engineered, and train/test files already exist under `traffic/processed/`.
- `python -m preprocessing.traffic_preprocessing` rebuilds the Metro Interstate
  cleaned/engineered outputs and chronological split under `traffic/processed/`.
  This pipeline's `train_traffic_data.csv` / `test_traffic_data.csv` are separate
  from the `traffic/processed/model_data/train_data.csv` / `test_data.csv` consumed
  by `evaluation/algorithm_comparison.py`; that module compares prediction models,
  not the five route/signal metaheuristics in the evaluation runners below.
- Source: [UCI Metro Interstate Traffic Volume](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume),
  DOI [10.24432/C5X60B](https://doi.org/10.24432/C5X60B), licensed CC BY 4.0.
  The traffic measurements concern I-94 in Minnesota; they are not geographically
  matched to the Hyderabad OSM network.
- `traffic/raw/vel_metr_la.csv` and `wam_metr_la.csv` contain METR-LA speed and
  sensor-adjacency data; `vel_pems_bay.csv` and `wam_pems_bay.csv` contain the
  corresponding PeMS-BAY matrices. They were downloaded from the pinned
  [DCRNN data mirror](https://github.com/hazdzz/dcrnn_data/tree/1a45dfff72b086564bf9b103981654a056696c61).
  The original dataset redistribution terms are not confirmed here; check the
  original dataset terms before redistributing these files.
- Run `python -m preprocessing.traffic_sensor_preprocessing` to validate the
  timestamps, speed values, and square/symmetric adjacency matrices, then write
  cleaned matrices, per-sensor statistics, metadata, and a dataset summary.
  Outputs are under `traffic/processed/sensor_datasets/`. The source METR-LA data
  has 34,272 rows and 207 sensors. PeMS-BAY has 52,116 source rows and 325 sensors;
  its 12 missing five-minute timestamps are inserted and interpolated, producing
  52,128 rows. The raw files are left unchanged.
- These are sensor speeds and sensor-to-sensor adjacency matrices, not intersection
  approach counts, turning movements, or signal-phase observations. They are
  preprocessed and summarized separately; they are not used as observed inputs to
  the synthetic signal-timing scenarios below.

## Hyderabad road-network CVRP

Run `python -m evaluation.osm_cvrp_algorithm_comparison` to create the deterministic
20-customer example and compare ACO, GA, simulated annealing, tabu search, and PSO.
The runner constructs a directed graph from the OSM road segments, respects one-way
tags, and uses shortest-path road distances in kilometers. The depot is selected
from the mapped traffic signals and the stops from mutually reachable candidate
intersections. Customer demands are synthetic integers from 5 to 20 with seed 42;
they are not observed deliveries. The default vehicle capacity is 50.

The generated scenario is saved as
`road_network/processed/hyderabad_synthetic_cvrp_customers.csv`. Detailed routes,
per-algorithm summaries, and convergence curves are written to `evaluation/`.
Defaults are 500 candidate evaluations per algorithm and three deterministic seeds.
Use `--customers N`, `--capacity N`, `--evaluations N`, `--runs N`, or
`--preprocess-only` to configure the run or only generate the scenario.

## Traffic-signal algorithm comparison

Run `python -m evaluation.signal_algorithm_comparison` to compare the same five
metaheuristics on low, base, and peak demand scenarios. All algorithms use the same
four approaches, signal constraints, objective, and evaluation budget within each
scenario. The source volumes are the illustrative values in
`signal_optimization/signal_data.py`, scaled by 0.75, 1.0, and 1.25. They are
synthetic, not measured traffic counts. The objective combines the existing
simplified traffic-weighted delay estimate with a 60-second penalty per estimated
residual queue vehicle per cycle; green times are bounded and must sum to the cycle's
available green time.

Results, per-scenario summaries, convergence histories, and the explicit synthetic
scenario inputs are saved as `traffic_signal_comparison.csv`,
`traffic_signal_scenario_summary.csv`, `traffic_signal_convergence.csv`, and
`traffic_signal_scenarios.csv` under `evaluation/`. Defaults are 500 evaluations
per algorithm and three seeds. For one scenario, use
`python -m evaluation.signal_algorithm_comparison --scenario base`; `--scenario`
also accepts `low` or `peak`, and `--evaluations N` / `--runs N` configure the
comparison.

## Solomon preprocessing and algorithm comparison

Run the following from the project root to validate and normalize all Solomon
instances, then compare the five routing algorithms:

```powershell
python -m evaluation.solomon_vrptw_comparison
```

Normalized numeric tables are written to `solomon/processed/`, one CSV per source
instance, with the depot and 100 customers in `customer_id` order. The raw `.txt`
benchmarks are left unchanged. The comparison defaults to 500 candidate evaluations
per algorithm and instance across three deterministic seeds. `--instance C101`,
`--evaluations N`, `--runs N`, and `--preprocess-only` can narrow or configure a run.

The optimizers share a permutation representation, Euclidean distance matrix,
capacity/time-window-aware split decoder, and an objective that minimizes vehicle
count before distance. Detailed routes and per-run metrics are saved in
`evaluation/solomon_vrptw_comparison.csv`; per-instance and overall summaries are
written alongside it. The decoder uses the Solomon coordinate-plane distances,
not the Hyderabad road network, and is a common heuristic for comparing these
implementations rather than a proof of globally optimal VRPTW solutions.

The OR-Library runner uses the same five metaheuristics and a capacity/duration-aware
route evaluator. Its objective is route count first, then Euclidean distance; it does
not apply Solomon time windows.

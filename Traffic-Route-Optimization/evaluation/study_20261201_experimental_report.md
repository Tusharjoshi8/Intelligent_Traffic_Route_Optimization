# Experimental comparison report

## Design

- Algorithms: ACO, GA, SA, and permutation-based PSO, selected from the existing project comparison runners; no project source, structure, or original dataset was modified.
- Stopping budget: 500 objective evaluations per run; 30 runs per algorithm and instance; seeds 42-71 shared across algorithms.
- Run totals: 14 VRPNC CVRP instances, 56 Solomon VRPTW instances, one directed Hyderabad OSM road-CVRP scenario, and three synthetic signal-demand scenarios. Each compatible problem used the same instance and budget for all four algorithms.
- VRPNC has no fixed fleet count in the source; the existing evaluator uses a lexicographic objective (vehicle count, then distance), subject to capacity and duration. Solomon uses vehicle count then distance with the source fleet limit and customer time windows. OSM uses shortest-path road distances in km and synthetic customer demands. Signal objective is the existing average-delay model plus 60 seconds per residual queue vehicle per cycle.
- Seeds and individual run outputs are recorded in the corresponding `*_runs.csv` files. Summary standard deviations use sample SD; CV is SD/mean. The reported aggregate SD and CV are equal-weight averages of the per-instance values. Ranking and tests use per-instance mean objective, not pooled cross-instance raw distance.


## Algorithm settings

The four routing experiments reused the project settings: ACO uses at most 10 ants, pheromone alpha=1 and distance heuristic beta=2, pheromone scale decay 0.8, and deposit 100/score; GA uses population up to 30, two elites, tournament size 3, order crossover, and swap mutation probability 0.2; SA chooses swap/relocate neighbors equally, starts at max(1, 0.01 x current score), and cools by 0.995; permutation PSO uses up to 20 particles, random-key ordering, inertia 0.7, cognitive/social coefficients 1.4, and velocity clipping to [-4, 4].

The signal runner has its own settings: ACO pheromone evaporation 0.12; GA population up to 20, tournament size 3, blend crossover, Gaussian mutation probability 0.8 (standard deviation 4 seconds); SA transfers green time between approaches, starts at max(1, 0.05 x objective), and cools by 0.99; signal PSO uses up to 20 particles, inertia 0.7, coefficients 1.4, and velocity clipping to [-8, 8]. Every run used the same 500-evaluation stopping budget for its problem.

## Dataset summary (averaged equally across instances)

| Experiment | Algorithm | Mean best objective | Mean objective | Mean worst objective | Mean objective SD | Mean CV (%) | Mean vehicles | Mean distance | Mean runtime (s) | Feasibility | Mean rank |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CVRP (VRPNC) | Ant Colony Optimization | 274362.9741 | 276322.7706 | 277359.2767 | 946.6588 | 0.3253 | 11.360 | 1260.0796 | 1.9530 | 100.0% | 1.321 |
| CVRP (VRPNC) | Genetic Algorithm | 274746.5471 | 277294.3088 | 277382.4973 | 481.6103 | 0.0780 | 11.426 | 1312.7932 | 0.1088 | 100.0% | 2.643 |
| CVRP (VRPNC) | Particle Swarm Optimization | 277376.8241 | 277382.1035 | 277382.4973 | 1.2754 | 0.0007 | 11.429 | 1312.9084 | 0.0878 | 100.0% | 2.571 |
| CVRP (VRPNC) | Simulated Annealing | 277378.0410 | 277382.2523 | 277382.4973 | 0.8599 | 0.0005 | 11.429 | 1313.0572 | 0.0351 | 100.0% | 3.464 |
| Intersection Signal (synthetic) | Ant Colony Optimization | 1971.3263 | 2003.7418 | 2023.2288 | 18.2039 | 0.8223 | n/a | n/a | 0.4310 | 100.0% | 4.000 |
| Intersection Signal (synthetic) | Genetic Algorithm | 1970.4528 | 1970.4997 | 1970.6338 | 0.0449 | 0.0485 | n/a | n/a | 0.9982 | 100.0% | 2.333 |
| Intersection Signal (synthetic) | Particle Swarm Optimization | 1970.4481 | 1970.4653 | 1970.5026 | 0.0140 | 0.0169 | n/a | n/a | 0.7379 | 100.0% | 1.000 |
| Intersection Signal (synthetic) | Simulated Annealing | 1970.5151 | 1971.1536 | 1972.2310 | 0.4664 | 0.0441 | n/a | n/a | 0.3916 | 100.0% | 2.667 |
| Road CVRP (OSM) | Ant Colony Optimization | 579.8721 | 580.6052 | 581.4287 | 0.4178 | 0.0720 | 5.000 | 17.0672 | 0.1225 | 100.0% | 1.000 |
| Road CVRP (OSM) | Genetic Algorithm | 581.9291 | 582.9378 | 583.0648 | 0.2893 | 0.0496 | 5.000 | 19.3998 | 0.0260 | 100.0% | 2.000 |
| Road CVRP (OSM) | Particle Swarm Optimization | 581.4746 | 582.9986 | 583.0648 | 0.2967 | 0.0509 | 5.000 | 19.4606 | 0.0171 | 100.0% | 3.000 |
| Road CVRP (OSM) | Simulated Annealing | 583.0648 | 583.0648 | 583.0648 | 0.0000 | 0.0000 | 5.000 | 19.5268 | 0.0139 | 100.0% | 4.000 |
| VRPTW (Solomon) | Ant Colony Optimization | 179772.6861 | 179772.6861 | 179772.6861 | 0.0000 | 0.0000 | 9.161 | 1563.1433 | 1.2612 | 100.0% | 3.893 |
| VRPTW (Solomon) | Genetic Algorithm | 179379.3922 | 179757.8855 | 179772.6861 | 73.1649 | 0.0588 | 9.160 | 1560.5732 | 0.0816 | 100.0% | 2.116 |
| VRPTW (Solomon) | Particle Swarm Optimization | 179760.4826 | 179771.5267 | 179772.6861 | 2.9922 | 0.0026 | 9.161 | 1561.9840 | 0.0774 | 100.0% | 2.536 |
| VRPTW (Solomon) | Simulated Annealing | 178671.7667 | 179732.8536 | 179772.6861 | 202.6565 | 0.1012 | 9.159 | 1558.8686 | 0.0280 | 100.0% | 1.455 |
## Statistical results

- CVRP (VRPNC): Tie-corrected Friedman chi-square=21.2077, df=3, asymptotic p=9.53211e-05, N=14 instances.
- VRPTW (Solomon): Tie-corrected Friedman chi-square=110.6007, df=3, asymptotic p=8.14795e-24, N=56 instances.
- Road CVRP (OSM): no inferential test; too few independent instances for a defensible across-instance test.
- Intersection Signal (synthetic): no inferential test; too few independent instances for a defensible across-instance test.

Friedman tests indicate differences among algorithms for CVRP and Solomon (both p < 0.001). Holm-adjusted paired tests identify ACO as better than SA and PSO on CVRP, but not significantly different from GA; on Solomon, SA is significantly better than each of ACO, GA, and PSO. These are asymptotic comparisons of per-instance mean-objective ranks, not proof of universal superiority.



## Constraint validation

- CVRP (VRPNC): 1680 runs independently checked; 1680 feasible; 0 run(s) with at least one validation/reporting issue.
- Intersection Signal (synthetic): 360 runs independently checked; 360 feasible; 0 run(s) with at least one validation/reporting issue.
- Road CVRP (OSM): 120 runs independently checked; 120 feasible; 0 run(s) with at least one validation/reporting issue.
- VRPTW (Solomon): 6720 runs independently checked; 6720 feasible; 0 run(s) with at least one validation/reporting issue.

The per-instance validation CSV records issue categories for every run. Solomon validation additionally checks return to the depot within its operating window. Signal validation checks green bounds and total cycle time including configured aggregate clearance; the model has no separate yellow/all-red phase variables. The signal model has no conflict-phase matrix, maximum-queue or throughput model, so those quantities are not claimed as measured. The existing VRPNC and Solomon runners do not expose per-evaluation histories; convergence is therefore available only for OSM road CVRP and signal scenarios, where the runner records it.


### Signal scenario results

| Scenario | Algorithm with lowest mean delay/objective | Mean delay (s/vehicle) | Mean residual queue (vehicles/cycle) |
|---|---|---:|---:|
| base | Particle Swarm Optimization | 217.410 | 22.667 |
| low | Particle Swarm Optimization | 44.992 | 0.000 |
| peak | Particle Swarm Optimization | 1028.994 | 54.333 |

The scenario runner does not calculate throughput or maximum queue length; those are not reported as measured results.

### Convergence findings

- OSM road CVRP: Ant Colony Optimization reached 95% of its observed improvement first (432 evaluations); lowest final mean best score was Ant Colony Optimization (580.6052).
- Signal base: Genetic Algorithm reached 95% of its observed improvement first (79 evaluations); lowest final mean best score was Particle Swarm Optimization (1577.4104).
- Signal low: Ant Colony Optimization reached 95% of its observed improvement first (80 evaluations); lowest final mean best score was Particle Swarm Optimization (44.9917).
- Signal peak: Genetic Algorithm reached 95% of its observed improvement first (88 evaluations); lowest final mean best score was Particle Swarm Optimization (4288.9940).
Convergence traces were not exposed by the existing VRPNC and Solomon runners, so no convergence claim is made for those two benchmark families.

## Conclusions

- CVRP (VRPNC): best mean rank is Ant Colony Optimization (rank 1.321); fastest mean runtime is Simulated Annealing (0.0351s/run).
- Intersection Signal (synthetic): best mean rank is Particle Swarm Optimization (rank 1.000); fastest mean runtime is Simulated Annealing (0.3916s/run).
- Road CVRP (OSM): best mean rank is Ant Colony Optimization (rank 1.000); fastest mean runtime is Simulated Annealing (0.0139s/run).
- VRPTW (Solomon): best mean rank is Simulated Annealing (rank 1.455); fastest mean runtime is Simulated Annealing (0.0280s/run).

Consistency (lowest average per-instance CV) was best for: CVRP (VRPNC): Simulated Annealing (lowest mean per-instance objective CV: 0.0005%); VRPTW (Solomon): Ant Colony Optimization (0.0000%); its final objective was stable but not best; Road CVRP (OSM): Simulated Annealing (0.0000%); its result was stable but had the worst mean distance; Intersection Signal (synthetic): Particle Swarm Optimization (0.0169%). Low variance alone does not imply better objective quality.

No universal winner is claimed. Traffic prediction is not route optimization, and no existing traffic-informed road-routing runner consumes the traffic/sensor datasets as time-varying road-edge costs; that experiment was not performed. The OSM routing runner evaluates distance only; it has no road travel-time input or time-dependent cost model. The PEMS-BAY adjacency matrix is not a travel-time matrix. OSM customer demands and all signal traffic volumes are synthetic project inputs, not observed delivery/traffic counts. Statistical p-values are asymptotic approximations computed without SciPy; interpret them alongside effect size, ranks, and per-instance results.

## Output files

- Individual runs and built-in instance summaries: files prefixed `study_20261201_` in the evaluation folder.
- Normalized run metrics: `study_20261201_normalized_runs.csv`.
- Per-instance summary and validation: `study_20261201_per_instance_metrics.csv`, `study_20261201_constraint_validation.csv`.
- Dataset aggregate and inferential tests: `study_20261201_dataset_summary.csv`, `study_20261201_statistical_tests.csv`, `study_20261201_convergence_metrics.csv`.
- Charts: `study_20261201_comparison.svg`, `study_20261201_convergence.svg`.

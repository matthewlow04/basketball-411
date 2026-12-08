# SYDE 411 NBA Lineup Optimization

Group 26 selects five NBA starters from 2025–26 player data. A feasible lineup has two guards (PG or SG), two forwards (SF or PF), and one center, with a combined salary of $107.225M–$123.721M.

The objective is `(1 - λ) × V + λ × S`, where `V` is the mean normalized BPM of the five starters and `S` is their mean compatibility across ten player pairs. At `λ = 0.5`, the two averages receive equal weight. Preprocessing fits normalization bounds on the full eligible dataset before applying the 40% guard, 40% forward, and 20% center candidate quotas.

## Run the analysis

From the repository root in PowerShell, with the project virtual environment activated:

```powershell
python -m pip install -r requirements.txt
python -m src.optimization
python -m src.experiments
python -m src.pareto
```

The first analysis command compares brute force with depth-first Branch and Bound on the default 40-player pool. The sweep compares them at five λ values and pool sizes from 40 to 100. The Pareto command uses the sweep results to compare its winners against the frontier obtained by enumerating feasible lineups. To refresh the player data or compatibility matrix, run [preprocessing](notebooks/01_preprocessing.ipynb) and then [compatibility](notebooks/02_compatibility.ipynb).

## Results

At 40 players and `λ = 0.5`, both solvers selected **LaMelo Ball, Ty Jerome, Haywood Highsmith, Chet Holmgren, and Nikola Jokić** for **$121,311,654**, with an objective of **0.733302**. Both solvers agreed on the optimum across all 25 sweep cases.

At 100 players and `λ = 0.5`, **Grant Nelson** took Haywood Highsmith’s spot. The lineup cost **$115,768,807** and scored **0.747837**, with individual performance of **0.799472** and compatibility of **0.696202**. The same lineup won at `λ = 0.75` and `λ = 1`. At `λ = 0.5`, brute force checked **12,168,000** position-valid lineups in **21.16 s**, while Branch and Bound visited **1,604** search nodes in **64.8 ms**.

### Objective, search work, and runtime

Each cell covers one candidate pool size and λ value. Lineup checks and search nodes are different measures of work. Runtimes are from the saved sweep.

![Heatmaps of objective, search counts, and both solvers’ runtimes for all 25 sweep cases](results/optimization_sweep.png)

### Pareto front

The Pareto front shows feasible trade-offs where improving one score requires giving up some of the other. The 40-player pool had five Pareto trade-offs. The five tested weights found three, and the other two never maximize the weighted objective for any λ.

- [Default solver comparison](results/optimization_40.json)
- [Full λ and pool-size sweep](results/optimization_sweep.csv)
- [Pareto trade-offs and λ ranges](results/pareto_front.csv) · [Pareto chart](results/pareto_front.png)

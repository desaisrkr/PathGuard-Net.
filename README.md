# PathGuard-Net

Hierarchical deep reinforcement learning for energy-efficient, collision-free path planning in multi-UAV networks.
This repository holds the complete implementation used for the paper *"A Hierarchical Deep Reinforcement Learning
Framework for Energy-Efficient Collision-Free Path Planning in Autonomous UAV Networks"* (R. Shiva Shankar, N. Deshai),
the measured results and the scripts that draw every figure.

PathGuard-Net combines:

- a **D3QN global planner** (dueling + double DQN) that picks a waypoint every T_g = 10 steps from 33 candidates,
- a **PPO local controller** with an LSTM (H = 256) that outputs 4-DoF velocity commands,
- a **Graph Attention Communication Module (GACM)** with K = 4 heads, relative-distance encoding and **FiLM** conditioning,
- an **on-board velocity safety filter** between the controller and the motors,
- a **hierarchical reward** (Eq. (2) of the paper plus waypoint progress and the sub-goal reward of Eq. (10)).

Seven baselines are trained with the same observations, actions, reward, curriculum and budget:
A\*-DRL, DQN-Nav, PPO-Flat, DDPG-Nav, SAC-UAV, TD3-UAV and HDRL-Baseline (Option-Critic).

All experiments run in **SimNav-3D**, a vectorised 3-D multi-UAV simulator included in `pathguard_net.py`
(80 m × 80 m × 20 m airspace, 20 buildings, 6 moving obstacles, wind, range-limited line-of-sight links, rotary-wing
energy model). It is not AirSim.

## Repository layout

```
pathguard_net.py                  simulator, PathGuard-Net, 7 baselines, tuning, experiments, tables, figures
notebooks/PathGuard_Net_Colab.ipynb   the same code as a Google Colab notebook
scripts/run_cpu_parallel.sh       reproduces results/cpu_2seeds on a 4-core CPU (28 jobs, 4 at a time)
scripts/jobs.txt                  the job list used by that script
results/cpu_2seeds/               measured results reported in the paper (see below)
matlab_figures/                   MATLAB scripts and data for Figs. 3-9
requirements.txt
```

## Installation

```
pip install -r requirements.txt
```

A GPU is optional. Every number below was produced on a 4-core CPU.

## Running

```
python pathguard_net.py --mode SMOKE --out results_smoke   # pipeline check, a few minutes, numbers meaningless
python pathguard_net.py --mode CPU   --out results_cpu     # 2 seeds x 300k steps (single process)
python pathguard_net.py --mode QUICK --out results_quick   # 3 seeds x 600k steps, GPU recommended
python pathguard_net.py --mode FULL  --out results_full    # 10 seeds x 2M steps, 500 test episodes per run
bash scripts/run_cpu_parallel.sh                          # CPU mode split over 4 cores (as used for results/)
python pathguard_net.py --summarize results_cpu --out results_cpu/summary   # tables + figures from finished runs
```

Useful options: `--experiments tune main ablation sensitivity`, `--methods PathGuard-Net TD3-UAV`, `--seeds 0 1`,
`--threads 1`. Finished (experiment, method, seed) runs are skipped, so an interrupted run can be restarted.

In Colab: upload `notebooks/PathGuard_Net_Colab.ipynb`, choose a GPU runtime, set `MODE` in the run cell and
run all cells.

### Protocol

- Training start-goal pairs, validation pairs (model selection every 50,000 steps) and test pairs come from three
  separate random seed streams; test pairs are never used for training, selection or tuning.
- Tuning compares candidate training settings on validation pairs only and keeps the paper settings unless a
  candidate is better by more than 1 percentage point.
- MSR: missions that reach the goal (2 m) within 300 steps without a collision. CAR: Eq. (18), UAV time steps
  without a collision; mission CAR: missions without any collision. CLMR: time steps in which every flying UAV has a
  direct or multi-hop link to the ground station. Energy and time are per successful mission.

## Results (results/cpu_2seeds)

CPU mode: 300,000 training steps per run, mean ± SD over 2 training runs (seeds 0 and 1), 100 test episodes
(400 UAV missions) per run. Ablation and sensitivity use one run (seed 0). Raw rows are in `results.csv`, training
curves in `curves.csv`, all tables in `tables/` and figures in `figures/`.

**Table 1. SimNav-Base, N = 4**

| Method | MSR (%) | CAR (%) | Mission CAR (%) | CLMR (%) | Energy (Wh) | Time (s) |
|---|---|---|---|---|---|---|
| A*-DRL | 95.0 ± 1.1 | 99.94 ± 0.03 | 96.9 ± 1.2 | 61.5 ± 1.5 | 1.04 ± 0.06 | 23.0 ± 1.2 |
| DQN-Nav | 94.0 ± 1.1 | 99.89 ± 0.01 | 95.0 ± 0.7 | 72.7 ± 3.3 | 1.02 ± 0.00 | 22.2 ± 0.1 |
| PPO-Flat | 88.8 ± 0.0 | 99.97 ± 0.01 | 97.4 ± 0.5 | 65.6 ± 3.4 | 1.34 ± 0.01 | 29.4 ± 0.1 |
| DDPG-Nav | 94.4 ± 1.2 | 99.97 ± 0.00 | 98.0 ± 0.4 | 68.8 ± 1.8 | 1.56 ± 0.20 | 32.7 ± 4.2 |
| SAC-UAV | 93.5 ± 2.5 | 99.94 ± 0.00 | 96.9 ± 0.5 | 65.8 ± 5.0 | 1.06 ± 0.06 | 22.7 ± 1.2 |
| TD3-UAV | 96.2 ± 0.7 | 99.96 ± 0.00 | 97.9 ± 0.2 | 60.3 ± 4.7 | 1.05 ± 0.02 | 22.3 ± 0.4 |
| HDRL-Baseline | 62.6 ± 27.8 | 99.95 ± 0.03 | 94.2 ± 0.7 | 59.3 ± 8.5 | 1.43 ± 0.28 | 31.1 ± 5.9 |
| PathGuard-Net | 99.1 ± 0.2 | 99.98 ± 0.01 | 99.2 ± 0.4 | 62.6 ± 0.7 | 1.08 ± 0.05 | 23.8 ± 1.0 |

Welch's t-tests on MSR (2 runs each): PathGuard-Net is ahead of every baseline by 2.9-36.5 pp; only the
difference from PPO-Flat is significant at 0.05 (p = 0.008). The FULL mode (10 seeds) is needed for stronger claims.

**Table 3. Unseen environments without retraining (SimNav-Ext: +50% obstacles and sensor noise; SimNav-Comm: shorter links and 10% packet loss)**

| Method | Ext MSR (%) | Ext mission CAR (%) | Ext CLMR (%) | Comm MSR (%) | Comm CLMR (%) |
|---|---|---|---|---|---|
| A*-DRL | 93.0 ± 0.4 | 93.8 ± 0.7 | 51.9 ± 1.4 | 94.8 ± 1.1 | 42.2 ± 2.5 |
| DQN-Nav | 90.1 ± 1.2 | 92.0 ± 0.7 | 56.2 ± 6.8 | 93.8 ± 0.4 | 48.0 ± 4.2 |
| PPO-Flat | 78.0 ± 1.4 | 95.0 ± 3.2 | 54.2 ± 3.0 | 88.4 ± 0.2 | 49.2 ± 2.4 |
| DDPG-Nav | 81.1 ± 3.7 | 91.4 ± 2.7 | 58.2 ± 4.0 | 91.4 ± 2.3 | 43.8 ± 5.9 |
| SAC-UAV | 87.8 ± 2.8 | 93.1 ± 0.5 | 52.1 ± 2.8 | 93.9 ± 0.5 | 41.7 ± 2.7 |
| TD3-UAV | 92.8 ± 2.1 | 95.5 ± 1.1 | 58.7 ± 0.4 | 95.1 ± 1.9 | 42.4 ± 4.0 |
| HDRL-Baseline | 45.8 ± 29.7 | 88.6 ± 0.9 | 48.7 ± 9.0 | 64.1 ± 25.3 | 41.7 ± 13.2 |
| PathGuard-Net | 97.5 ± 1.4 | 97.9 ± 0.9 | 49.4 ± 4.7 | 98.8 ± 0.4 | 41.2 ± 3.6 |

**Table 4. Scalability of PathGuard-Net (trained with N = 4)**

| UAVs (N) | MSR (%) | CAR (%) | Mission CAR (%) | CLMR (%) | Energy (Wh) | Time (s) | Messages/step |
|---|---|---|---|---|---|---|---|
| 1 | 99.5 ± 0.7 | 99.99 ± 0.01 | 99.5 ± 0.7 | 75.6 ± 3.9 | 1.07 ± 0.02 | 23.6 ± 0.4 | 0.8 ± 0.0 |
| 4 | 99.1 ± 0.2 | 99.98 ± 0.01 | 99.2 ± 0.4 | 62.6 ± 0.7 | 1.08 ± 0.05 | 23.8 ± 1.0 | 5.7 ± 0.1 |
| 8 | 98.3 ± 0.4 | 99.97 ± 0.01 | 98.4 ± 0.4 | 66.2 ± 3.4 | 1.12 ± 0.01 | 24.6 ± 0.1 | 17.5 ± 1.1 |

**Table 5. Ablation (one run, seed 0)**

| Configuration | MSR (%) | Mission CAR (%) | CLMR (%) | Change in MSR (pp) |
|---|---|---|---|---|
| Full PathGuard-Net | 99.0 | 99.0 | 63.0 | – |
| w/o D3QN (PPO-only flat) | 96.0 | 97.2 | 63.6 | -3.0 |
| w/o Hierarchical reward | 97.0 | 97.8 | 64.9 | -2.0 |
| w/o GACM | 98.5 | 98.5 | 65.2 | -0.5 |
| w/o FiLM conditioning | 98.8 | 99.0 | 62.8 | -0.2 |
| w/o distance encoding | 98.5 | 98.8 | 65.3 | -0.5 |
| w/o safety filter | 94.8 | 96.8 | 65.5 | -4.2 |

**Table 6. Sensitivity (one run of 200,000 steps per value)**

| Hyperparameter | Values tested | Best value | MSR per value (%) | MSR range (%) |
|---|---|---|---|---|
| Sub-goal interval Tg | {5, 10, 20, 50} | 10 | 99.0 / 99.0 / 97.5 / 98.0 | 97.5–99.0 (1.5 pp) |
| GAT heads K | {1, 4, 8} | 4 (tied with 1) | 99.0 / 99.0 / 98.5 | 98.5–99.0 (0.5 pp) |

**Table 7. Inference time on one CPU core (N = 4, K = 4)**

| Component | Latency (ms) | Frequency | Amortised (ms/step) |
|---|---|---|---|
| D3QN global planner (network) | 2.08 | every 10 steps | 0.21 |
| Occupancy grid build (NumPy) | 2.90 | every 10 steps | 0.29 |
| PPO local controller (LSTM + heads) | 0.20 | every step | 0.20 |
| GACM (K=4, N=4) incl. encoder | 0.38 | every step | 0.38 |
| FiLM conditioning | 0.04 | every step | 0.04 |
| Safety filter (NumPy) | 0.82 | every step | 0.82 |
| Total |  |  | 1.94 |

Observations: the safety filter, the D3QN planner and the hierarchical reward give the largest MSR gains; the
baselines were run without the safety filter. Link maintenance (CLMR), energy and time are within the range of the
baselines rather than the best.

## Figures in MATLAB

```
cd matlab_figures
make_all_figures          % in MATLAB R2018a or newer
```

Each figure is saved as `.fig`, `.png` (600 dpi) and `.eps` in `matlab_figures/output`. `preview_png/` holds
MATLAB-style previews of the same figures.

## Citation

```
R. Shiva Shankar, N. Deshai, "A Hierarchical Deep Reinforcement Learning Framework for Energy-Efficient
Collision-Free Path Planning in Autonomous UAV Networks", [ADD journal, year].
```

## License

[ADD a license before making the repository public, for example MIT.]

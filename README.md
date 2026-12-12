# Learning-Based Residual MPC for Manipulator Trajectory Tracking

ECE 276C course project. A torque-controlled Franka Panda in PyBullet tracks a circle and a figure eight under hidden mass, inertia, damping, and friction perturbations.

## Final results

End-effector RMSE in mm, averaged across two paths and three seeds per condition.

| Plant | Nominal MPC | Mixed residual | Mixed residual + history |
|---|---:|---:|---:|
| Nominal | 1.43 | 1.94 | 1.50 |
| Mass and inertia ×1.6 | 8.70 | 7.32 | 1.97 |
| Mass and inertia ×1.8 | 11.58 | 9.61 | 1.89 |
| Held-out parameter combination | 6.61 | 5.56 | 1.82 |
| Extreme combination | 11.94 | 9.66 | 1.96 |

The final training split uses 170 training episodes and 30 validation episodes with disjoint IDs. The final evaluation contains 252 runs, each of 785 control steps. Controller updates are simulated at 100 Hz. Recorded Windows computation time exceeded the 10 ms real-time budget.

![Final mass sweep](paper/figures/mass_sweep.png)

## Reproduce

Use Python 3.10 on Linux with `python -m pip install -r requirements.txt`. The archived Windows rerun used the conda-forge Bullet 3.25 build of PyBullet, PyTorch 2.10.0+cpu, and OSQP 1.1.3. Native Windows PyBullet installation may require the conda-forge build or a C++ toolchain. Physics builds and hardware can change numeric results and timing.

```bash
python scripts/train_mixed.py --out results/reproduction
python scripts/eval_residual.py --models results/reproduction/models --out results/reproduction --ctrls nominal mixed mixed-ctx --tag _episode
python scripts/paper_figures.py
```

To rerun evaluation using the archived weights, create an output directory, then pass it as `--out` with `--models results/episode_split/models`. The evaluation defaults to four workers. Checkpoints should be loaded only from trusted sources.

| Path | Content |
|---|---|
| `rmpc/` | Dynamics, simulator, trajectory references, MPC, residual model, and closed-loop runner |
| `scripts/` | Baseline and plant-specific runs, mixed training, final evaluation, and paper figures |
| `results/episode_split/` | Final checkpoints, train/validation IDs, evaluation records, and plots |
| `results/residual/` | Earlier single-plant and block-split experiments |
| `paper/figures/` | Vector figures for the IEEE conference report |

The nominal controller uses a 15-step LTV quadratic program. The final residual MLP adds a correction to the affine dynamics term at each rollout point. The context is the mean of the last five measured velocity prediction residuals, held fixed throughout the solve. The nominal and augmented controllers share the same objective, joint and torque limits, and nominal feedforward reference.

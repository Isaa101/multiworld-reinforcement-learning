# Multi-World Reinforcement Learning for Robot Navigation

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-Scientific_Computing-013243?logo=numpy&logoColor=white) ![RL](https://img.shields.io/badge/Reinforcement_Learning-Q--Learning_%7C_Q%28%CE%BB%29-5B4BC4) ![Simulation](https://img.shields.io/badge/Robotics-Grid_World_Simulation-16836A)

A simulated autonomous robot learns to navigate **three interconnected grid worlds** using tabular reinforcement learning. The project compares Q-learning and Q(λ) with eligibility traces, evaluates exploration strategies, and investigates the effect of diagonal actions and changing goals on navigation efficiency.

<p align="center">
  <img src="assets/navigation-demo.gif" alt="Robot navigating three connected grid worlds using diagonal actions" width="900" />
</p>
<p align="center"><em>Original experiment footage · Q(λ) with Softmax and diagonal actions</em><br><a href="assets/full-demo.mp4">Full demonstration video (MP4)</a></p>

## Key results

| 4-direction navigation | 8-direction navigation | Learning budget |
| :---: | :---: | :---: |
| **19 steps** | **10 steps** | **300 episodes** |
| +84 reward | +93 reward | 250 steps/episode max. |

Allowing diagonal actions reduced the learned static-goal route from 19 to 10 actions (approximately **47% fewer steps**) in the original experiments.

## Approach

The environment consists of three 5 × 5 grids with obstacles and bidirectional portals. The robot starts at `(0, 0)` in World 1 and must reach World 3. The static target is `(4, 4)`; the dynamic scenario alternates between `(4, 4)` and `(4, 0)` after successful episodes.

| Component | Implementation |
| --- | --- |
| State | `(world_id, row, column)` |
| Actions | 4 cardinal or 8 cardinal/diagonal directions |
| Algorithms | Tabular Q-learning and Watkins-style Q(λ) with accumulating eligibility traces |
| Exploration | Epsilon-greedy and numerically stable Softmax with linear decay |
| Reward design | Move −1 · Collision −10 · Portal 0 · Goal +100 |
| Policy evaluation | Greedy action selection without additional learning |

Q-learning updates the current state-action value using the temporal-difference error. Q(λ) propagates that error to recently visited state-action pairs through eligibility traces, which decay by `γλ` and are cleared after a non-greedy next action or a terminal transition.

## Experimental results

| Configuration | Approx. stabilization episode | Observed late-training steps |
| --- | ---: | ---: |
| [Q-learning · ε-greedy](results/qlearning_epsilon_greedy_normal_static.png) | ~200 | 19, occasional exploration deviations |
| [Q-learning · Softmax](results/qlearning_softmax_normal_static.png) | ~200 | 19 |
| [Q(λ) · ε-greedy](results/qlambda_epsilon_greedy_normal_static.png) | ~200 | 19, occasional exploration deviations |
| [Q(λ) · Softmax](results/qlambda_softmax_normal_static.png) | ~70 | 19 |
| [Q(λ) · Softmax · Diagonals](results/qlambda_softmax_diagonals_static.png) | ~40 | 10 |
| [Q(λ) · Softmax · Dynamic goal](results/qlambda_softmax_normal_dynamic.png) | ~110 | ~17–25 |

**Baseline vs. eligibility traces**

| Q-learning + ε-greedy | Q(λ) + Softmax |
| :---: | :---: |
| ![Q-learning learning curves](results/qlearning_epsilon_greedy_normal_static.png) | ![Q-lambda learning curves](results/qlambda_softmax_normal_static.png) |

**Extending the navigation task**

| Diagonal movements | Dynamic goal |
| :---: | :---: |
| ![Diagonal action learning curves](results/qlambda_softmax_diagonals_static.png) | ![Dynamic goal learning curves](results/qlambda_softmax_normal_dynamic.png) |

Q(λ) with Softmax stabilized sooner than the baseline in these runs. The alternating target delayed stabilization and produced two recurring trajectory lengths. These are single-run observations, not statistically controlled comparisons; exploration settings and random seeds influence the outcome. The dynamic goal is not encoded in the state, so the learned policy is not explicitly goal-conditioned. Diagonal actions check the destination cell only; this is a discrete grid model, not a physical robot collision model.

[All original plots and reproducibility notes](results/README.md)

## Run locally

Requirements: Python 3.10+ and the dependencies in `requirements.txt`. Open a terminal in the repository root.

```bash
python -m pip install -r requirements.txt
python multiworld.py --visualize
```

The default run uses Q(λ), Softmax, four-direction movement, a static target and seed 42. To run without an interactive window (faster), omit `--visualize`.

```bash
# Baseline
python multiworld.py --agent qlearning --method epsilon-greedy

# Eight-direction navigation (seed 1 reached 10 steps in a verification run)
python multiworld.py --agent qlambda --method softmax --diagonals --seed 1

# Alternating target; evaluates both goal positions after training
python multiworld.py --agent qlambda --method softmax --dynamic-goal --seed 42
```

Use `python multiworld.py --help` for all options. Training saves a YAML Q-table, CSV episode metrics and PNG/PDF learning curves to `runs/<configuration>/seed_<seed>/`. Add `--load` to initialize from a previously saved Q-table for the same configuration and seed. New runs do not overwrite the archived plots in `results/`.

```bash
python -m unittest discover -s tests -v
```

## Repository structure

```text
multiworld.py       # Environment, RL agents, training and evaluation
assets/             # Animated preview and original demonstration video
results/            # Original experimental figures and notes
tests/              # Environment and learning update checks
requirements.txt    # Python dependencies
```

## Credits

**Isabel Gregorio Díez and Johan Lindhe** · BSc in Robotics Engineering, Universidad Carlos III de Madrid (UC3M).

Developed for *Intelligent Decision-Making in Robotics*, academic year 2026/27. Based on the course-provided Multi-World starter code by Marcos Maroto Gómez. The repository is a portfolio edition of the original team implementation: the learning logic is retained, with a command-line interface, seeded execution, headless mode, safer YAML parsing and basic automated checks added for usability.

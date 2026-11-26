# Archived experimental results

These figures come from the original academic project, not from newly generated training runs. Four were supplied as standalone PNG files; the Q-learning/Softmax and Q(λ)/epsilon-greedy figures were extracted from the authors' report (Figures 2 and 3). All runs used 300 episodes with a maximum of 250 actions per episode, learning rate 0.1, discount factor 0.95 and, for Q(λ), trace decay 0.8, as reported in the project.

| Plot | Origin |
| --- | --- |
| [Q-learning / epsilon-greedy / static](qlearning_epsilon_greedy_normal_static.png) | Original PNG |
| [Q-learning / Softmax / static](qlearning_softmax_normal_static.png) | Report Figure 2 |
| [Q(λ) / epsilon-greedy / static](qlambda_epsilon_greedy_normal_static.png) | Report Figure 3 |
| [Q(λ) / Softmax / static](qlambda_softmax_normal_static.png) | Original PNG |
| [Q(λ) / Softmax / diagonals / static](qlambda_softmax_diagonals_static.png) | Original PNG |
| [Q(λ) / Softmax / dynamic](qlambda_softmax_normal_dynamic.png) | Original PNG |

## Reproducibility notes

- Original episode-level CSV data and random seeds were not supplied. Stabilization episodes are visual estimates, not a formal convergence criterion. The report describes ~55 episodes for one Q(λ)/Softmax comparison and ~70 for the static comparison with diagonals; the README uses ~70 from the supplied standalone plot. The dynamic plot shows late-training lengths of roughly 17–25 actions (the report rounds this to 20–25).
- The report and final Python file disagree on the exploration schedules. The executable preserves the final Python file: epsilon starts at 1.0, decreases by 0.005 per episode and bottoms out at 0.01; temperature starts at 5.0, decreases by 0.02 per episode and bottoms out at 0.5 for both agents. Original plots are retained unchanged. Exact reproduction of the archived runs is therefore not guaranteed.
- The following new checks were run using the portfolio edition, with 300 episodes and 250 maximum steps. They are separate from the archived plots and represent greedy evaluation after training, not averages across random seeds.

| Configuration | Seed | Goal | Steps | Reward |
| --- | ---: | --- | ---: | ---: |
| Q-learning, epsilon-greedy | 42 | (4, 4) | 19 | 84 |
| Q-learning, Softmax | 42 | (4, 4) | 19 | 84 |
| Q(λ), epsilon-greedy | 42 | (4, 4) | 19 | 84 |
| Q(λ), Softmax | 42 | (4, 4) | 19 | 84 |
| Q(λ), Softmax, diagonals | 42 | (4, 4) | 11 | 92 |
| Q(λ), Softmax, diagonals | 1 | (4, 4) | 10 | 93 |
| Q(λ), Softmax, dynamic | 42 | (4, 4) | 25 | 78 |
| Q(λ), Softmax, dynamic | 42 | (4, 0) | 17 | 86 |

The same three-world layout and destination-only diagonal rule are used for all runs. The goal changes only after reaching it; no continuous-learning extension is claimed.

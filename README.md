# Teaching an Agent to Play Tic-Tac-Toe Using Reinforcement Learning

**Course project:** AD301
**Submitted by:** Aditya Upendra Gupta (AD24B1003), IIIT Raichur

A tabular Q-learning agent learns Tic-Tac-Toe by playing 50,000 games against a random opponent. No strategy is hand-coded into the agent. A trained model is included, so no training is needed to run the project.

## Contents

Problem statement, objectives, novelty, architecture, quick start, sample datasets, results, comparison, live demo, method, training, file guide, commands, troubleshooting, limitations and future scope.

## Problem statement

Game-playing programs are often built from hand-written rules, so they only know what the programmer told them. This project asks whether an agent can learn useful Tic-Tac-Toe play only from the results of its own games.

## Objectives

1. Model Tic-Tac-Toe as a reinforcement learning problem.
2. Train a Q-learning agent without giving it any strategy.
3. Measure it against a random player and a perfect player.
4. Show its decisions in an interactive game.

## Novelty / key contribution

Q-learning itself is a standard algorithm. The contribution is in the system design:

- Boards are stored from the learner's point of view, so one Q-table serves X and O.
- Updates run backwards after each game, so the result reaches early moves quickly.
- The game window shows the Q-value of every legal move, making decisions visible.
- The agent is tested against perfect play as well as random play, so its weaknesses are measured.

## System architecture

```mermaid
flowchart LR
    A[Agent: Q-table and epsilon-greedy] -- action --> E[Environment: board, rules, opponent]
    E -- new board and reward --> A
    T[train.py] --> M[(models/q_table.pkl)]
    M --> V[main.py / evaluate.py / visualize.py]
```

## Quick start

Requires Python 3.12 or newer. From the project folder:

```bash
pip install -r requirements.txt
python main.py
```

`main.py` is the main execution file. It runs, in order:

1. The agent on both sample datasets
2. Evaluation over 5,000 games against a random player
3. The random baseline and a test against a perfect player

The minimax solver in `main.py` and `perfect_eval.py` is used only to judge or oppose the agent. The agent never uses it to choose a move.

### Setup with a virtual environment (recommended)

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

## Sample datasets

The agent trains by playing, so it needs no training dataset. These two files are sample board positions for testing it.

| File | Contents |
|---|---|
| `data/sample_tactics.csv` | 6 positions where the player to move can win or must block |
| `data/sample_positions.csv` | 6 opening and early-game positions |

Columns: `name`, `c0` to `c8` (cells row by row: `1` = X, `-1` = O, `0` = empty), `player` (who moves next).

For each position the output shows the chosen cell, its Q-value, and whether the move is optimal under perfect play.

### Example output

```text
=== sample_tactics.csv ===
win_top_row              agent plays cell 2  Q=+0.679  optimal
block_column             agent plays cell 7  Q=+0.235  NOT optimal
...
Optimal moves: 5/6
```

Cells are numbered row by row:

```text
0 | 1 | 2
3 | 4 | 5
6 | 7 | 8
```

On the sample data, the agent chooses an optimal move in 5 of 6 tactics positions (it misses one block) and 4 of 6 opening positions.

## Results

| Opponent | Games | Win | Draw | Loss |
|---|---|---|---|---|
| Random player (this agent) | 5,000 | 93.4% | 6.0% | 0.6% |
| Random vs random (baseline) | 20,000 | 43.7% | 12.7% | 43.5% |
| Perfect player (this agent) | 2,000 | 0.0% | 83.3% | 16.7% |

### Results on the sample datasets

| Tactics position | Cell chosen | Optimal |
|---|---|---|
| win_top_row | 2 | Yes |
| win_diagonal | 8 | Yes |
| win_column | 6 | Yes |
| block_top_row | 2 | Yes |
| block_column | 7 | No |
| block_diagonal | 8 | Yes |

| Opening position | Cell chosen | Optimal |
|---|---|---|
| empty_board | 6 | Yes |
| reply_to_centre | 2 | Yes |
| reply_to_corner | 2 | No |
| reply_to_edge | 4 | Yes |
| centre_vs_corner | 6 | Yes |
| opposite_corners | 2 | No |

## Comparison with existing work

| Work | Win rate against random |
|---|---|
| This project | 93.4% |
| Wang et al., Q-learning ([arXiv:1802.05944](https://arxiv.org/pdf/1802.05944)) | about 86.5% |
| Sesen, self-play tutorial ([link](https://dev.to/berkan_sesen/q-learning-for-games-teaching-an-agent-tic-tac-toe-through-self-play-3n6d)) | about 85% |

The training and testing setups differ, so this comparison is only indicative. It does not show that one method is better.

## Live demo

```bash
python visualize.py --mode self --games 2 --delay 1000   # agent vs itself
python visualize.py --mode human                         # you vs agent
```

| Key | Action |
|---|---|
| `Space` | Pause or resume self-play |
| `N` | Next game |
| `R` | Restart game |
| `Q` | Show or hide Q-values |
| `Esc` | Quit |
| Left click | Place your mark |

## Method

- **State:** 9 cells, stored from the learner's point of view, so one Q-table serves X and O
- **Action:** any empty cell
- **Reward:** +1 win, 0 draw, -1 loss
- **Update:** `Q(s,a) <- Q(s,a) + alpha * [r + gamma * max Q(s',a') - Q(s,a)]`, applied backwards after each game
- **Settings:** alpha 0.15, gamma 0.95, epsilon 1.0 to 0.03 (decay 0.99992 per game), seed 42

## How training works

1. The board is reset. The agent plays X and O in alternate games.
2. On its turn, the agent picks a random move with probability epsilon, otherwise the move with the highest Q-value.
3. The opponent replies with a random legal move.
4. When the game ends, the agent receives the reward.
5. Its moves are updated from last to first, so the result reaches earlier moves.
6. Epsilon is reduced slightly and the next game starts.

| Parameter | Value | Meaning |
|---|---|---|
| alpha | 0.15 | How far each update moves a Q-value |
| gamma | 0.95 | How much future reward counts |
| epsilon | 1.0 to 0.03 | Chance of a random move |
| episodes | 50,000 | Training games |

The saved table holds 11,775 state-action values across 4,385 states. In the first 1,000 training games the win rate was 43.1%, and in the last 1,000 it was 91.9%. These training figures include exploratory moves.

## Other commands

```bash
python train.py                  # retrain (overwrites the saved model)
python evaluate.py --games 5000  # evaluate only
python analyze.py --games 2000   # regenerate the analysis dashboard
python -m unittest discover -s tests -q
```

## Project structure

```text
main.py            single entry point
agent.py           Q-learning agent
environment.py     game rules
train.py           training loop
evaluate.py        test against a random player
perfect_eval.py    baseline and perfect-player test
analyze.py         plots and summary
visualize.py       Pygame demo
requirements.txt
data/              two sample datasets
models/            trained Q-table
outputs/           training log, graphs, summary
tests/             unit tests
```

## Worked example of one update

A move wins the game and its current Q-value is 0. The reward is 1 and there is no next state, so:

```text
Q = 0 + 0.15 * (1 - 0) = 0.15
```

If the same move wins again:

```text
Q = 0.15 + 0.15 * (1 - 0.15) = 0.2775
```

The move made before it then gains value too, because it leads to a good position.

## File guide

| File | What it does |
|---|---|
| `main.py` | Runs the sample datasets and both evaluations |
| `agent.py` | Q-table, move choice, update rule, saving and loading |
| `environment.py` | Board, legal moves, win and draw detection |
| `train.py` | Trains the agent and writes the training log and graph |
| `evaluate.py` | Plays the trained agent against a random player |
| `perfect_eval.py` | Random baseline and minimax opponent test |
| `analyze.py` | Creates the analysis dashboard and summary |
| `visualize.py` | Pygame demo |

## Tools and technologies

Python, NumPy (>= 1.24), Matplotlib (>= 3.7), Pygame (>= 2.5) and the standard `unittest` module.

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` in the same environment |
| PowerShell blocks activation | Run `Set-ExecutionPolicy -Scope Process RemoteSigned` |
| `pygame` fails to install | Use Python 3.12 |
| `No trained model found` | Run `python train.py` |
| Game window does not open | Run on a computer with a display, not a remote terminal |

## Limitations and future scope

- The agent is not unbeatable: it loses 16.7% of games against a perfect player.
- It was trained only against random moves.
- A Q-table does not scale to large games.
- Future work: self-play training, board symmetry, Deep Q-Networks.
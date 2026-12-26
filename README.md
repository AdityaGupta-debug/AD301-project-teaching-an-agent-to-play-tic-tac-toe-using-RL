# Tic-Tac-Toe RL Agent

A complete, beginner-friendly reinforcement-learning project. It trains a tabular
Q-learning agent to play Tic-Tac-Toe, saves the learned Q-table, and provides
three visualizations:

1. **Training progress graph** (`outputs/training_progress.png`)
2. **Analysis dashboard** (`outputs/agent_analysis.png`) - policy, Q-values,
   evaluation results, and a sample greedy self-play game
3. **Interactive Pygame demo** (`visualize.py`) - live Q-value overlays,
   recommended moves, scoreboard, and human-vs-agent play

## Features

- Tabular Q-learning with an epsilon-greedy exploration policy.
- Training against a random opponent, alternating between X and O.
- Q-table persistence (`models/q_table.pkl`).
- Training metrics saved to CSV and plotted to `outputs/training_progress.png`.
- Visual analysis dashboard with:
  - learning curves and epsilon decay,
  - greedy evaluation vs. random opponent,
  - opening-move Q-value heatmap,
  - Q-value distribution,
  - expected value by game stage,
  - learned policy in key board positions,
  - numbered greedy self-play sample game.
- Pygame visualization with live Q-value heat overlays, best-move highlight,
  last-move and winning-line highlights, scoreboard, and an "AI Insights" panel.
- Terminal evaluation script for win/draw/loss rates.
- Unit tests for the environment and Q-learning agent.

## 1. Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 2. Train the agent

From the project root:

```bash
python train.py
```

This trains the agent for 50,000 episodes by default, saves the Q-table in
`models/`, writes episode statistics to `outputs/training_log.csv`, and
generates a training graph.

Change the number of episodes or seed:

```bash
python train.py --episodes 100000 --seed 42
```

## 3. Evaluate the trained agent

```bash
python evaluate.py --games 5000
```

The evaluation runs the greedy agent against a random opponent, alternating the
agent's starting mark.

## 4. Generate the analysis dashboard (for reports / presentations)

```bash
python analyze.py --games 2000
```

This loads the trained model and creates:

- `outputs/agent_analysis.png` - a multi-panel figure showing training progress,
  evaluation results, opening-move Q-values, Q-value distribution, expected
  value by game stage, key policy positions, and a greedy self-play example.
- `outputs/analysis_summary.txt` - key numbers and evaluation results.

Dashboard panels:

| Panel | What it shows |
|---|---|
| Training progress | Win/draw/loss rates and epsilon decay over training |
| Greedy agent vs random | Win/draw/loss percentages over evaluation games |
| Opening move Q-values | Learned value of each first move, with the best highlighted |
| Distribution of Q-values | Spread of all learned state-action values |
| Expected value by game stage | How the mean best Q-value changes as the board fills |
| Policy in key positions | Recommended moves after center, corner, and block scenarios |
| Greedy self-play example | A full game with numbered move order |

## 5. Interactive Pygame visualization

Watch two copies of the trained agent play:

```bash
python visualize.py --mode self --games 5
```

Play against the trained agent:

```bash
python visualize.py --mode human
```

Options:

```bash
python visualize.py --mode self --games 5 --delay 800
python visualize.py --mode self --no-q
```

### Controls

| Input | Action |
|---|---|
| `SPACE` | Pause / resume (self-play) |
| `N` | Next game (or exit after the last game) |
| `R` | Restart the current game |
| `Q` | Toggle Q-value heat overlay |
| `ESC` | Quit |
| Left click | Place your mark (human mode) |

In the interactive view, empty cells show the agent's Q-value for each legal
move. The recommended move is outlined in gold and labeled `BEST`. The side
panel lists the top legal moves, Q-table statistics, and the scoreboard.

A sample of the interactive view is included at `outputs/demo_screenshot.png`.

## 6. Run tests

```bash
python -m unittest discover -s tests -q
```

The test suite covers game rules (win, draw, illegal moves), Q-table
perspective canonicalization, greedy action selection, exploration, Q-learning
updates, epsilon decay, and model save/load.

## Project structure

```text
tic-tac-toe/
├── agent.py              # Q-learning agent and policy
├── environment.py        # Tic-Tac-Toe environment and game rules
├── train.py              # Training loop and metrics
├── evaluate.py           # Win/draw/loss evaluation
├── analyze.py            # Generates the visual analysis dashboard
├── visualize.py          # Interactive Pygame gameplay visualization
├── requirements.txt
├── models/               # Saved Q-table (created after training)
├── outputs/              # CSV, graphs, dashboard, and summary
└── tests/
    ├── test_game.py
    └── test_agent.py
```

## How the RL setup works

- **State:** the 9 board cells, represented as a tuple. Each cell is `0` (empty),
  `1` (X), or `-1` (O).
- **Action:** choose one of the currently empty cell indices (`0` through `8`).
- **Reward:** `+1` for a win, `0` for a draw, and `-1` for a loss.
- **Algorithm:** tabular Q-learning:

  ```text
  Q(s,a) <- Q(s,a) + alpha * [r + gamma * max_a' Q(s',a') - Q(s,a)]
  ```

- **Exploration:** epsilon-greedy. Early in training the agent explores more;
  epsilon gradually decays so it increasingly uses what it has learned.
- **Perspective canonicalization:** board states are stored from the learning
  agent's point of view, so the same Q-table works whether the agent is X or O.

The opponent is a random legal player during training. Training alternates
whether the learner is X or O to reduce first-player bias.

## Notes for your demonstration

1. Run `python train.py` first.
2. Show `outputs/training_progress.png` to explain learning over episodes.
3. Run `python analyze.py` and walk through `outputs/agent_analysis.png`:
   the agent reaches ~93% wins vs. random, its Q-values cluster near +1 for
   strong states, and the policy boards show correct blocking behavior.
4. Run `python visualize.py --mode self --games 5` to show the trained policy
   playing with live Q-value overlays.
5. Run `python visualize.py --mode human` for an interactive demonstration.

The training curve is noisy because the opponent is stochastic. A draw against
a random opponent is not a failure: Tic-Tac-Toe is a solved game, and the agent
is learning a policy rather than memorizing one fixed sequence.

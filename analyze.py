"""Generate a visual analysis dashboard for the trained Tic-Tac-Toe agent.

Produces:
    outputs/agent_analysis.png   - multi-panel figure for reports/presentations
    outputs/analysis_summary.txt - key numbers and evaluation results
"""
import argparse
import csv
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.patches import Circle, Rectangle

from agent import QLearningAgent
from environment import TicTacToe

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "q_table.pkl"
LOG_PATH = ROOT / "outputs" / "training_log.csv"
OUTPUT_DIR = ROOT / "outputs"

BG = "#151922"
PANEL = "#1d2330"
TEXT = "#f2f5fb"
MUTED = "#a9b4c7"
GRID = "#334055"
X_COLOR = "#5cb2ff"
O_COLOR = "#ffad5c"
GOLD = "#ffd166"
GOOD = "#4fd09a"
BAD = "#ff6b6b"
WARN = "#f6b85c"

Q_CMAP = LinearSegmentedColormap.from_list(
    "qvalue", ["#b33a3a", "#5b4a66", "#2a7f76", "#3fd39b"]
)


# ---------------------------------------------------------------------------
# Board drawing helpers
# ---------------------------------------------------------------------------
def draw_board(ax, state, q_values=None, title="", subtitle="",
               move_numbers=None, show_best=True, q_fontsize=10.0,
               best_fontsize=6.5, show_best_label=True, title_fontsize=11.0,
               mark_lw=5.0, mark_pad=0.25):
    """Draw a 3x3 board with optional Q-value heat overlay and move labels."""
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(2.5, -0.5)
    ax.set_aspect("equal")
    ax.axis("off")

    # Background and grid
    ax.add_patch(Rectangle((-0.5, -0.5), 3, 3, facecolor=PANEL,
                           edgecolor="none", zorder=0))
    for i in (1, 2):
        ax.plot([i - 0.5, i - 0.5], [-0.5, 2.5], color=GRID, lw=2.5, zorder=1)
        ax.plot([-0.5, 2.5], [i - 0.5, i - 0.5], color=GRID, lw=2.5, zorder=1)
    ax.add_patch(Rectangle((-0.5, -0.5), 3, 3, fill=False,
                           edgecolor=GRID, lw=3, zorder=6))

    if q_values:
        valid = [v for v in q_values.values()]
        vmin, vmax = min(valid), max(valid)
        if abs(vmax - vmin) < 1e-9:
            norm = Normalize(vmin=vmin - 0.5, vmax=vmax + 0.5)
        else:
            norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax) \
                if vmin < 0 < vmax else Normalize(vmin=vmin, vmax=vmax)

    best_action = max(q_values.items(), key=lambda kv: kv[1])[0] if q_values else None

    for action, value in enumerate(state):
        row, col = divmod(action, 3)
        if value == 0:
            if q_values and action in q_values:
                q = q_values[action]
                color = Q_CMAP(norm(q))
                ax.add_patch(Rectangle((col - 0.42, row - 0.42), 0.84, 0.84,
                                       facecolor=color, alpha=0.62,
                                       edgecolor="none", zorder=2))
                y_text = row + (0.10 if (show_best and show_best_label) else 0.0)
                ax.text(col, y_text, f"{q:+.2f}", ha="center", va="center",
                        color=TEXT, fontsize=q_fontsize, fontweight="bold",
                        zorder=4)
                if show_best and action == best_action:
                    ax.add_patch(Rectangle((col - 0.44, row - 0.44), 0.88, 0.88,
                                           fill=False, edgecolor=GOLD,
                                           lw=3, zorder=5))
                    if show_best_label:
                        ax.text(col, row + 0.29, "BEST", ha="center",
                                va="center", color=GOLD, fontsize=best_fontsize,
                                fontweight="bold", zorder=5)
        elif value == 1:
            ax.plot([col - mark_pad, col + mark_pad],
                    [row - mark_pad, row + mark_pad],
                    color=X_COLOR, lw=mark_lw, solid_capstyle="round", zorder=4)
            ax.plot([col + mark_pad, col - mark_pad],
                    [row + mark_pad, row - mark_pad],
                    color=X_COLOR, lw=mark_lw, solid_capstyle="round", zorder=4)
        else:
            ax.add_patch(Circle((col, row), mark_pad + 0.02, fill=False,
                                edgecolor=O_COLOR, lw=mark_lw, zorder=4))

        if move_numbers and action in move_numbers:
            ax.text(col - 0.40, row - 0.38, str(move_numbers[action]),
                    color=GOLD, fontsize=7.5, fontweight="bold",
                    ha="left", va="top", zorder=7)

    if title:
        ax.set_title(title, color=TEXT, fontsize=title_fontsize,
                     fontweight="bold", pad=22 if subtitle else 8)
    if subtitle:
        ax.text(0.5, 1.015, subtitle, transform=ax.transAxes, ha="center",
                va="bottom", color=MUTED, fontsize=8.5)


# ---------------------------------------------------------------------------
# Agent analysis
# ---------------------------------------------------------------------------
def evaluate_agent(agent, games=2000, seed=123):
    """Play the greedy agent against a random opponent, alternating sides."""
    rng = random.Random(seed)
    env = TicTacToe()
    results = {"win": 0, "draw": 0, "loss": 0}
    for game in range(games):
        env.reset()
        learner = 1 if game % 2 == 0 else -1
        player, done, winner = 1, False, 0
        while not done:
            legal = env.legal_actions()
            if player == learner:
                action = agent.choose_action(env.state(), legal, player=learner)
            else:
                action = rng.choice(legal)
            _, done, winner = env.step(action, player)
            player *= -1
        if winner == learner:
            results["win"] += 1
        elif winner == 0:
            results["draw"] += 1
        else:
            results["loss"] += 1
    return results


def greedy_self_play(agent, seed=7):
    """Return one full greedy self-play game with numbered moves."""
    old_rng = agent.rng
    agent.rng = random.Random(seed)
    env = TicTacToe()
    env.reset()
    player, done, winner = 1, False, 0
    moves = []
    while not done:
        action = agent.choose_action(env.state(), env.legal_actions(), player=player)
        moves.append((action, player))
        _, done, winner = env.step(action, player)
        player *= -1
    agent.rng = old_rng
    return env.state(), moves, winner


def q_values_for(agent, state, player=1):
    legal = [i for i, v in enumerate(state) if v == 0]
    return {a: agent.q_value(state, a, player=player) for a in legal}


def read_training_log(path):
    if not path.exists():
        return []
    rows = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append({
                "episode": int(row["episode"]),
                "win": float(row["win_rate"]),
                "draw": float(row["draw_rate"]),
                "loss": float(row["loss_rate"]),
                "epsilon": float(row["epsilon"]),
            })
    return rows


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------
def build_dashboard(agent, log_rows, results, games, out_path):
    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": PANEL,
        "savefig.facecolor": BG,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": GRID,
        "font.family": "DejaVu Sans",
    })

    fig = plt.figure(figsize=(16, 13.4))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.1, 1.0, 1.34],
                          hspace=0.40, wspace=0.30,
                          left=0.05, right=0.97, top=0.895, bottom=0.04)

    # ---- Training progress -------------------------------------------------
    ax_train = fig.add_subplot(gs[0, :2])
    if log_rows:
        ep = [r["episode"] for r in log_rows]
        win = [r["win"] * 100 for r in log_rows]
        draw = [r["draw"] * 100 for r in log_rows]
        loss = [r["loss"] * 100 for r in log_rows]
        eps = [r["epsilon"] for r in log_rows]
        ax_train.fill_between(ep, win, color=X_COLOR, alpha=0.18)
        ax_train.plot(ep, win, color=X_COLOR, lw=2.4, label="Win rate")
        ax_train.plot(ep, draw, color=O_COLOR, lw=2.0, label="Draw rate")
        ax_train.plot(ep, loss, color=BAD, lw=2.0, label="Loss rate")
        ax_train.set_ylim(0, 104)
        ax_train.set_xlabel("Training episode")
        ax_train.set_ylabel("Rate in reporting window (%)")
        ax_train.set_title("Training progress", fontsize=13, fontweight="bold",
                           loc="left", pad=12)
        ax_train.grid(alpha=0.22, color=GRID)
        ax_train.spines[["top", "right"]].set_visible(False)

        ax_eps = ax_train.twinx()
        ax_eps.plot(ep, eps, color=MUTED, lw=1.4, ls="--", alpha=0.85,
                    label="Epsilon")
        ax_eps.set_ylim(0, 1.05)
        ax_eps.set_ylabel("Epsilon (exploration)", color=MUTED)
        ax_eps.tick_params(axis="y", colors=MUTED)
        ax_eps.spines[["top"]].set_visible(False)
        ax_eps.spines[["right"]].set_color(GRID)

        lines = ax_train.get_lines() + ax_eps.get_lines()
        labels = [ln.get_label() for ln in lines]
        ax_train.legend(lines, labels, loc="center right", frameon=True,
                        facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT,
                        fontsize=9)
    else:
        ax_train.text(0.5, 0.5, "No training_log.csv found. Run train.py first.",
                      ha="center", va="center", transform=ax_train.transAxes)
        ax_train.axis("off")

    # ---- Evaluation bar chart ---------------------------------------------
    ax_eval = fig.add_subplot(gs[0, 2])
    keys = ["win", "draw", "loss"]
    counts = [results[k] for k in keys]
    pcts = [100.0 * c / max(games, 1) for c in counts]
    colors = [GOOD, WARN, BAD]
    bars = ax_eval.bar(["Win", "Draw", "Loss"], pcts, color=colors,
                       width=0.62, edgecolor="none")
    for bar, count, pct in zip(bars, counts, pcts):
        ax_eval.text(bar.get_x() + bar.get_width() / 2, pct + 2.5,
                     f"{pct:.1f}%\n({count:,})", ha="center", va="bottom",
                     color=TEXT, fontsize=9, fontweight="bold")
    ax_eval.set_ylim(0, 118)
    ax_eval.set_ylabel("Games (%)")
    ax_eval.set_title(f"Greedy agent vs random\n({games:,} evaluation games)",
                      fontsize=12, fontweight="bold", pad=12)
    ax_eval.grid(axis="y", alpha=0.22, color=GRID)
    ax_eval.spines[["top", "right"]].set_visible(False)

    # ---- Opening Q-value board --------------------------------------------
    ax_open = fig.add_subplot(gs[1, 0])
    empty = tuple([0] * 9)
    open_q = q_values_for(agent, empty, player=1)
    draw_board(ax_open, empty, q_values=open_q,
               title="Opening move Q-values",
               subtitle="Learned value of each first move (agent = X)")

    # ---- Distribution of Q-values -----------------------------------------
    ax_dist = fig.add_subplot(gs[1, 1])
    qvals = list(agent.q.values())
    ax_dist.hist(qvals, bins=36, color="#8b7cf6", edgecolor=BG, alpha=0.9)
    mean_q = float(np.mean(qvals)) if qvals else 0.0
    ax_dist.axvline(mean_q, color=GOLD, lw=2, ls="--",
                    label=f"Mean = {mean_q:+.3f}")
    ax_dist.axvline(0, color=MUTED, lw=1, alpha=0.5)
    ax_dist.set_title("Distribution of learned Q-values",
                      fontsize=12, fontweight="bold", pad=12)
    ax_dist.set_xlabel("Q-value")
    ax_dist.set_ylabel("Number of (state, action) pairs")
    ax_dist.grid(axis="y", alpha=0.22, color=GRID)
    ax_dist.legend(frameon=True, facecolor=PANEL, edgecolor=GRID,
                   labelcolor=TEXT, fontsize=9)
    ax_dist.spines[["top", "right"]].set_visible(False)

    # ---- Best Q-value by game stage ---------------------------------------
    ax_phase = fig.add_subplot(gs[1, 2])
    by_state = {}
    for (state_key, _action), value in agent.q.items():
        if state_key not in by_state or value > by_state[state_key]:
            by_state[state_key] = value
    stage_values = {}
    for state_key, value in by_state.items():
        occupied = sum(1 for v in state_key if v != 0)
        stage_values.setdefault(occupied, []).append(value)
    stages = sorted(stage_values)
    means = [float(np.mean(stage_values[s])) for s in stages]
    counts = [len(stage_values[s]) for s in stages]
    ax_phase.plot(stages, means, color=GOOD, lw=2.5, marker="o",
                  markersize=6, markerfacecolor=GOLD, markeredgecolor=BG)
    ax_phase.axhline(0, color=MUTED, lw=1, alpha=0.5, ls="--")
    for s, m, c in zip(stages, means, counts):
        ax_phase.annotate(f"n={c}", (s, m), textcoords="offset points",
                          xytext=(0, 10), ha="center", color=MUTED, fontsize=7.5)
    ax_phase.set_xticks(stages)
    ax_phase.set_title("Expected value by game stage",
                       fontsize=12, fontweight="bold", pad=12)
    ax_phase.set_xlabel("Marks already on the board")
    ax_phase.set_ylabel("Mean best Q-value")
    ax_phase.grid(alpha=0.22, color=GRID)
    ax_phase.spines[["top", "right"]].set_visible(False)

    # ---- Key positions -----------------------------------------------------
    pos_gs = gs[2, :2].subgridspec(2, 2, wspace=0.10, hspace=0.34)
    scenarios = [
        ("Policy: opening", tuple([0] * 9)),
        ("Policy: opponent took center", (0, 0, 0, 0, -1, 0, 0, 0, 0)),
        ("Policy: opponent took a corner", (-1, 0, 0, 0, 0, 0, 0, 0, 0)),
        ("Policy: must block a threat", (-1, -1, 0, 0, 1, 0, 0, 0, 0)),
    ]
    for idx, (label, state) in enumerate(scenarios):
        ax = fig.add_subplot(pos_gs[idx // 2, idx % 2])
        state = tuple(int(v) for v in state)
        qv = q_values_for(agent, state, player=1)
        best = max(qv, key=qv.get)
        draw_board(ax, state, q_values=qv, title=label,
                   subtitle=f"Agent (X) to move | best: cell {best + 1} "
                            f"(Q={qv[best]:+.2f})",
                   q_fontsize=7.5, show_best_label=False,
                   title_fontsize=10.0, mark_lw=3.5, mark_pad=0.22)

    # ---- Sample greedy self-play game -------------------------------------
    ax_game = fig.add_subplot(gs[2, 2])
    final_state, moves, winner = greedy_self_play(agent)
    numbers = {action: i + 1 for i, (action, _p) in enumerate(moves)}
    if winner == 1:
        outcome = "X wins"
    elif winner == -1:
        outcome = "O wins"
    else:
        outcome = "Draw"
    draw_board(ax_game, final_state, title="Greedy self-play example",
               subtitle=f"{len(moves)} moves, result: {outcome} "
                        f"(numbers show move order)",
               move_numbers=numbers, show_best=False)

    # ---- Titles and summary card ------------------------------------------
    states_learned = len(by_state)
    fig.suptitle("Tic-Tac-Toe Q-Learning Agent: Analysis Dashboard",
                 color=TEXT, fontsize=21, fontweight="bold", y=0.965)
    fig.text(0.05, 0.928,
             f"Tabular Q-learning  |  {len(agent.q):,} state-action values  |  "
             f"{states_learned:,} states visited  |  "
             f"alpha={agent.alpha}, gamma={agent.gamma}, "
             f"epsilon={agent.epsilon:.3f}",
             color=MUTED, fontsize=10.5, ha="left")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=165, bbox_inches="tight")
    plt.close(fig)


def write_summary(agent, results, games, out_path):
    states = {key[0] for key in agent.q}
    lines = [
        "Tic-Tac-Toe Q-Learning Agent - Analysis Summary",
        "=" * 50,
        f"State-action entries : {len(agent.q)}",
        f"Distinct states      : {len(states)}",
        f"Alpha / Gamma        : {agent.alpha} / {agent.gamma}",
        f"Epsilon              : {agent.epsilon:.4f}",
        "",
        f"Evaluation vs random opponent ({games} games):",
    ]
    for key in ("win", "draw", "loss"):
        count = results[key]
        lines.append(f"  {key.capitalize():<5}: {count:>5} "
                     f"({count / max(games, 1):.1%})")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=2000,
                        help="Evaluation games against random opponent")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise SystemExit("No trained model found. Run: python train.py")

    agent = QLearningAgent.load(MODEL_PATH)
    log_rows = read_training_log(LOG_PATH)
    results = evaluate_agent(agent, games=args.games, seed=args.seed)

    out_path = OUTPUT_DIR / "agent_analysis.png"
    build_dashboard(agent, log_rows, results, args.games, out_path)
    write_summary(agent, results, args.games,
                  OUTPUT_DIR / "analysis_summary.txt")

    print(f"Saved dashboard: {out_path}")
    print(f"Saved summary  : {OUTPUT_DIR / 'analysis_summary.txt'}")
    for key in ("win", "draw", "loss"):
        count = results[key]
        print(f"{key.capitalize():<5}: {count:>5} "
              f"({count / max(args.games, 1):.1%})")


if __name__ == "__main__":
    main()

"""Interactive Pygame visualization for the trained Tic-Tac-Toe agent.

Features:
- Self-play mode (agent vs agent) and human-vs-agent mode.
- Live Q-value overlay on every legal move, with the recommended move highlighted.
- Last-move and winning-line highlights.
- Side panel with the agent's top recommendations, Q-table stats and scoreboard.
- Keyboard controls: Q toggles Q-values, SPACE pauses, N advances, R restarts, ESC quits.
"""
import argparse
import random
from pathlib import Path

import pygame

from agent import QLearningAgent
from environment import TicTacToe, WIN_LINES

WIDTH, HEIGHT = 940, 700
BOARD_W, CELL = 600, 180
BOARD_TOP = 90
SIDEBAR_X, SIDEBAR_W = 622, 298

BG = (21, 25, 34)
PANEL = (29, 35, 48)
PANEL_EDGE = (50, 62, 82)
GRID = (220, 224, 232)
X_COLOR = (92, 178, 255)
O_COLOR = (255, 173, 92)
TEXT = (245, 246, 250)
MUTED = (170, 178, 192)
GOLD = (255, 209, 102)
GOOD = (79, 208, 154)
BAD = (255, 107, 107)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def lerp_color(c1, c2, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))


def legal_q_values(agent, state, player):
    legal = [i for i, v in enumerate(state) if v == 0]
    return {a: agent.q_value(state, a, player=player) for a in legal}


def winning_line(env):
    if env.winner not in (-1, 1):
        return None
    for line in WIN_LINES:
        if all(env.board[i] == env.winner for i in line):
            return line
    return None


def draw_q_overlay(screen, fonts, qvals, best_action):
    """Tint empty cells by relative Q-value and print the numeric Q-value."""
    if not qvals:
        return
    values = list(qvals.values())
    lo, hi = min(values), max(values)
    spread = hi - lo
    small = fonts["tiny"]

    for action, q in qvals.items():
        row, col = divmod(action, 3)
        if spread < 1e-9:
            color = (90, 110, 150)
        else:
            color = lerp_color((200, 75, 75), (60, 200, 140), (q - lo) / spread)
        overlay = pygame.Surface((CELL - 14, CELL - 14), pygame.SRCALPHA)
        overlay.fill((*color, 105))
        ox, oy = col * CELL + 7, BOARD_TOP + row * CELL + 7
        screen.blit(overlay, (ox, oy))

        label = small.render(f"{q:+.2f}", True, TEXT)
        screen.blit(label, label.get_rect(center=(col * CELL + CELL // 2,
                                                  BOARD_TOP + row * CELL + CELL // 2)))

        if action == best_action:
            pygame.draw.rect(screen, GOLD,
                             (col * CELL + 9, BOARD_TOP + row * CELL + 9,
                              CELL - 18, CELL - 18), 3, border_radius=10)
            tag = fonts["micro"].render("BEST", True, GOLD)
            screen.blit(tag, (col * CELL + 20, BOARD_TOP + row * CELL + 18))


def draw(screen, fonts, agent, env, message, mode, player=None,
         show_q=True, last_action=None, scores=None, hint="") -> None:
    screen.fill(BG)

    title = fonts["title"].render("Tic-Tac-Toe | Q-Learning Agent", True, TEXT)
    screen.blit(title, title.get_rect(center=(BOARD_W // 2, 36)))
    sub = fonts["small"].render(mode, True, MUTED)
    screen.blit(sub, sub.get_rect(center=(BOARD_W // 2, 66)))

    # Board background
    board_rect = pygame.Rect(0, BOARD_TOP, BOARD_W, 3 * CELL)
    pygame.draw.rect(screen, PANEL, board_rect)

    qvals = {}
    if show_q and not env.done and player in (-1, 1):
        qvals = legal_q_values(agent, env.state(), player)
    best_action = max(qvals, key=qvals.get) if qvals else None
    if qvals:
        draw_q_overlay(screen, fonts, qvals, best_action)

    # Grid lines
    for i in (1, 2):
        pygame.draw.line(screen, GRID, (i * CELL, BOARD_TOP),
                         (i * CELL, BOARD_TOP + 3 * CELL), 5)
        pygame.draw.line(screen, GRID, (0, BOARD_TOP + i * CELL),
                         (BOARD_W, BOARD_TOP + i * CELL), 5)

    # Marks
    for index, value in enumerate(env.board):
        if value == 0:
            continue
        row, col = divmod(index, 3)
        cx, cy = col * CELL + CELL // 2, BOARD_TOP + row * CELL + CELL // 2
        if value == 1:
            pad = 46
            pygame.draw.line(screen, X_COLOR, (cx - pad, cy - pad),
                             (cx + pad, cy + pad), 12)
            pygame.draw.line(screen, X_COLOR, (cx + pad, cy - pad),
                             (cx - pad, cy + pad), 12)
        else:
            pygame.draw.circle(screen, O_COLOR, (cx, cy), 58, 12)

    # Last-move highlight
    if last_action is not None and not env.done:
        row, col = divmod(last_action, 3)
        pygame.draw.rect(screen, (255, 255, 255),
                         (col * CELL + 6, BOARD_TOP + row * CELL + 6,
                          CELL - 12, CELL - 12), 2, border_radius=8)

    # Winning line highlight
    line = winning_line(env)
    if line is not None:
        points = []
        for index in line:
            row, col = divmod(index, 3)
            points.append((col * CELL + CELL // 2,
                           BOARD_TOP + row * CELL + CELL // 2))
        pygame.draw.line(screen, GOLD, points[0], points[2], 8)
        for p in points:
            pygame.draw.circle(screen, GOLD, p, 7)

    # Footer message
    label = fonts["small"].render(message, True, TEXT)
    screen.blit(label, label.get_rect(center=(BOARD_W // 2, 664)))

    draw_sidebar(screen, fonts, agent, env, player, show_q, qvals,
                 best_action, scores, hint)


def draw_sidebar(screen, fonts, agent, env, player, show_q, qvals,
                 best_action, scores, hint):
    x = SIDEBAR_X
    panel = pygame.Rect(x, 22, SIDEBAR_W, 656)
    pygame.draw.rect(screen, PANEL, panel, border_radius=16)
    pygame.draw.rect(screen, PANEL_EDGE, panel, 1, border_radius=16)

    tx = x + 20
    y = 40
    header = fonts["sidebar"].render("AI INSIGHTS", True, GOLD)
    screen.blit(header, (tx, y))
    y += 34

    def line(text, color=TEXT, font_key="small", gap=25):
        nonlocal y
        surf = fonts[font_key].render(text, True, color)
        screen.blit(surf, (tx, y))
        y += gap

    line(f"Q-table entries: {len(agent.q):,}", MUTED, "tiny", 20)
    line(f"Alpha {agent.alpha}  |  Gamma {agent.gamma}", MUTED, "tiny", 20)
    line(f"Epsilon {agent.epsilon:.3f}  |  Q-overlay {'ON' if show_q else 'OFF'}",
         MUTED, "tiny", 30)

    if env.done:
        if env.winner == 1:
            status, color = "Game over: X wins", X_COLOR
        elif env.winner == -1:
            status, color = "Game over: O wins", O_COLOR
        else:
            status, color = "Game over: Draw", TEXT
        line(status, color, "sidebar", 34)
        line("Press R for a new game", MUTED, "tiny", 24)
    else:
        if player == 1:
            turn = "X to move"
        elif player == -1:
            turn = "O to move"
        else:
            turn = ""
        if turn:
            line(turn, X_COLOR if player == 1 else O_COLOR, "sidebar", 34)
        else:
            y += 34

        if qvals:
            best_q = qvals[best_action]
            line(f"Recommended: cell {best_action + 1} ({best_q:+.2f})",
                 GOLD, "small", 26)
            line("Legal moves (Q-value):", MUTED, "tiny", 22)
            ranked = sorted(qvals.items(), key=lambda kv: kv[1], reverse=True)
            for action, q in ranked[:4]:
                color = GOOD if q > 0.3 else (BAD if q < -0.3 else TEXT)
                row, col = divmod(action, 3)
                line(f"  cell {action + 1} (r{row + 1},c{col + 1}): {q:+.2f}",
                     color, "tiny", 20)
            if len(ranked) > 4:
                line(f"  ... +{len(ranked) - 4} more", MUTED, "tiny", 20)
        else:
            line("Q-values hidden (press Q)", MUTED, "tiny", 24)

    y += 10
    line("SCOREBOARD", GOLD, "tiny", 24)
    if scores:
        for label, key, color in scores["rows"]:
            line(f"  {label:<8} {scores[key]:>4}", color, "tiny", 21)
    else:
        line("  No games finished yet", MUTED, "tiny", 21)

    # Controls below the scoreboard
    controls = [
        ("SPACE", "pause / resume"),
        ("N", "next game"),
        ("R", "restart game"),
        ("Q", "toggle Q overlay"),
        ("ESC", "quit"),
    ]
    cy = y + 8
    header_surf = fonts["tiny"].render("CONTROLS", True, GOLD)
    screen.blit(header_surf, (tx, cy))
    cy += 24
    for key, desc in controls:
        key_surf = fonts["tiny"].render(f"{key:<6}", True, TEXT)
        desc_surf = fonts["tiny"].render(desc, True, MUTED)
        screen.blit(key_surf, (tx, cy))
        screen.blit(desc_surf, (tx + 58, cy))
        cy += 21


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------
def load_agent():
    path = Path(__file__).resolve().parent / "models" / "q_table.pkl"
    if not path.exists():
        raise SystemExit("No trained model found. Run: python train.py")
    return QLearningAgent.load(path)


def make_fonts():
    return {
        "title": pygame.font.SysFont("arial", 28, bold=True),
        "sidebar": pygame.font.SysFont("arial", 20, bold=True),
        "small": pygame.font.SysFont("arial", 18),
        "tiny": pygame.font.SysFont("arial", 14),
        "micro": pygame.font.SysFont("arial", 11, bold=True),
    }


def self_play(agent, games, delay=650, show_q=True):
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Trained RL agents playing Tic-Tac-Toe")
    clock = pygame.time.Clock()
    fonts = make_fonts()
    env = TicTacToe()
    game_no, player = 1, 1
    done, winner = False, 0
    paused, last_move, last_action = False, pygame.time.get_ticks(), None
    finished_at = None
    scored = False
    counts = {"x": 0, "o": 0, "draw": 0}
    scores = {
        "x": 0, "o": 0, "draw": 0,
        "rows": [("X wins", "x", X_COLOR), ("O wins", "o", O_COLOR),
                 ("Draws", "draw", TEXT)],
    }
    message = "X (blue) vs O (orange)"
    running = True

    def start_game():
        nonlocal env, player, done, winner, last_action, last_move
        nonlocal finished_at, scored, message
        env = TicTacToe()
        player, done, winner = 1, False, 0
        last_action, last_move = None, pygame.time.get_ticks()
        finished_at, scored = None, False
        message = f"Game {game_no}/{games}: X vs O"

    start_game()

    while running:
        now = pygame.time.get_ticks()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_q:
                    show_q = not show_q
                elif event.key == pygame.K_r:
                    start_game()
                elif event.key == pygame.K_n:
                    if game_no >= games:
                        running = False
                    else:
                        game_no += 1
                        start_game()

        if not paused and not done and now - last_move > delay:
            action = agent.choose_action(env.state(), env.legal_actions(),
                                         player=player)
            _, done, winner = env.step(action, player)
            last_action, last_move = action, now
            player *= -1
            if done:
                if winner == 1:
                    message = f"Game {game_no}: X wins"
                    counts["x"] += 1
                elif winner == -1:
                    message = f"Game {game_no}: O wins"
                    counts["o"] += 1
                else:
                    message = f"Game {game_no}: Draw"
                    counts["draw"] += 1
                scored = True
                finished_at = now
        elif done and not paused:
            if finished_at is None:
                finished_at = now
            if now - finished_at > 1800:
                if game_no < games:
                    game_no += 1
                    start_game()
                else:
                    message = "Finished! Press N to exit or R to replay"

        if paused and not done:
            display_message = "PAUSED"
        else:
            display_message = message

        scores["x"], scores["o"], scores["draw"] = (
            counts["x"], counts["o"], counts["draw"])
        draw(screen, fonts, agent, env, display_message,
             f"Self-play | Game {game_no}/{games}",
             player=None if done else player, show_q=show_q,
             last_action=last_action, scores=scores)
        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


def human_play(agent, show_q=True):
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Play Tic-Tac-Toe against the trained RL agent")
    clock = pygame.time.Clock()
    fonts = make_fonts()
    env = TicTacToe()
    human, ai = 1, -1  # Human is X, trained agent is O.
    message = "Your turn: click an empty square"
    ai_turn = False
    last_action = None
    scored = False
    counts = {"human": 0, "agent": 0, "draw": 0}
    scores = {
        "human": 0, "agent": 0, "draw": 0,
        "rows": [("You (X)", "human", X_COLOR), ("Agent (O)", "agent", O_COLOR),
                 ("Draws", "draw", TEXT)],
    }
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_q:
                    show_q = not show_q
                elif event.key == pygame.K_r:
                    env.reset()
                    ai_turn, scored, last_action = False, False, None
                    message = "New game. You are X (blue)."
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                x, y = event.pos
                if (x < BOARD_W and BOARD_TOP <= y < BOARD_TOP + 3 * CELL
                        and not env.done and not ai_turn):
                    col, row = x // CELL, (y - BOARD_TOP) // CELL
                    action = int(row * 3 + col)
                    if action in env.legal_actions():
                        _, done, winner = env.step(action, human)
                        last_action = action
                        if done:
                            scored = True
                            if winner == human:
                                message = "You win!"
                                counts["human"] += 1
                            else:
                                message = "Draw!"
                                counts["draw"] += 1
                        else:
                            ai_turn = True
                            message = "Agent is thinking..."

        if ai_turn and not env.done:
            pygame.time.wait(300)
            action = agent.choose_action(env.state(), env.legal_actions(),
                                         player=ai)
            _, done, winner = env.step(action, ai)
            last_action = action
            ai_turn = False
            if done:
                scored = True
                if winner == ai:
                    message = "Agent wins!"
                    counts["agent"] += 1
                else:
                    message = "Draw!"
                    counts["draw"] += 1
            else:
                message = "Your turn: click an empty square"

        if env.done and not scored:
            scored = True

        scores["human"], scores["agent"], scores["draw"] = (
            counts["human"], counts["agent"], counts["draw"])
        player = None if env.done else (ai if ai_turn else human)
        hint = "Blue = you (X), orange = agent (O)"
        draw(screen, fonts, agent, env, message,
             "Human vs trained agent | Q shows policy hints",
             player=player, show_q=show_q, last_action=last_action,
             scores=scores, hint=hint)
        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["self", "human"], default="self")
    parser.add_argument("--games", type=int, default=5)
    parser.add_argument("--delay", type=int, default=650,
                        help="Delay between moves in self-play (ms)")
    parser.add_argument("--no-q", action="store_true",
                        help="Start with the Q-value overlay hidden")
    args = parser.parse_args()
    trained_agent = load_agent()
    if args.mode == "self":
        self_play(trained_agent, max(1, args.games),
                  delay=max(50, args.delay), show_q=not args.no_q)
    else:
        human_play(trained_agent, show_q=not args.no_q)

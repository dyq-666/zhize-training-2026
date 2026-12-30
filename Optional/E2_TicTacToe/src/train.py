#!/usr/bin/env python3
"""在三子棋中训练 Q-learning 智能体（X 先手，对手 O 随机）。"""

from __future__ import annotations

import csv
import json
import random
from collections import deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from q_agent import QAgent
from tictactoe_env import (
    X,
    O,
    get_legal_actions,
    get_winner,
    is_draw,
    make_move,
    new_board,
)

EPISODES = 50_000
WINDOW = 1_000
RECORD_EVERY = 1_000

ALPHA = 0.1
GAMMA = 0.95
EPSILON_START = 1.0
MIN_EPSILON = 0.05
DECAY_RATE = 0.9999
AGENT_SEED = 42
OPPONENT_SEED = 2026

ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "results"
MODELS_DIR = ROOT_DIR / "models"


def train() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    agent = QAgent(
        alpha=ALPHA,
        gamma=GAMMA,
        epsilon=EPSILON_START,
        seed=AGENT_SEED,
    )
    opponent_rng = random.Random(OPPONENT_SEED)
    recent_outcomes: deque[str] = deque(maxlen=WINDOW)
    rows = []

    for episode in range(1, EPISODES + 1):
        board = new_board()

        while True:
            state = tuple(board)
            legal_actions = get_legal_actions(board)

            action = agent.choose_action(state, legal_actions, explore=True)
            board_after_x = make_move(board, action, X)

            if get_winner(board_after_x) == X:
                agent.update(state, action, 1.0, done=True)
                recent_outcomes.append("win")
                break

            if is_draw(board_after_x):
                agent.update(state, action, 0.0, done=True)
                recent_outcomes.append("draw")
                break

            o_legal = get_legal_actions(board_after_x)
            o_action = opponent_rng.choice(o_legal)
            board_after_o = make_move(board_after_x, o_action, O)

            if get_winner(board_after_o) == O:
                agent.update(state, action, -1.0, done=True)
                recent_outcomes.append("loss")
                break

            if is_draw(board_after_o):
                agent.update(state, action, 0.0, done=True)
                recent_outcomes.append("draw")
                break

            next_state = tuple(board_after_o)
            next_legal = get_legal_actions(board_after_o)
            agent.update(
                state,
                action,
                0.0,
                next_state=next_state,
                next_legal_actions=next_legal,
                done=False,
            )
            board = board_after_o

        agent.decay_epsilon(DECAY_RATE, MIN_EPSILON)

        if episode % RECORD_EVERY == 0:
            wins = recent_outcomes.count("win")
            draws = recent_outcomes.count("draw")
            losses = recent_outcomes.count("loss")
            total = len(recent_outcomes)
            rows.append(
                {
                    "episode": episode,
                    "win_rate": wins / total,
                    "draw_rate": draws / total,
                    "loss_rate": losses / total,
                    "epsilon": agent.epsilon,
                }
            )

    model_path = MODELS_DIR / "q_table.json"
    agent.save(model_path)

    metrics_path = RESULTS_DIR / "metrics.csv"
    with metrics_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["episode", "win_rate", "draw_rate", "loss_rate", "epsilon"],
        )
        writer.writeheader()
        writer.writerows(rows)

    episodes = [row["episode"] for row in rows]
    plt.figure(figsize=(9, 5))
    plt.plot(episodes, [row["win_rate"] for row in rows], label="Win rate")
    plt.plot(episodes, [row["draw_rate"] for row in rows], label="Draw rate")
    plt.plot(episodes, [row["loss_rate"] for row in rows], label="Loss rate")
    plt.xlabel("Training episodes")
    plt.ylabel("Rate in last 1000 episodes")
    plt.title("Tic-tac-toe Q-learning (X vs random O)")
    plt.ylim(0, 1)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    curve_path = RESULTS_DIR / "train_curve.png"
    plt.savefig(curve_path, dpi=150)
    plt.close()

    summary = {
        "episodes": EPISODES,
        "states_in_q_table": len(agent.q_table),
        "last_window": rows[-1],
        "model_path": str(model_path),
        "metrics_path": str(metrics_path),
        "curve_path": str(curve_path),
    }
    summary_path = RESULTS_DIR / "training_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"episodes: {EPISODES}")
    print(f"states in Q table: {len(agent.q_table)}")
    print(f"last 1000 games: {rows[-1]}")
    print(f"saved model: {model_path}")
    print(f"saved metrics: {metrics_path}")
    print(f"saved curve: {curve_path}")


if __name__ == "__main__":
    train()
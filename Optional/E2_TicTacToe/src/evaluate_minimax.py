#!/usr/bin/env python3
"""Q-learning X 对完美 minimax O 的正式评测。"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from minimax import choose_optimal_action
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

N_GAMES = 1_000
MINIMAX_SEED = 98765
AGENT_SEED = 54321

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT_DIR / "models" / "q_table.json"
RESULT_PATH = ROOT_DIR / "results" / "evaluation_minimax.json"


def play_one_game(agent: QAgent, opponent_rng: random.Random):
    """智能体执 X 先手，minimax 执 O 后手。"""
    board = new_board()
    moves = 0

    while True:
        action = agent.choose_action(
            tuple(board),
            get_legal_actions(board),
            explore=False,
        )
        board = make_move(board, action, X)
        moves += 1

        if get_winner(board) == X:
            return "win", moves
        if is_draw(board):
            return "draw", moves

        o_action = choose_optimal_action(board, O, rng=opponent_rng)
        board = make_move(board, o_action, O)
        moves += 1

        if get_winner(board) == O:
            return "loss", moves
        if is_draw(board):
            return "draw", moves


def main() -> None:
    agent = QAgent.load(MODEL_PATH)
    agent.rng = random.Random(AGENT_SEED)
    opponent_rng = random.Random(MINIMAX_SEED)

    outcomes = Counter()
    total_moves = 0

    for _ in range(N_GAMES):
        result, moves = play_one_game(agent, opponent_rng)
        outcomes[result] += 1
        total_moves += moves

    summary = {
        "games": N_GAMES,
        "agent_seed": AGENT_SEED,
        "opponent_seed": MINIMAX_SEED,
        "opponent": "minimax_perfect",
        "agent_explore": False,
        "wins": outcomes["win"],
        "draws": outcomes["draw"],
        "losses": outcomes["loss"],
        "win_rate": outcomes["win"] / N_GAMES,
        "draw_rate": outcomes["draw"] / N_GAMES,
        "loss_rate": outcomes["loss"] / N_GAMES,
        "average_moves": total_moves / N_GAMES,
    }

    RESULT_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"games: {N_GAMES}")
    print(f"wins: {outcomes['win']}")
    print(f"draws: {outcomes['draw']}")
    print(f"losses: {outcomes['loss']}")
    print(f"win_rate: {summary['win_rate']:.4f}")
    print(f"draw_rate: {summary['draw_rate']:.4f}")
    print(f"loss_rate: {summary['loss_rate']:.4f}")
    print(f"average_moves: {summary['average_moves']:.2f}")
    print(f"saved: {RESULT_PATH}")


if __name__ == "__main__":
    main()
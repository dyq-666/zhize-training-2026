#!/usr/bin/env python3
"""井字棋完美对手：用极小化极大搜索选择最优落子。"""

from __future__ import annotations

import random
from functools import lru_cache

from tictactoe_env import (
    EMPTY,
    O,
    X,
    get_legal_actions,
    get_winner,
    is_draw,
    make_move,
)


@lru_cache(maxsize=None)
def minimax_value(state: tuple[int, ...], player: int) -> int:
    """
    返回当前局面的绝对分数，从 X 的视角计算：
        X 胜 = +1
        O 胜 = -1
        平局 = 0
    player 表示当前轮到谁走。
    """
    board = list(state)
    winner = get_winner(board)

    if winner == X:
        return 1
    if winner == O:
        return -1
    if is_draw(board):
        return 0

    actions = get_legal_actions(board)

    if player == X:
        return max(
            minimax_value(tuple(make_move(board, action, X)), O)
            for action in actions
        )
    return min(
        minimax_value(tuple(make_move(board, action, O)), X)
        for action in actions
    )


def choose_optimal_action(board, player: int, rng: random.Random | None = None) -> int:
    """在所有最优落子中选择一个；未传 rng 时取第一个。"""
    if player not in (X, O):
        raise ValueError("player 必须是 X 或 O")

    steps = []
    for action in get_legal_actions(board):
        next_board = make_move(board, action, player)
        value = minimax_value(tuple(next_board), -player)
        steps.append((value, action))

    if player == X:
        best_value = max(value for value, _ in steps)
    else:
        best_value = min(value for value, _ in steps)

    best_actions = [
        action for value, action in steps if value == best_value
    ]
    return rng.choice(best_actions) if rng is not None else best_actions[0]


def self_test() -> None:
    # X 可以一步获胜：下在 2 号位置
    board_x_win = [X, X, EMPTY, O, O, EMPTY, EMPTY, EMPTY, EMPTY]
    assert choose_optimal_action(board_x_win, X) == 2

    # O 必须挡住 X 顶行的威胁：下在 2 号位置
    board_block = [X, X, EMPTY, EMPTY, O, EMPTY, EMPTY, EMPTY, EMPTY]
    assert choose_optimal_action(board_block, O) == 2

    # O 有必胜落子：不要求必须是某一个位置，
    # 而是验证选出的动作在 minimax 下确实保证 O 获胜。
    board_o_win = [O, X, X, EMPTY, O, EMPTY, EMPTY, EMPTY, EMPTY]
    chosen = choose_optimal_action(board_o_win, O)
    value = minimax_value(
        tuple(make_move(board_o_win, chosen, O)),
        X,
    )
    assert value == -1

    print("minimax tests passed")


if __name__ == "__main__":
    self_test()
#!/usr/bin/env python3
"""三子棋（井字棋）棋盘环境：只负责规则，不包含强化学习算法。"""

from __future__ import annotations

EMPTY = 0
X = 1
O = -1

WIN_LINES = (
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6),
)


def new_board() -> list[int]:
    """返回一个空的 3x3 棋盘，用长度为 9 的列表表示。"""
    return [EMPTY] * 9


def get_legal_actions(board: list[int]) -> list[int]:
    """返回所有空格的位置。"""
    return [index for index, value in enumerate(board) if value == EMPTY]


def is_legal_action(board: list[int], action: int) -> bool:
    """判断动作是否合法。"""
    return isinstance(action, int) and 0 <= action < 9 and board[action] == EMPTY


def make_move(board: list[int], action: int, player: int) -> list[int]:
    """返回落子后的新棋盘；不修改原棋盘。"""
    if player not in (X, O):
        raise ValueError("player 必须是 X 或 O")
    if not is_legal_action(board, action):
        raise ValueError(f"非法动作：{action}")
    next_board = board.copy()
    next_board[action] = player
    return next_board


def get_winner(board: list[int]) -> int:
    """返回赢家 X/O；无人获胜时返回 EMPTY。"""
    for a, b, c in WIN_LINES:
        if board[a] != EMPTY and board[a] == board[b] == board[c]:
            return board[a]
    return EMPTY


def is_draw(board: list[int]) -> bool:
    """棋盘已满且无人获胜时为平局。"""
    return get_winner(board) == EMPTY and EMPTY not in board


def is_terminal(board: list[int]) -> bool:
    """已经获胜或平局时，游戏结束。"""
    return get_winner(board) != EMPTY or EMPTY not in board


def print_board(board: list[int]) -> None:
    """在终端打印棋盘。"""
    symbols = {EMPTY: ".", X: "X", O: "O"}
    for row in range(3):
        cells = [symbols[board[row * 3 + col]] for col in range(3)]
        print(" ".join(cells))


def self_test() -> None:
    """用固定局面检查游戏规则。"""
    board = new_board()
    assert board == [0] * 9
    assert get_legal_actions(board) == list(range(9))

    # X 占据顶行：0,1,2
    top_row_x = [X, X, X, O, O, EMPTY, EMPTY, EMPTY, EMPTY]
    assert get_winner(top_row_x) == X
    assert is_terminal(top_row_x)
    assert not is_draw(top_row_x)

    # O 占据主对角线：0,4,8
    diagonal_o = [O, X, X, EMPTY, O, X, EMPTY, EMPTY, O]
    assert get_winner(diagonal_o) == O

    # 下满且没有人获胜
    draw_board = [X, O, X, X, O, O, O, X, X]
    assert get_winner(draw_board) == EMPTY
    assert is_draw(draw_board)
    assert is_terminal(draw_board)

    # make_move 不修改原棋盘，并拒绝落在已占用位置
    board = new_board()
    next_board = make_move(board, 4, X)
    assert board[4] == EMPTY
    assert next_board[4] == X
    try:
        make_move(next_board, 4, O)
    except ValueError:
        pass
    else:
        raise AssertionError("占用位置应该被拒绝")

    print_board(draw_board)
    print("environment tests passed")


if __name__ == "__main__":
    self_test()
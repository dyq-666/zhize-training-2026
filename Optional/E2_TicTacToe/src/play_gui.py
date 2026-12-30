#!/usr/bin/env python3
"""Tkinter 人机对弈：Q-learning AI 执 X 先手，人执 O。"""

from __future__ import annotations

import random
import tkinter as tk
from pathlib import Path

from q_agent import QAgent
from tictactoe_env import (
    EMPTY,
    O,
    X,
    get_legal_actions,
    get_winner,
    is_draw,
    make_move,
    new_board,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT_DIR / "models" / "q_table.json"
AGENT_SEED = 54321


class TicTacToeGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Tic-Tac-Toe: Q-learning AI (X) vs You (O)")
        self.root.resizable(False, False)

        self.agent = QAgent.load(MODEL_PATH)
        self.agent.rng = random.Random(AGENT_SEED)

        self.scores = {"ai": 0, "you": 0, "draw": 0}
        self.after_id = None
        self.board = new_board()
        self.game_over = False
        self.human_turn = False

        frame = tk.Frame(self.root, padx=12, pady=12)
        frame.pack()

        self.buttons = []
        for index in range(9):
            button = tk.Button(
                frame,
                text="",
                font=("Arial", 28, "bold"),
                width=4,
                height=2,
                command=lambda i=index: self.human_move(i),
            )
            button.grid(row=index // 3, column=index % 3, padx=3, pady=3)
            self.buttons.append(button)

        self.status = tk.Label(
            self.root,
            text="",
            font=("Arial", 14, "bold"),
        )
        self.status.pack(pady=(0, 6))

        self.score_label = tk.Label(self.root, text="", font=("Arial", 11))
        self.score_label.pack()

        tk.Button(
            self.root,
            text="New Game",
            font=("Arial", 11),
            command=self.new_game,
        ).pack(pady=10)

        self.new_game()

    def update_score(self) -> None:
        self.score_label.config(
            text=(
                f"AI (X): {self.scores['ai']}    "
                f"You (O): {self.scores['you']}    "
                f"Draw: {self.scores['draw']}"
            )
        )

    def new_game(self) -> None:
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None

        self.board = new_board()
        self.game_over = False
        self.human_turn = False

        for button in self.buttons:
            button.config(text="", state="normal", fg="black")

        self.status.config(text="AI is thinking...")
        self.update_score()
        self.after_id = self.root.after(400, self.ai_move)

    def ai_move(self) -> None:
        self.after_id = None
        if self.game_over:
            return

        legal = get_legal_actions(self.board)
        action = self.agent.choose_action(
            tuple(self.board),
            legal,
            explore=False,
        )
        self.board = make_move(self.board, action, X)
        self.buttons[action].config(text="X", state="disabled", fg="#1f4e9c")

        if self.check_game_over():
            return

        self.human_turn = True
        self.status.config(text="Your turn (O)")

    def human_move(self, index: int) -> None:
        if self.game_over or not self.human_turn:
            return
        if self.board[index] != EMPTY:
            return

        self.board = make_move(self.board, index, O)
        self.buttons[index].config(text="O", state="disabled", fg="#2e8b57")

        if self.check_game_over():
            return

        self.human_turn = False
        self.status.config(text="AI is thinking...")
        self.after_id = self.root.after(350, self.ai_move)

    def check_game_over(self) -> bool:
        winner = get_winner(self.board)

        if winner == X:
            self.game_over = True
            self.scores["ai"] += 1
            self.status.config(text="AI wins!")
        elif winner == O:
            self.game_over = True
            self.scores["you"] += 1
            self.status.config(text="You win!")
        elif is_draw(self.board):
            self.game_over = True
            self.scores["draw"] += 1
            self.status.config(text="Draw!")

        if self.game_over:
            self.update_score()
            for button in self.buttons:
                if button["text"] == "":
                    button.config(state="disabled")
            return True

        return False


def main() -> None:
    root = tk.Tk()
    TicTacToeGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
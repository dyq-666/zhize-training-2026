#!/usr/bin/env python3
"""表格型 Q-learning 智能体：不依赖第三方强化学习库。"""

from __future__ import annotations

import json
import random
from pathlib import Path


class QAgent:
    def __init__(
        self,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        seed: int | None = None,
    ):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = random.Random(seed)
        self.q_table: dict[tuple[int, ...], list[float]] = {}

    def q_values(self, state) -> list[float]:
        """取得某个局面的 9 个动作价值，第一次见到时初始化为 0。"""
        key = tuple(state)
        if key not in self.q_table:
            self.q_table[key] = [0.0] * 9
        return self.q_table[key]

    def _best_actions(self, state, legal_actions):
        values = self.q_values(state)
        best_value = max(values[action] for action in legal_actions)
        return [
            action
            for action in legal_actions
            if values[action] == best_value
        ]

    def choose_action(self, state, legal_actions, explore=True):
        """ε-greedy 选择动作。"""
        if not legal_actions:
            raise ValueError("当前没有合法动作")

        if explore and self.rng.random() < self.epsilon:
            return self.rng.choice(legal_actions)

        best_actions = self._best_actions(state, legal_actions)
        return self.rng.choice(best_actions)

    def update(
        self,
        state,
        action,
        reward,
        next_state=None,
        next_legal_actions=(),
        done=False,
    ):
        """用一步经验更新 Q 值，返回本次 TD 目标。"""
        values = self.q_values(state)

        if done:
            target = reward
        else:
            next_values = self.q_values(next_state)
            target = reward + self.gamma * max(
                next_values[a] for a in next_legal_actions
            )

        values[action] += self.alpha * (target - values[action])
        return target

    def decay_epsilon(self, decay_rate, min_epsilon=0.05):
        self.epsilon = max(min_epsilon, self.epsilon * decay_rate)

    def save(self, path):
        data = {
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "q_table": [
                {"state": list(state), "values": values}
                for state, values in self.q_table.items()
            ],
        }
        Path(path).write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        agent = cls(
            alpha=data["alpha"],
            gamma=data["gamma"],
            epsilon=data["epsilon"],
        )
        for item in data["q_table"]:
            agent.q_table[tuple(item["state"])] = [
                float(value) for value in item["values"]
            ]
        return agent


def self_test():
    state = tuple([0] * 9)
    legal = list(range(9))
    agent = QAgent(alpha=0.5, gamma=0.9, epsilon=0.0)

    # 一步获胜：target = reward = 1，Q[4] 从 0 更新到 0.5
    agent.update(state, 4, 1.0, done=True)
    assert agent.q_values(state)[4] == 0.5

    # 训练结束后探索率为 0，只能选 Q 值最高的合法动作
    action = agent.choose_action(state, legal, explore=False)
    assert action == 4

    # 已占用的位置不会出现在 legal_actions 中
    next_state = list(state)
    next_state[4] = 1
    remaining = [i for i in range(9) if next_state[i] == 0]
    assert len(remaining) == 8
    assert 4 not in remaining

    print("q_agent tests passed")


if __name__ == "__main__":
    self_test()
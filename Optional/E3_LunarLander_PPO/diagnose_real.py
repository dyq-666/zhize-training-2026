#!/usr/bin/env python3
from __future__ import annotations

from collections import Counter

import numpy as np
from gymnasium.envs.box2d.lunar_lander import SCALE, VIEWPORT_W
from stable_baselines3 import PPO

from agent_ppo.conf.conf import Config
from agent_ppo.workflow.env_factory import REAL_ENV_MODE, make_lunarlander_env

RUN_ID = 1
EPISODES = 100


def main() -> None:
    run_name = f"{Config.ENV_ID}-real_{RUN_ID}"
    model_path = Config.LOG_FOLDER / Config.ALGO / run_name / "best_model.zip"

    model = PPO.load(
        str(model_path),
        custom_objects={
            "learning_rate": 0.0,
            "lr_schedule": lambda _: 0.0,
            "clip_range": lambda _: 0.0,
        },
        device="cpu",
    )

    half_width = VIEWPORT_W / SCALE / 2
    failure_counts: Counter[str] = Counter()
    completed = 0
    completed_scores = []

    for episode in range(EPISODES):
        env = make_lunarlander_env(env_mode=REAL_ENV_MODE)
        obs, info = env.reset(seed=episode)

        terminated = False
        truncated = False
        steps = 0
        total_reward = 0.0
        last_reward = 0.0
        executed_counts: Counter[int] = Counter()

        while not (terminated or truncated):
            action_array, _ = model.predict(obs[None, :], deterministic=True)
            action = int(np.asarray(action_array).reshape(-1)[0])

            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            total_reward += float(reward)
            last_reward = float(reward)
            executed_counts[int(info["executed_action"])] += 1

        score = info["real_score"]
        raw_env = env.unwrapped
        x_norm = (raw_env.lander.position.x - half_width) / half_width
        angle = raw_env.lander.angle
        legs = (
            bool(raw_env.legs[0].ground_contact),
            bool(raw_env.legs[1].ground_contact),
        )
        env.close()

        if score["completion_rate"] >= 0.5:
            completed += 1
            completed_scores.append(score["final_score"])
            continue

        if truncated:
            reason = "timeout"
        elif last_reward <= -100.0:
            reason = "crash_or_out_of_view"
        else:
            issues = []
            if not (legs[0] and legs[1]):
                issues.append("legs_not_both_contact")
            if abs(x_norm) > Config.REAL_COMPLETION_X_THRESHOLD:
                issues.append("off_center")
            if abs(angle) > Config.REAL_COMPLETION_ANGLE_THRESHOLD:
                issues.append("tilted")
            reason = (
                "landed_not_compliant:" + ",".join(issues)
                if issues
                else "other_incomplete"
            )

        failure_counts[reason] += 1
        print(
            f"ep={episode:03d} steps={steps:4d} reward={total_reward:7.1f} "
            f"last={last_reward:6.1f} done={terminated}/{truncated} "
            f"x={x_norm:+.3f} angle={angle:+.3f} legs={legs} "
            f"fuel={score['fuel_score']:.2f} "
            f"precision={score['precision_score']:.2f} "
            f"stability={score['stability_score']:.2f} "
            f"final={score['final_score']:.2f} "
            f"exec={dict(sorted(executed_counts.items()))}"
        )

    print("\n===== summary =====")
    print(f"episodes: {EPISODES}")
    print(f"completed: {completed}/{EPISODES} ({completed / EPISODES:.3f})")
    print(f"failure_counts: {dict(failure_counts)}")
    if completed_scores:
        print(
            f"mean_final_score_when_completed: "
            f"{np.mean(completed_scores):.3f}"
        )


if __name__ == "__main__":
    main()
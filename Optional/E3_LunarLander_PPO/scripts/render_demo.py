#!/usr/bin/env python3
"""Render a qualitative rollout of the selected Real policy as GIF + storyboard."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
from PIL import Image
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent_ppo.workflow.env_factory import REAL_ENV_MODE, make_lunarlander_env


MODEL_PATH = ROOT / "models" / "E3_real_best.zip"
IMAGES = ROOT / "images"
EPISODE_SEEDS = range(100)


def load_model() -> PPO:
    return PPO.load(
        str(MODEL_PATH),
        custom_objects={
            "learning_rate": 0.0,
            "lr_schedule": lambda _: 0.0,
            "clip_range": lambda _: 0.0,
        },
        device="cpu",
    )


def run_episode(model: PPO, seed: int, render: bool = False):
    env = make_lunarlander_env(
        env_mode=REAL_ENV_MODE,
        render_mode="rgb_array" if render else None,
    )
    obs, _ = env.reset(seed=seed)
    terminated = False
    truncated = False
    frames = []
    while not (terminated or truncated):
        action_array, _ = model.predict(obs[None, :], deterministic=True)
        action = int(np.asarray(action_array).reshape(-1)[0])
        obs, _, terminated, truncated, info = env.step(action)
        if render:
            frame = env.render()
            if frame is not None:
                frames.append(Image.fromarray(frame))
    score = info["real_score"]
    env.close()
    return score, frames


def main() -> None:
    IMAGES.mkdir(exist_ok=True)
    model = load_model()

    best_score = -1.0
    best_seed = -1
    for seed in EPISODE_SEEDS:
        score, _ = run_episode(model, seed=seed, render=False)
        final = float(score["final_score"])
        if final > best_score:
            best_score = final
            best_seed = seed

    score, frames = run_episode(model, seed=best_seed, render=True)
    print(f"demo seed: {best_seed}")
    print(f"demo final_score: {score['final_score']:.3f}")
    print(f"frames rendered: {len(frames)}")

    every = max(1, len(frames) // 160)
    sampled = frames[::every]
    small = [frame.resize((360, 240)) for frame in sampled]
    gif_path = IMAGES / "real_best_demo.gif"
    small[0].save(
        gif_path,
        save_all=True,
        append_images=small[1:],
        duration=40,
        loop=0,
        optimize=True,
    )

    indices = np.linspace(0, len(frames) - 1, 6, dtype=int)
    tiles = [frames[int(index)].resize((400, 267)) for index in indices]
    storyboard = Image.new("RGB", (1200, 534))
    for index, tile in enumerate(tiles):
        storyboard.paste(tile, ((index % 3) * 400, (index // 3) * 267))
    storyboard.save(IMAGES / "demo_storyboard.png")
    print("gif:", gif_path)
    print("storyboard:", IMAGES / "demo_storyboard.png")


if __name__ == "__main__":
    main()

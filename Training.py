"""Curriculum training for Connect 4."""

import argparse
import random
from pathlib import Path

import torch

from Connect4Env import (
    Connect4Env,
    opponent_full,
    opponent_lookahead1,
    opponent_lookahead1_random,
    opponent_random,
)
from CurriculumManager import CurriculumManager
from DQN_Agent import ETA, AgentMR
from model_loader import Loader


def maybe_snapshot(curr, agent, output, episode):
    results = curr.recent_results
    if (
        curr.current_level != len(curr.levels) - 1
        or len(results) < curr.window_size
        or sum(results) / curr.window_size < 0.8
    ):
        return
    path = output / f"snap_{episode}.pth"
    torch.save(agent.local_qnetwork.state_dict(), path)
    curr.levels.append(Loader(path))
    print(f"Added opponent from {path}")


def train(episodes, output, eta=ETA):
    random.seed(22)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    curr = CurriculumManager(
        [
            opponent_random,
            opponent_lookahead1_random,
            opponent_lookahead1,
            opponent_full,
        ]
    )
    env = Connect4Env(curr.get_opponent())
    agent = AgentMR(42, 7, env, eta=eta)
    eps = 1.0
    rating = 1500.0
    opponent_rating = 1500.0
    print(f"Training on {agent.device}")
    for ep in range(1, episodes + 1):
        state = env.reset()
        env.opponent_fn = curr.get_opponent()
        done = False
        while not done:
            action = agent.act(state, eps)
            following, reward, done, _ = env.step(action)
            agent.step(state, action, reward, following, done)
            state = following

        expected = 1 / (1 + 10 ** ((opponent_rating - rating) / 400))
        delta = 32 * ((reward + 1) / 2 - expected)
        rating += delta
        opponent_rating -= delta
        curr.record(reward > 0)
        if ep % 100 == 0 or ep == episodes:
            results = curr.recent_results
            rate = f"{sum(results) / len(results):.2f}" if results else "n/a"
            print(f"Ep {ep} | Lvl {curr.current_level} | WR {rate} | Elo {rating:.0f}")
        maybe_snapshot(curr, agent, output, ep)
        eps = max(0.01, eps * 0.9995)

    final = output / "final.pth"
    torch.save(agent.local_qnetwork.state_dict(), final)
    print(f"Saved {final}")
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=50000)
    parser.add_argument("--output", type=Path, default=Path("Training"))
    parser.add_argument("--eta", type=float, default=ETA)
    args = parser.parse_args()
    if args.episodes < 1 or not 0 <= args.eta <= 1:
        parser.error("episodes must be positive and eta must be between 0 and 1")
    train(args.episodes, args.output, args.eta)


if __name__ == "__main__":
    main()

"""Train a fresh red agent by playing yellow against it."""

from pathlib import Path

import pygame
import torch

from Connect4Env import Connect4Env
from DQN_Agent import AgentMR
from game import Window


def train_manual(output=Path("Training/manual.pth")):
    window = Window()
    env = Connect4Env(window)
    agent = AgentMR(42, 7, env)
    epsilon = 0.9
    try:
        while True:
            state = env.reset()
            done = False
            while not done:
                action = agent.act(state, epsilon)
                following, reward, done, _ = env.step(action)
                agent.step(state, action, reward, following, done)
                state = following
                epsilon = max(0.05, epsilon * 0.8)
            window.finish(env, reward)
    except StopIteration:
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(agent.local_qnetwork.state_dict(), output)
        print(f"Saved {output}")
    finally:
        pygame.quit()


if __name__ == "__main__":
    train_manual()

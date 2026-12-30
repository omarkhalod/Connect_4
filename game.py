"""Play Connect 4 against a saved network."""

import argparse
from pathlib import Path

import pygame

from Connect4Env import Connect4Env
from model_loader import Loader


class Window:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((700, 600))
        self.clock = pygame.time.Clock()

    def draw(self, env, message):
        pygame.display.set_caption(message)
        self.screen.fill("royalblue")
        colors = ("white", "red", "yellow")
        for r, row in enumerate(env.board):
            for c, piece in enumerate(row):
                pygame.draw.circle(
                    self.screen, colors[piece], (50 + 100 * c, 50 + 100 * r), 42
                )
        pygame.display.flip()

    def read(self, env, message, restart=False):
        self.draw(env, message)
        while True:
            event = pygame.event.poll()
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                raise StopIteration
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                col = event.pos[0] // 100
                if restart or col in env.get_valid_actions():
                    return col
            if event.type == pygame.NOEVENT:
                self.clock.tick(60)

    def __call__(self, env):
        return self.read(env, "Your turn (yellow)")

    def finish(self, env, reward):
        outcome = {1: "Red wins", -1: "Yellow wins", 0: "Draw"}[reward]
        self.read(env, outcome + " | Click to restart or Esc to quit", restart=True)


def play(model):
    env = Connect4Env(model)
    window = Window()
    try:
        while True:
            env.reset()
            done = False
            while not done:
                action = window.read(env, "Your turn (red)")
                _, reward, done, _ = env.step(action)
            window.finish(env, reward)
    except StopIteration:
        pass
    finally:
        pygame.quit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint", nargs="?", type=Path, default=Path("Training/final.pth")
    )
    args = parser.parse_args()
    try:
        model = Loader(args.checkpoint)
    except FileNotFoundError as error:
        parser.error(
            f"Missing {error.filename}. Run python Training.py --episodes 120 first."
        )
    play(model)


if __name__ == "__main__":
    main()

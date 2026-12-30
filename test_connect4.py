import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

os.environ["SDL_VIDEODRIVER"] = "dummy"
os.environ["SDL_AUDIODRIVER"] = "dummy"

import numpy as np
import pygame
import torch

from Connect4Env import Connect4Env, opponent_full, opponent_random
from CurriculumManager import CurriculumManager
from DQN_Agent import AgentMR, legal_next_values
from game import play
from manual_training import train_manual
from MixedReplay import MixedReplayMemory
from model_loader import Loader
from sum_tree import SumTree
from Training import maybe_snapshot, train


class Rules(unittest.TestCase):
    def test_wins(self):
        for dr, dc in [(0, 1), (1, 0), (1, 1), (-1, 1)]:
            env = Connect4Env(opponent_random)
            for i in range(4):
                env.board[(3 if dr < 0 else 0) + i * dr, i * dc] = 1
            self.assertTrue(env.check_winner(1))
            self.assertFalse(env.check_winner(2))

    def test_block_and_win(self):
        env = Connect4Env(opponent_full)
        env.board[-1, 4:] = 1
        env.board[-1, 3] = 2
        env.board[-3:, 0] = 1
        self.assertEqual(opponent_full(env), 0)
        env.board[-3:, 6] = 2
        self.assertEqual(opponent_full(env), 6)

    def test_invalid_and_terminal(self):
        env = Connect4Env(lambda e: 6)
        for i in range(4):
            state, reward, done, _ = env.step(i)
        self.assertEqual((reward, done), (1, True))
        self.assertEqual(state[-1], -1)
        env.reset()
        env.board[:, 0] = [1, 2] * 3
        self.assertEqual(env.step(0)[1:3], (-10, True))

    def test_bootstrap(self):
        states = torch.zeros(3, 42)
        states[0, 6] = -1
        states[1, :7] = 1
        self.assertEqual(
            legal_next_values(torch.arange(7.0).repeat(3, 1), states).tolist(),
            [[5], [0], [6]],
        )


class Replay(unittest.TestCase):
    def test_wrap_and_zero_boundary(self):
        for size in [1, 3, 8]:
            tree = SumTree(size)
            for i in range(3 * size):
                tree.add(1, i)
                self.assertEqual(tree.get(0)[1], 1)
                self.assertEqual(tree.n_entries, min(i + 1, size))
                self.assertEqual(tree.total(), tree.n_entries)

    def test_priority_alignment(self):
        mem = MixedReplayMemory(10, eta=0.6)
        for i in range(10):
            mem.push((np.full(42, i), 0, 0, np.zeros(42), False))
        batch, indices, weights = mem.sample(10)
        self.assertEqual(len(indices), 6)
        self.assertEqual(tuple(weights.shape), (10, 1))
        errors = batch[0][:, 0].cpu().numpy() + 1
        mem.update_priorities(indices, errors)
        for idx in indices:
            value = mem.per.tree.data[idx - 9][0][0]
            self.assertAlmostEqual(
                mem.per.tree.tree[idx], (value + 1.01) ** 0.4, places=5
            )

    def test_cpu_learning(self):
        with patch("torch.cuda.is_available", return_value=False):
            for eta in [0, 0.8, 1]:
                agent = AgentMR(42, 7, Connect4Env(opponent_random), eta=eta)
                before = agent.local_qnetwork.fc3.bias.detach().clone()
                for i in range(132):
                    agent.step(np.zeros(42), 0, 1, np.ones(42), True)
                after = agent.local_qnetwork.fc3.bias
                self.assertTrue(torch.isfinite(after).all())
                self.assertFalse(torch.equal(before, after))


class Integration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_curriculum_snapshot(self):
        curr = CurriculumManager([opponent_random] * 2, window_size=5)
        agent = AgentMR(42, 7, Connect4Env(opponent_random))
        for i in range(5):
            curr.record(True)
        self.assertEqual(curr.current_level, 1)
        maybe_snapshot(curr, agent, self.root, 5)
        self.assertEqual(len(curr.levels), 2)
        for i in range(5):
            curr.record(i > 0)
            maybe_snapshot(curr, agent, self.root, i + 6)
        self.assertEqual(len(curr.levels), 3)
        opponent = curr.levels[-1]
        env = Connect4Env(opponent)
        env.board[-1, 0] = 1
        with patch.object(opponent, "act", wraps=opponent.act) as act:
            self.assertIn(opponent(env), env.get_valid_actions())
            np.testing.assert_array_equal(act.call_args.args[0], -env._get_obs())
        curr.record(True)
        self.assertEqual(curr.current_level, 2)
        for _ in range(5):
            curr.record(False)
        self.assertEqual(curr.current_level, 1)

    def test_checkpoint_and_game(self):
        path = train(3, self.root)
        model = Loader(path.with_suffix(""))
        with self.assertRaises(FileNotFoundError):
            Loader(self.root / "missing")
        with (
            patch("pygame.event.poll", side_effect=[click(2), quit_event()]),
            patch.object(model, "act", wraps=model.act) as act,
        ):
            play(model)
            act.assert_called_once()
            self.assertEqual(act.call_args.args[0][-5], -1)

    def test_saved_policies_complete_a_game(self):
        path = train(2, self.root)
        first = Loader(path)
        env = Connect4Env(Loader(path))
        state = env.reset()
        for _ in range(21):
            action = first.act(state, env.get_valid_actions())
            state, reward, done, info = env.step(action)
            self.assertFalse(info)
            if done:
                self.assertIn(reward, (-1, 0, 1))
                return
        self.fail("The game exceeded 42 moves")

    def test_game_win_restart(self):
        opponent = Mock(return_value=6)
        events = [click(i) for i in [0, 1, 2, 3, 0, 2]] + [quit_event()]
        with patch("pygame.event.poll", side_effect=events):
            play(opponent)
        self.assertEqual(opponent.call_count, 4)

    def test_manual_transitions(self):
        events = [click(6)] * 3 + [quit_event()]
        path = self.root / "manual.pth"
        with (
            patch("pygame.event.poll", side_effect=events),
            patch.object(AgentMR, "act", side_effect=[0, 1, 2, 3]),
            patch.object(AgentMR, "step") as step,
        ):
            train_manual(path)
        self.assertEqual(step.call_count, 4)
        self.assertEqual(step.call_args_list[0].args[3][-1], -1)
        self.assertEqual(step.call_args.args[2], 1)
        self.assertTrue(step.call_args.args[-1])
        Loader(path)


def click(col):
    return pygame.event.Event(
        pygame.MOUSEBUTTONDOWN, button=1, pos=(col * 100 + 50, 50)
    )


def quit_event():
    return pygame.event.Event(pygame.QUIT)


if __name__ == "__main__":
    unittest.main()

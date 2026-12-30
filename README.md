# Connect 4 with Deep Q-Learning

A PyTorch agent learns to play Connect 4 against a changing lineup of opponents. It starts against a random player, moves on to opponents that can spot immediate wins and blocks, and can eventually face saved copies of its own network.

The project explores two training choices: **which opponent to play next** and **which past moves to learn from**. A rolling win rate controls opponent difficulty. Mixed experience replay combines randomly sampled moves with moves the network predicted poorly.

## Quick start

Use Python 3.12. Run these commands from a terminal:

```bash
git clone https://github.com/omarkhalod/Connect_4.git
cd Connect_4
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS and Linux. Then run:

```bash
python -m pip install -r requirements.txt
python Training.py --episodes 120
python game.py
```

This trains a small model, saves it to `Training/final.pth` and opens the game. You play red. Click a column to drop a piece and the yellow agent replies automatically. Click after a win or draw to restart. Press Esc to quit.

The 120-episode run is a quick check of the pipeline. Expect a beginner opponent. The trainer selects CUDA if available and otherwise runs on CPU.

## Training and checkpoints

```bash
python Training.py --episodes 50000 --eta 0.8 --output Training/mixed
python game.py Training/mixed/final.pth
```

| Option | Default | Purpose |
| --- | --- | --- |
| `--episodes` | 50000 | Number of games to play from scratch |
| `--eta` | 0.8 | Fraction of prioritized samples. Use 0 for uniform or 1 for fully prioritized replay. |
| `--output` | Training | Directory for the final model and opponent snapshots |

Each completed run writes `final.pth`, even when the agent never reaches the snapshot threshold. Checkpoints contain network weights only. Use a separate directory for each experiment to avoid overwriting previous weights.

Every 100 episodes and at the end of a run, [Training.py](Training.py) prints the episode, opponent level, rolling win rate and an Elo estimate. The win rate displays `n/a` just after a level change because the results window has cleared. The opponent changes during training, so compare checkpoints against fixed opponents with exploration disabled before drawing conclusions about strength.

### Train against a human

Run `python manual_training.py` to train a fresh red agent. It plays first. Click to play yellow and continue across games. Close the window or press Esc to save `Training/manual.pth`. You can then play against it with `python game.py Training/manual.pth`. Learning starts after more than 128 transitions have accumulated.

## How the agent learns

[Connect4Env.py](Connect4Env.py) represents the 6 × 7 board as 42 values: `1` for the agent, `-1` for its opponent and `0` for empty cells. One call to `step(column)` plays both turns unless the agent ends the game first. A win earns +1, a loss −1, and a draw or ongoing game 0. An illegal agent move ends the game with −10.

[DQN_Agent.py](DQN_Agent.py) maps the board through two ReLU layers (128 and 64 units) to seven Q-values, one per column. Exploration samples legal columns. Greedy play masks full columns before choosing a move.

| Training setting | Default |
| --- | --- |
| Optimizer and learning rate | Adam, 0.0005 |
| Discount factor | 0.99 |
| Exploration | Starts at 1.0, multiplied by 0.9995 per episode down to 0.01 |
| Replay capacity | 100,000 transitions per buffer |
| Batch of 128 | 102 prioritized samples and 26 uniform samples |
| Learning interval | Every 4 agent steps once enough samples are available |
| Target network | Soft update with a mixing factor of 0.01 |

[MixedReplay.py](MixedReplay.py) stores each transition in both a [uniform buffer](linear_replay.py) and a [prioritized buffer](priority_replay.py) backed by a [sum tree](sum_tree.py). The prioritized rows stay in sample order so each prediction error updates its own tree entry. Full columns are excluded from both move selection and the next-state value estimate.

### Opponent curriculum

[CurriculumManager.py](CurriculumManager.py) checks the last 100 games at the current level. A win rate of at least 60% moves the agent up one level. At most 30% moves it down one. Draws count as non-wins.

| Level | Opponent |
| --- | --- |
| 0 | Picks a random legal column. |
| 1 | Switches evenly between random play and one-move lookahead. |
| 2 | Takes an immediate win, blocks an immediate loss, or plays randomly. |
| 3 | Takes an immediate win, blocks a threat, then favors the center. |
| 4+ | Uses a frozen network loaded from a saved checkpoint. |

At the highest level, an 80% win rate over a full 100-game window adds a frozen copy of the policy as a new opponent. The snapshot is saved as `snap_<episode>.pth`. The second player sees the board with the signs reversed, so its own pieces are always encoded as +1.

## Tests

```bash
python -m unittest -v
```

The tests run Pygame with a virtual display. They cover wins in four directions, blocking, illegal moves, target masking, replay priorities, CPU learning, promotion and demotion, frozen opponents, model loading, a complete game between saved policies, and both interactive modes.

## Code guide

- [Training.py](Training.py) runs the curriculum. The old `GANs.py` entry point forwards to this trainer.
- [DQN_Agent.py](DQN_Agent.py) defines the network, action selection and learning step.
- [model_loader.py](model_loader.py) loads saved weights and adapts the board for second-player inference.
- [game.py](game.py) and [manual_training.py](manual_training.py) share the Pygame board and input handling.

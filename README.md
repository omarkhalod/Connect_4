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

Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS and Linux. Then install the training dependencies:

```bash
python -m pip install torch numpy matplotlib gymnasium imageio ipython
```

The trainer uses CUDA when available and falls back to the CPU. The visualization module imports Gymnasium, ImageIO and IPython even for training without a display.

### Check the game rules

This example needs only NumPy. The opponent always drops a piece in the last column, so the agent wins along the bottom row in four moves.

```python
from Connect4Env import Connect4Env

env = Connect4Env(opponent_fn=lambda board: 6)
state = env.reset()
assert state.shape == (42,)

for col in [0, 1, 2, 3]:
    state, reward, done, info = env.step(col)

assert done and reward == 1
print("Horizontal win verified")
```

### Train the agent

For a short run, set `NUM_EP = 120` in [Training.py](Training.py). The default is 50,000 episodes. **Before a long run, apply the snapshot guard below** to avoid a crash on promotion.

```bash
python Training.py
```

Every 100 episodes, the trainer prints a line like this one from a short CUDA run:

```text
Ep 100 | Lvl 0 | WR 0.52 | Elo 1493
```

`Lvl` identifies the current opponent. `WR` is the fraction of recent games won at that level. The history clears when the level changes, so a displayed zero can mean the new opponent has yet to play. The Elo estimate tracks the training matchup. To compare checkpoints fairly, evaluate them against the same fixed opponents with exploration disabled.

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

[MixedReplay.py](MixedReplay.py) stores each transition in both a [uniform buffer](linear_replay.py) and a [prioritized buffer](priority_replay.py) backed by a [sum tree](sum_tree.py). Set `ETA` in `DQN_Agent.py` to change the prioritized fraction.

### Opponent curriculum

[CurriculumManager.py](CurriculumManager.py) checks the last 100 games at the current level. A win rate of at least 60% moves the agent up one level. At most 30% moves it down one. Draws count as non-wins.

| Level | Opponent |
| --- | --- |
| 0 | Picks a random legal column. |
| 1 | Switches evenly between random play and one-move lookahead. |
| 2 | Takes an immediate win, blocks an immediate loss, or plays randomly. |
| 3 | Takes an immediate win and otherwise favors the center column. |
| 4+ | Uses a frozen network loaded from a saved checkpoint. |

### Snapshot guard for longer runs

Promotion clears the results window. On reaching the highest level, the snapshot condition in [Training.py](Training.py) can divide by zero. Replace the condition directly above `os.makedirs('Training', exist_ok=True)` with the following and keep the existing indented body:

```python
if (
    curr.current_level == len(levels) - 1
    and len(curr.recent_results) == curr.window_size
    and sum(curr.recent_results) / curr.window_size >= 0.8
):
```

This waits for a full window before checking the 80% threshold. Qualifying snapshots go to `Training/snap_<integer Elo>.pth` and become new opponents. A short run may produce no checkpoint. The trainer has no automatic final save.

## Play against a checkpoint

The optional [Pygame interface](game.py) requires a locally trained checkpoint. Install Pygame with `python -m pip install pygame`, then make two edits in `game.py`:

1. Point `Loader` to your checkpoint without the `.pth` suffix. For example, use `model = Loader("Training/snap_1600")` if your file is `Training/snap_1600.pth`. The [loader](model_loader.py) appends the extension.
2. Replace `env = env.Connect4Env()` with `env = env.Connect4Env(opponent_fn=env.opponent_random)`. The constructor requires an opponent function even though the interface handles turns itself.

Run `python game.py`. Click a legal column to move, then click again to trigger the model's turn.

## Interpreting results

The short run above checks that training starts. It does not measure playing strength. Two implementation details matter for experiments:

- Mixed replay shuffles the batch while keeping the original priority indices. Restore the sample order before applying temporal-difference errors to those indices when evaluating replay strategies.
- The snapshot opponent and the Pygame model play second but receive the first player's board encoding. Reverse the signs for the second player before drawing conclusions about self-play strength.

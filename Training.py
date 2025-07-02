from Connect4Env import Connect4Env, opponent_random, opponent_lookahead1_random, opponent_lookahead1, opponent_full
from DQN_Agent import AgentMR
from CurriculumManager import CurriculumManager
from model_loader import Loader

import torch
import os


levels = [opponent_random, opponent_lookahead1_random,
          opponent_lookahead1, opponent_full]
curr = CurriculumManager(levels)


env = Connect4Env(opponent_fn=curr.get_opponent())
agent = AgentMR(state_dim=42, action_dim=7, env=env)


agent_elo = 1500
opp_elo = 1500

NUM_EP = 50000

eps = 1                         # initial exploration rate
EPSILON_ENDING = 0.01             # minimum exploration rate
EPSILON_DECAY = 0.9995            # slower decay for more exploration


def update_elo(Ra, Rb, outcome, K=32):
    Ea = 1 / (1 + 10**((Rb - Ra) / 400))
    return Ra + K * (outcome - Ea)


for ep in range(1, NUM_EP+1):
    state = env.reset()
    done = False
    while not done:
        action = agent.act(state, eps)
        next_state, reward, done, info = env.step(action)

        if info.get("error"):
            print("Invalid move:", info["error"])

        agent.step(state, action, reward, next_state, done)
        state = next_state
    # record win
    win = (reward > 0)
    curr.record(win)
    # update Elo
    agent_elo = update_elo(agent_elo, opp_elo, 1 if win else 0)
    opp_elo = update_elo(opp_elo, agent_elo, 0 if win else 1)
    # maybe print progress
    if ep % 100 == 0:
        print(
            f"Ep {ep} | Lvl {curr.current_level} | WR {sum(curr.recent_results)/(len(curr.recent_results) if len(curr.recent_results) != 0 else 1):.2f} | Elo {agent_elo:.0f}")

    # promotion to snapshot
    # if we went through all levels and have a win rate of at least 80%
    # we save the current agent so it can be used as a new opponent
    if curr.current_level == len(levels)-1 and sum(curr.recent_results)/len(curr.recent_results) >= 0.8:
        os.makedirs('Training', exist_ok=True)
        torch.save(agent.local_qnetwork.state_dict(),
                   f"Training/snap_{int(agent_elo)}.pth")
        # wrap and append as a new “level”
        levels.append(
            lambda env, loader=Loader(f"Training/snap_{int(agent_elo)}"):
                loader.act(
                    env._get_obs(),
                    env.get_valid_actions()
            )
        )

        print("New snapshot opponent added.")
    # update env’s opponent for next episode
    env.opponent_fn = curr.get_opponent()
    eps = max(EPSILON_ENDING, EPSILON_DECAY * eps)

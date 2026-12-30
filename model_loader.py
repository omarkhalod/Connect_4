from pathlib import Path

import torch

from DQN_Agent import Network


class Loader:
    def __init__(self, fileName):
        path = Path(fileName)
        if path.suffix != ".pth":
            path = Path(str(path) + ".pth")
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = Network(42, 7).to(self.device)
        weights = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(weights)
        self.model.eval()

    @torch.inference_mode()
    def act(self, state, valid_actions):
        inputs = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        scores = self.model(inputs)[valid_actions]
        return valid_actions[scores.argmax().item()]

    def __call__(self, env):
        # The frozen policy plays second. Its own pieces must be +1.
        return self.act(-env._get_obs(), env.get_valid_actions())

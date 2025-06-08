import torch
import random
from DQN_Agent import Network

class Loader():

    def __init__(self, fileName):
        state_size = 42
        action_size = 7
        self.device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu")
        try:
            self.model = Network(state_size,action_size).to(self.device)
            self.model.load_state_dict(torch.load((fileName + ".pth"), map_location=self.device))
            self.model.eval()
        except():
            print("error in loading model")

    def act(self, state, valid_actions):

        # Inference
        state_t = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
        with torch.no_grad():
            q = self.model(state_t)        # shape [1,7]
        q = q.squeeze(0)                            # shape [7]

        # Mask out illegal moves
        mask = torch.full(q.shape, -1e9, device=self.device)  # shape [7]
        mask[valid_actions] = 0
        q = q + mask

        max_q = q.max().item()
        best_actions = [idx for idx, val in enumerate(
            q.tolist()) if abs(val - max_q) < 1e-6]
        return random.choice(best_actions)
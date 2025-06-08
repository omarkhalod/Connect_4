import numpy as np
import random


class Connect4Env:
    def __init__(self, rows=6, cols=7):
        self.rows = rows
        self.cols = cols
        self.board = np.zeros((rows, cols), dtype=int)
        self.current_player_env = 1
        self.action_space_size = cols

    def reset(self):
        self.board = np.zeros((self.rows, self.cols), dtype=int)
        self.current_player_env = 1
        return self._get_obs()

    def _get_obs(self):

        obs_board = np.copy(self.board)
        processed_board = np.copy(self.board)
        processed_board[processed_board == 2] = -1

        return processed_board.flatten()

    def get_valid_actions(self):
        return [c for c in range(self.cols) if self.board[0, c] == 0]

    def _drop_piece(self, col, piece):
        for r in range(self.rows - 1, -1, -1):
            if self.board[r, col] == 0:
                self.board[r, col] = piece
                return True
        return False

    def ThreeInARow(self, piece):
        for c in range(self.cols - 3):
            for r in range(self.rows):
                if self.board[r, c] == piece and self.board[r, c+1] == piece and \
                   self.board[r, c+2] == piece and self.board[r, c+3] == piece:
                    return True

    def TwoInARow(self, piece):
        for c in range(self.cols - 1):
            for r in range(self.rows):
                if self.board[r, c] == piece and self.board[r, c+1] == piece:
                    return True

    def block_opponent(self, piece):
        opponent_piece = 2 if piece == 1 else 1
        for c in range(self.cols - 3):
            for r in range(self.rows):
                if self.board[r, c] == opponent_piece and self.board[r, c+1] == opponent_piece and \
                   self.board[r, c+2] == opponent_piece and self.board[r, c+3] == 0:
                    return True

    def check_winner(self, piece, board=None):
        board = board if board is not None else self.board

        # Horizontal
        for c in range(self.cols - 3):
            for r in range(self.rows):
                if all(board[r, c+i] == piece for i in range(4)):
                    return True
        # Vertical
        for c in range(self.cols):
            for r in range(self.rows - 3):
                if all(board[r+i, c] == piece for i in range(4)):
                    return True
        # Diagonal /
        for c in range(self.cols - 3):
            for r in range(3, self.rows):
                if all(board[r-i, c+i] == piece for i in range(4)):
                    return True
        # Diagonal \
        for c in range(self.cols - 3):
            for r in range(self.rows - 3):
                if all(board[r+i, c+i] == piece for i in range(4)):
                    return True
        return False

    def is_board_full(self):
        return not (self.board[0] == 0).any()

    def step(self, action_col):
        agent_piece = 2
        opponent_piece = 1

        if (self.current_player_env == agent_piece):

            # Agent's move
            if action_col not in self.get_valid_actions():
                return self._get_obs(), -10, True, {"error": "Invalid action by agent"}

            self._drop_piece(action_col, agent_piece)
            self.current_player_env = opponent_piece

            if self.check_winner(agent_piece):
                return self._get_obs(), 1, True, {}

            if self.is_board_full():
                return self._get_obs(), 0.3, True, {}

            if self.ThreeInARow(agent_piece):
                return self._get_obs(), 0.03, False, {}

            if self.TwoInARow(agent_piece):
                return self._get_obs(), 0.01, False, {}

            if self.block_opponent(agent_piece):
                return self._get_obs(), 0.07, False, {}

        else:
            # Opponent's move (smarter logic)
            # valid_actions = self.get_valid_actions()

            # def simulate_move(col, piece):
            #     temp_board = self.board.copy()
            #     for r in range(self.rows - 1, -1, -1):
            #         if temp_board[r, col] == 0:
            #             temp_board[r, col] = piece
            #             break
            #     return temp_board

            # # 1. Try to win
            # for col in valid_actions:
            #     temp = simulate_move(col, opponent_piece)
            #     if self.check_winner(opponent_piece, temp):
            #         self._drop_piece(col, opponent_piece)
            #         self.current_player_env = agent_piece
            #         return self._get_obs(), -1, True, {}

            # # 2. Try to block agent's win
            # for col in valid_actions:
            #     temp = simulate_move(col, agent_piece)
            #     if self.check_winner(agent_piece):
            #         self._drop_piece(col, opponent_piece)
            #         self.current_player_env = agent_piece
            #         return self._get_obs(), -0.2, False, {}

            # # 3. Prefer center
            # center = self.cols // 2
            # if center in valid_actions:
            #     self._drop_piece(center, opponent_piece)
            # else:
            #     # 4. Pick a random valid move
            #     self._drop_piece(random.choice(valid_actions), opponent_piece)

            # valid_actions = self.get_valid_actions()

            # self._drop_piece(random.choice(valid_actions), opponent_piece)

            self.current_player_env = agent_piece

            if self.check_winner(opponent_piece):
                return self._get_obs(), -1, True, {}

            if self.is_board_full():
                return self._get_obs(), 0.5, True, {}
            
            
            if self.ThreeInARow(opponent_piece):
                return self._get_obs(), -0.03, False, {}

            if self.TwoInARow(opponent_piece):
                return self._get_obs(), -0.01, False, {}

            if self.block_opponent(opponent_piece):
                return self._get_obs(), -0.05, False, {}
            
        print(self.current_player_env)

        return self._get_obs(), -0.01, False, {}

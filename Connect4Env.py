import random

import numpy as np

AGENT_PIECE = 1
OPPONENT_PIECE = 2


class Connect4Env:
    def __init__(self, opponent_fn, rows=6, cols=7):
        self.opponent_fn = opponent_fn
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
                if (
                    self.board[r, c] == piece
                    and self.board[r, c + 1] == piece
                    and self.board[r, c + 2] == piece
                    and self.board[r, c + 3] == piece
                ):
                    return True

    def TwoInARow(self, piece):
        for c in range(self.cols - 1):
            for r in range(self.rows):
                if self.board[r, c] == piece and self.board[r, c + 1] == piece:
                    return True

    def block_opponent(self, piece):
        OPPONENT_PIECE = 2 if piece == 1 else 1
        for c in range(self.cols - 3):
            for r in range(self.rows):
                if (
                    self.board[r, c] == OPPONENT_PIECE
                    and self.board[r, c + 1] == OPPONENT_PIECE
                    and self.board[r, c + 2] == OPPONENT_PIECE
                    and self.board[r, c + 3] == 0
                ):
                    return True

    def check_winner(self, piece, board=None):
        board = board if board is not None else self.board

        # Horizontal
        for c in range(self.cols - 3):
            for r in range(self.rows):
                if all(board[r, c + i] == piece for i in range(4)):
                    return True
        # Vertical
        for c in range(self.cols):
            for r in range(self.rows - 3):
                if all(board[r + i, c] == piece for i in range(4)):
                    return True
        # Diagonal /
        for c in range(self.cols - 3):
            for r in range(3, self.rows):
                if all(board[r - i, c + i] == piece for i in range(4)):
                    return True
        # Diagonal \
        for c in range(self.cols - 3):
            for r in range(self.rows - 3):
                if all(board[r + i, c + i] == piece for i in range(4)):
                    return True
        return False

    def is_board_full(self):
        return not (self.board[0] == 0).any()

    def step(self, action_col):
        total_reward = 0
        # Agent's move
        if action_col not in self.get_valid_actions():
            return self._get_obs(), -10, True, {"error": "Invalid action by agent"}

        self._drop_piece(action_col, AGENT_PIECE)
        self.current_player_env = OPPONENT_PIECE

        if self.check_winner(AGENT_PIECE):
            return self._get_obs(), +1, True, {}
        if self.is_board_full():
            return self._get_obs(), 0, True, {}

        # if self.block_opponent(AGENT_PIECE):
        #     total_reward += 0.07
        # elif self.ThreeInARow(AGENT_PIECE):
        #     total_reward += 0.03
        # elif self.TwoInARow(AGENT_PIECE):
        #     total_reward += 0.01

        # Opponent's move
        choice = self.opponent_fn(self)

        if choice not in self.get_valid_actions():
            raise ValueError(f"Invalid action by opponent: {choice}")

        self.current_player_env = AGENT_PIECE
        self._drop_piece(choice, OPPONENT_PIECE)

        if self.check_winner(OPPONENT_PIECE):
            return self._get_obs(), -1, True, {}
        if self.is_board_full():
            return self._get_obs(), 0, True, {}

        return self._get_obs(), total_reward, False, {}


def simulate_move(env, col, piece):
    temp_board = env.board.copy()
    for r in range(env.rows - 1, -1, -1):
        if temp_board[r, col] == 0:
            temp_board[r, col] = piece
            break
    return temp_board


def opponent_random(env):
    return random.choice(env.get_valid_actions())


def opponent_lookahead1_random(env):
    if random.random() < 0.5:
        return opponent_lookahead1(env)
    return opponent_random(env)


def opponent_lookahead1(env):
    valid = env.get_valid_actions()
    # Win‐in‐1
    for col in valid:
        if env.check_winner(2, simulate_move(env, col, 2)):
            return col
    # Block‐in‐1
    for col in valid:
        if env.check_winner(1, simulate_move(env, col, 1)):
            return col
    # Else random
    return random.choice(valid)


def opponent_full(env):
    # Opponent's move (smarter logic)
    valid_actions = env.get_valid_actions()
    choice = -1
    # 1. Try to win
    for col in valid_actions:
        temp = simulate_move(env, col, OPPONENT_PIECE)
        if env.check_winner(OPPONENT_PIECE, temp):
            choice = col

            return choice
    # 2. Try to block agent's win
    for col in valid_actions:
        temp = simulate_move(env, col, AGENT_PIECE)
        if env.check_winner(AGENT_PIECE, temp):
            return col
    # 3. Prefer center
    center = env.cols // 2
    if center in valid_actions:
        return center

    # 4. Random choice
    return random.choice(valid_actions)


def print_state(state):
    rows = 6
    cols = 7

    print("Current state:", end="\n")
    matrix = []
    for i in range(rows):
        row = []
        for j in range(cols):
            row.append(state[i * cols + j])
        print(row, end="\n")
        matrix.append(row)
    print("\n")

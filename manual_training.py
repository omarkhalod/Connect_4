import pygame
import Connect4Env as env
from DQN_Agent import AgentMR

pygame.init()
screen = pygame.display.set_mode((1200, 800))
done = False
red = (255, 0, 0)
green = (0, 255, 0)
blue = (0, 0, 255)
white = (255, 255, 255)
state_size = 42
action_size = 7
env = env.Connect4Env()

agent = AgentMR(state_size,action_size,env)

def draw_board():
    screen.fill(white)

    pygame.draw.rect(screen, blue, pygame.Rect(75, 50, 950, 700))

    for i in range(7):
        for j in range(6):
            pygame.draw.circle(
                screen, white, (150 + (i * 130), 150 + j * 110), 50)




draw_board()
# Player 1 starts first


def update_board(col, player, board):
    for i in range(5, -1, -1):
        if board[i][col] == 0:
            draw_circle(col, i, player)
            break


def draw_circle(col, row, player):
    if player == 1:
        color = red
    else:
        color = green

    pygame.draw.circle(screen, color, (150 + (col * 130), 150 + row * 110), 50)


def get_column_position(x):
    if (100 <= x <= 230):
        return 0
    elif (230 < x <= 360):
        return 1
    elif (360 < x <= 490):
        return 2
    elif (490 < x <= 620):
        return 3
    elif (620 < x <= 750):
        return 4
    elif (750 < x <= 880):
        return 5
    elif (880 < x <= 1010):
        return 6
    else:
        return -1




current_player = 1
epsilon = 0.9
decay = 0.8

env.current_player_env = 2

#REWRITE THE WHOLE LOGIC FOR THIS SHIT
while not done:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            done = True
        
        elif event.type == pygame.MOUSEBUTTONDOWN:
            board = env.board
            print(current_player)
            pos = pygame.mouse.get_pos()
            btn = pygame.mouse
            x = pos[0]
            y = pos[1]
            col = get_column_position(x)
            if current_player == 1:
                if col != -1 and board[0][col] == 0:
                    update_board(col, current_player, board)
                    env._drop_piece(col, current_player)
                    _, reward2, _, info = env.step(-1)
                    if info.get("error") == True:
                        print("Invalid move:", info["error"])
                    print(env.board)
            else:
                state = env._get_obs()
                action = agent.act(state,epsilon)
                update_board(action, current_player, board)
                next_state, reward1, done1, info = env.step(action)
                if info.get("error") == True:
                    print("Invalid move:", info["error"])
                
                reward = reward1 + reward2
                
                if not done1:
                    agent.step(state,action,reward,next_state,done)

                epsilon = max(0.05,epsilon*decay)
                print(env.board)
                print(reward)
            
            if env.check_winner(current_player):
                print("Player {} wins!".format(current_player))
                env.reset()
                draw_board()
            elif env.is_board_full():
                print("It's a draw!")
                env.reset()
                draw_board()

            if (current_player == 1):
                current_player = 2
                env.current_player_env = 1
            else:
                current_player = 1
                env.current_player_env = 2

            print("x = {}, y = {}".format(pos[0], pos[1]))

    pygame.display.update()

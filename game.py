import pygame
import Connect4Env as env
from model_loader import Loader

pygame.init()
screen = pygame.display.set_mode((1200, 800))
done = False
red = (255, 0, 0)
green = (0, 255, 0)
blue = (0, 0, 255)
white = (255, 255, 255)


# Load the model
model = Loader("checkpoint49900_MR_-0.12")


def draw_board():
    screen.fill(white)

    pygame.draw.rect(screen, blue, pygame.Rect(75, 50, 950, 700))

    for i in range(7):
        for j in range(6):
            pygame.draw.circle(
                screen, white, (150 + (i * 130), 150 + j * 110), 50)


env = env.Connect4Env()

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
                    print(env.board)
            else:
                model_board = env._get_obs()
                valid_actions = env.get_valid_actions()
                col = model.act(model_board, valid_actions)
                update_board(col, current_player, board)
                env._drop_piece(col, current_player)
                print(env.board)

            if env.check_winner(current_player):
                print("Player {} wins!".format(current_player))
                done = True
            elif env.is_board_full():
                print("It's a draw!")
                done = True

            if (current_player == 1):
                current_player = 2
            else:
                current_player = 1

            print("x = {}, y = {}".format(pos[0], pos[1]))

    pygame.display.update()

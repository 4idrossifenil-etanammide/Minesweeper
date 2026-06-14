import pygame

from game import Game
from renderer import Renderer

def main() -> None:
    pygame.init()

    game = Game()
    renderer = Renderer(game)

    screen = pygame.display.set_mode((800, 1000))
    clock = pygame.time.Clock()
    pygame.display.set_caption("MineSweep")

    running = True
    while running:
      game.check_game_over()
      for event in pygame.event.get():
          if event.type == pygame.QUIT:
              running = False
          if event.type == pygame.MOUSEBUTTONDOWN and not game.game_over:
              mouse_x, mouse_y = event.pos
              x, y = renderer.from_mouse_to_grid(mouse_x, mouse_y)

              if x >= 0 and y >= 0:
                  if event.button == 1:
                      game.uncover_cell(x,y)
                  if event.button == 3:
                      game.place_flag(x,y)

      renderer.show(screen)

      clock.tick(60)

    pygame.quit()

if __name__ == '__main__':
    main()

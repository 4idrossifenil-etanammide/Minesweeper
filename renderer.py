import pygame
from pathlib import Path
from pygame._freetype import Font, init as init_freetype

class Renderer:
    def __init__(self, game) -> None:
        self.game = game

        init_freetype()
        font_path = Path(pygame.__file__).with_name("freesansbold.ttf")
        self.font_size = 18
        self.font = Font(str(font_path), size=self.font_size)

    def show_menu(self, screen, width):

        menu_font_size = 48
        font_path = Path(pygame.__file__).with_name("freesansbold.ttf")
        menu_font = Font(str(font_path), size=menu_font_size)

        title = f"Numero Mine: {self.game.num_mines}"
        color = (0,0,0)
        if self.game.game_over:
            if self.game.win:
                title = "You won!!!"
                color = (0,255,0)
            else:
                title = "You lost!!!"
                color = (255,0,0)
        
        text_surface, _ = menu_font.render(title, color)
        text_rect = text_surface.get_rect(center=(width // 2, self.menu_offset_y // 2))
        screen.blit(text_surface, text_rect)

    def show(self, screen):
        
        width, height = screen.get_size()
        self.dim_cell = width // self.game.size

        self.menu_offset_y = height - width
        self.thickness = 5 # Thickness for lines

        screen.fill((200,200,200))
        self.show_menu(screen, width)

        for y in range(self.game.size):
            pygame.draw.line(screen, (120,120,120), (0, self.menu_offset_y + y * self.dim_cell), (width, self.menu_offset_y + y * self.dim_cell), self.thickness)

        for x in range(self.game.size):
            pygame.draw.line(screen, (120,120,120), (x * self.dim_cell, self.menu_offset_y), (x * self.dim_cell, height), self.thickness)

        if self.game.game_over:
            for y in range(self.game.size):
                for x in range(self.game.size):

                    color = (120,120,120)
                    if self.game.flags[y][x]:
                        color = (255,0,0)

                    cell_pos_x = x * self.dim_cell + self.thickness
                    cell_pos_y = y * self.dim_cell + self.menu_offset_y + self.thickness

                    pygame.draw.rect(screen, color, (cell_pos_x, cell_pos_y, self.dim_cell - self.thickness, self.dim_cell - self.thickness)) 

                    if self.game.cells[y][x]:
                        pygame.draw.line(screen, (255,255,255), (cell_pos_x, cell_pos_y), (cell_pos_x + self.dim_cell, cell_pos_y + self.dim_cell), self.thickness) 
                        pygame.draw.line(screen, (255,255,255), (cell_pos_x + self.dim_cell, cell_pos_y), (cell_pos_x, cell_pos_y + self.dim_cell), self.thickness) 
            
            if pygame.display.get_surface() is screen:
                pygame.display.flip()
            return


        for y in range(self.game.size):
            for x in range(self.game.size):

                cell_pos_x = x * self.dim_cell + self.thickness
                cell_pos_y = y * self.dim_cell + self.menu_offset_y + self.thickness

                if self.game.covered_cells[y][x]:
                    color = (160,160,160)
                    if self.game.flags[y][x]:
                        color = (255,0,0)
                else:
                    color = (120,120,120)

                pygame.draw.rect(screen, color, (cell_pos_x, cell_pos_y, self.dim_cell - self.thickness, self.dim_cell - self.thickness)) 

                if not self.game.covered_cells[y][x]:
                    if self.game.cells[y][x]:
                        pygame.draw.line(screen, (255,255,255), (cell_pos_x, cell_pos_y), (cell_pos_x + self.dim_cell, cell_pos_y + self.dim_cell), self.thickness)
                        pygame.draw.line(screen, (255,255,255), (cell_pos_x + self.dim_cell, cell_pos_y), (cell_pos_x, cell_pos_y + self.dim_cell), self.thickness)
                    elif self.game.numbers[y][x] > 0:
                        text_surface, _ = self.font.render(str(self.game.numbers[y][x].item()), (0, 0, 0))
                        screen.blit(text_surface, (cell_pos_x + self.dim_cell //2 - self.font_size //2, cell_pos_y + self.dim_cell // 2 - self.font_size // 2))

        if pygame.display.get_surface() is screen:
            pygame.display.flip()

    def from_mouse_to_grid(self, mouse_x: int, mouse_y: int):
        return mouse_x // self.dim_cell, (mouse_y - self.menu_offset_y) // self.dim_cell

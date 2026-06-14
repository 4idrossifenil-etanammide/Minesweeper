import torch

class Game:

    def __init__(self, size = 20, num_mines = 25) -> None:

        self.size = size
        self.num_mines = num_mines

        self.cells = torch.zeros((size, size), dtype=torch.int)
        self.numbers = torch.zeros((size, size), dtype=torch.int)
        self.flags = torch.zeros((size, size), dtype=torch.int)
        self.covered_cells = torch.ones((size, size), dtype=torch.int)
        
        indices = torch.randperm(size * size)[:num_mines]
        self.cells.view(-1)[indices] = 1

        for x in range(size):
            for y in range(size):
                if self.cells[y][x]:
                    neighbours = self.get_neighbours(x,y)

                    for neighbour in neighbours:
                        near_x, near_y = neighbour
                        self.numbers[near_y][near_x] += 1


        self.game_over = False
        self.win = False

    def uncover_cell(self, x: int, y: int):
        if not self.flags[y][x]:
            if self.cells[y][x]:
                self.game_over = True
                return

            self.covered_cells[y][x] = 0

            if self.numbers[y][x] == 0:
                stack = []
                stack.extend(self.get_neighbours(x, y))

                while len(stack) > 0:
                    neighbour = stack.pop()
                    near_x, near_y = neighbour

                    if not self.flags[near_y][near_x] and self.covered_cells[near_y][near_x] and not self.cells[near_y][near_x]:
                        self.covered_cells[near_y][near_x] = 0

                        if self.numbers[near_y][near_x] == 0:
                            stack.extend(self.get_neighbours(near_x, near_y))


    def place_flag(self, x: int, y: int):
        self.flags[y][x] = 1 - self.flags[y][x]

    def check_game_over(self):
        if torch.equal(self.covered_cells, self.cells):
            self.game_over = True
            self.win = True

    def get_neighbours(self, x: int, y: int):
        neighbours = [(x-1, y-1), (x-1, y), (x-1, y+1), (x, y-1), (x, y+1), (x+1, y-1), (x+1, y), (x+1, y+1)]

        to_return = []
        for neighbour in neighbours:
            x, y = neighbour
            if x >= 0 and y >= 0 and x < self.size and y < self.size:
                to_return.append(neighbour)

        return to_return

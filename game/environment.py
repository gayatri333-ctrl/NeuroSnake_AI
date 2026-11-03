import numpy as np
import pygame
from .snake import Snake

class SnakeEnvironment:
    def __init__(self, width=20, height=20, cell_size=25, render=False):
        self.width = width
        self.height = height
        self.cell_size = cell_size
        self.render_mode = render
        self.snake = Snake(width, height)
        self.previous_distance = None
        self.steps_without_food = 0
        self.max_steps_without_food = width * height * 2
        self.screen = None
        self.clock = None

    def reset(self):
        self.snake.reset()
        self.previous_distance = self.snake.distance_to_food()
        self.steps_without_food = 0
        return self.get_state()

    def _danger(self, direction):
        hx, hy = self.snake.head
        nx, ny = hx + direction[0], hy + direction[1]
        return (
            nx < 0 or nx >= self.width or
            ny < 0 or ny >= self.height or
            (nx, ny) in self.snake.body
        )

    def get_state(self):
        dx, dy = self.snake.direction

        right = (-dy, dx)
        left = (dy, -dx)

        state = [
            float(self._danger((dx, dy))),
            float(self._danger(right)),
            float(self._danger(left)),
            float(dx == 1),
            float(dx == -1),
            float(dy == 1),
            float(dy == -1),
            float(self.snake.food[0] < self.snake.head[0]),
            float(self.snake.food[0] > self.snake.head[0]),
            float(self.snake.food[1] < self.snake.head[1]),
            float(self.snake.food[1] > self.snake.head[1]),
        ]
        return np.array(state, dtype=np.float32)

    def step(self, action):
        current_distance = self.snake.distance_to_food()
        reward, done, ate = self.snake.step(action)

        if ate:
            self.steps_without_food = 0
        else:
            self.steps_without_food += 1
            new_distance = self.snake.distance_to_food()
            if new_distance < current_distance:
                reward += 0.15
            elif new_distance > current_distance:
                reward -= 0.15
            reward -= 0.01

        if self.steps_without_food >= self.max_steps_without_food:
            done = True
            self.snake.done = True
            reward -= 5

        self.previous_distance = self.snake.distance_to_food()
        return self.get_state(), reward, done, {
            "score": self.snake.score,
            "ate": ate,
        }

    def render(self):
        if not self.render_mode:
            return

        if self.screen is None:
            pygame.init()
            self.screen = pygame.display.set_mode(
                (self.width * self.cell_size, self.height * self.cell_size)
            )
            pygame.display.set_caption("NeuroSnake AI")

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                raise SystemExit

        self.screen.fill((18, 18, 18))

        for x in range(self.width):
            for y in range(self.height):
                pygame.draw.rect(
                    self.screen,
                    (35, 35, 35),
                    (x * self.cell_size, y * self.cell_size,
                     self.cell_size, self.cell_size),
                    1,
                )

        for i, (x, y) in enumerate(self.snake.body):
            color = (60, 220, 100) if i == 0 else (30, 170, 80)
            pygame.draw.rect(
                self.screen,
                color,
                (x * self.cell_size + 2, y * self.cell_size + 2,
                 self.cell_size - 4, self.cell_size - 4),
            )

        fx, fy = self.snake.food
        pygame.draw.rect(
            self.screen,
            (235, 70, 70),
            (fx * self.cell_size + 3, fy * self.cell_size + 3,
             self.cell_size - 6, self.cell_size - 6),
        )

        pygame.display.flip()
        if self.clock is None:
            self.clock = pygame.time.Clock()
        self.clock.tick(15)

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None

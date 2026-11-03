from collections import deque
import random

class Snake:
    def __init__(self, width=20, height=20):
        self.width = width
        self.height = height
        self.reset()

    def reset(self):
        cx, cy = self.width // 2, self.height // 2
        self.body = deque([(cx, cy), (cx - 1, cy), (cx - 2, cy)])
        self.direction = (1, 0)
        self.score = 0
        self.food = self._spawn_food()
        self.done = False

    @property
    def head(self):
        return self.body[0]

    def _spawn_food(self):
        free = [
            (x, y)
            for x in range(self.width)
            for y in range(self.height)
            if (x, y) not in self.body
        ]
        return random.choice(free)

    def step(self, action):
        # 0 = straight, 1 = right, 2 = left
        dx, dy = self.direction
        if action == 1:
            dx, dy = -dy, dx
        elif action == 2:
            dx, dy = dy, -dx

        self.direction = (dx, dy)
        new_head = (self.head[0] + dx, self.head[1] + dy)

        hit_wall = not (0 <= new_head[0] < self.width and 0 <= new_head[1] < self.height)
        hit_body = new_head in self.body

        if hit_wall or hit_body:
            self.done = True
            return -10, True, False

        self.body.appendleft(new_head)

        ate = new_head == self.food
        if ate:
            self.score += 1
            self.food = self._spawn_food()
            return 10, False, True

        self.body.pop()
        return 0, False, False

    def distance_to_food(self):
        return abs(self.head[0] - self.food[0]) + abs(self.head[1] - self.food[1])

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pygame
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from game.environment import SnakeEnvironment
from agents.dqn_agent import DQNAgent


class ProfessionalDashboard:
    BG = (7, 10, 14)
    PANEL = (13, 17, 24)
    PANEL_2 = (17, 22, 30)
    BORDER = (42, 50, 64)
    TEXT = (225, 232, 240)
    MUTED = (125, 137, 153)
    GREEN = (42, 220, 130)
    BLUE = (55, 145, 255)
    RED = (255, 75, 85)
    YELLOW = (245, 190, 55)
    CYAN = (65, 205, 220)

    def __init__(self, env, agent, width=1500, height=900):
        pygame.init()
        pygame.font.init()

        self.env = env
        self.agent = agent
        self.width = width
        self.height = height
        self.running = True
        self.paused = False
        self.speed = 12
        self.episode = 0
        self.best_score = 0
        self.last_reward = 0.0
        self.score_history = []
        self.max_history = 100
        self.current_q = np.zeros(3, dtype=np.float32)
        self.current_state = np.zeros(11, dtype=np.float32)
        self.last_action = 0
        self.total_reward = 0.0
        self.font_cache = {}
        self.network_cache = None

        self.screen = pygame.display.set_mode(
            (self.width, self.height),
            pygame.RESIZABLE
        )
        pygame.display.set_caption("NeuroSnake AI | Reinforcement Learning Monitor")
        self.clock = pygame.time.Clock()

    def font(self, size, bold=False):
        key = (size, bold)
        if key not in self.font_cache:
            self.font_cache[key] = pygame.font.SysFont(
                "consolas", size, bold=bold
            )
        return self.font_cache[key]

    def text(self, value, x, y, size=15, color=None, bold=False):
        color = color or self.TEXT
        surface = self.font(size, bold).render(str(value), True, color)
        self.screen.blit(surface, (int(x), int(y)))
        return surface.get_width()

    def panel(self, rect, title=None, subtitle=None):
        pygame.draw.rect(
            self.screen,
            self.PANEL,
            rect,
            border_radius=12
        )
        pygame.draw.rect(
            self.screen,
            self.BORDER,
            rect,
            width=1,
            border_radius=12
        )
        if title:
            self.text(
                title,
                rect.x + 18,
                rect.y + 14,
                18,
                self.TEXT,
                True
            )
        if subtitle:
            self.text(
                subtitle,
                rect.x + 18,
                rect.y + 39,
                11,
                self.MUTED
            )

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False

            elif event.type == pygame.VIDEORESIZE:
                self.width = max(1100, event.w)
                self.height = max(700, event.h)
                self.screen = pygame.display.set_mode(
                    (self.width, self.height),
                    pygame.RESIZABLE
                )

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False

                elif event.key == pygame.K_SPACE:
                    self.paused = not self.paused

                elif event.key in (pygame.K_UP, pygame.K_RIGHT):
                    self.speed = min(30, self.speed + 2)

                elif event.key == pygame.K_DOWN:
                    self.speed = max(2, self.speed - 2)

                elif event.key == pygame.K_F11:
                    pygame.display.toggle_fullscreen()

        return self.running

    def get_q_values(self, state):
        tensor = torch.tensor(
            np.asarray(state),
            dtype=torch.float32,
            device=self.agent.device
        ).flatten().unsqueeze(0)

        with torch.no_grad():
            output = self.agent.policy_net(tensor)

            if isinstance(output, tuple):
                output = output[-1]

            return output[0].detach().cpu().numpy()

    def get_network_data(self, state):
        model = self.agent.policy_net

        try:
            x = torch.tensor(
                np.asarray(state),
                dtype=torch.float32,
                device=self.agent.device
            ).flatten().unsqueeze(0)

            feature = model.feature

            h1_linear = feature[0](x)
            h1 = torch.relu(h1_linear)

            h2_linear = feature[2](h1)
            h2 = torch.relu(h2_linear)

            with torch.no_grad():
                q = model(x)
                if isinstance(q, tuple):
                    q = q[-1]
                q = q[0]

            w1 = feature[0].weight.detach().cpu().numpy()
            w2 = feature[2].weight.detach().cpu().numpy()

            if getattr(model, "dueling", False):
                with torch.no_grad():
                    value = model.value(h2)
                    advantage = model.advantage(h2)
                    q2 = value + advantage - advantage.mean(dim=1, keepdim=True)

                value_branch = model.value
                adv_branch = model.advantage

                # Local effective hidden2 -> Q weights. This uses the actual
                # Dueling DQN branches and activation masks.
                h2_detached = h2.detach().clone().requires_grad_(True)
                value2 = value_branch(h2_detached)
                adv2 = adv_branch(h2_detached)
                q2_grad = value2 + adv2 - adv2.mean(dim=1, keepdim=True)

                output_weights = []
                for i in range(3):
                    grad = torch.autograd.grad(
                        q2_grad[0, i],
                        h2_detached,
                        retain_graph=True,
                        allow_unused=True
                    )[0]
                    if grad is None:
                        grad = torch.zeros_like(h2_detached)
                    output_weights.append(
                        grad[0].detach().cpu().numpy()
                    )

                w3 = np.stack(output_weights, axis=0)
            else:
                w3 = model.head.weight.detach().cpu().numpy()

            return {
                "input": x[0].detach().cpu().numpy(),
                "h1": h1[0].detach().cpu().numpy(),
                "h2": h2[0].detach().cpu().numpy(),
                "q": q.detach().cpu().numpy(),
                "w1": w1,
                "w2": w2,
                "w3": w3,
            }

        except Exception:
            return None

    def sample_indices(self, count, maximum=12):
        if count <= maximum:
            return list(range(count))
        return np.linspace(0, count - 1, maximum).round().astype(int).tolist()

    def node_positions(self, x, top, bottom, count):
        if count <= 1:
            return [(x, (top + bottom) // 2)]
        spacing = (bottom - top) / (count - 1)
        return [
            (int(x), int(top + i * spacing))
            for i in range(count)
        ]

    def weight_color(self, weight, max_abs):
        if max_abs <= 1e-9:
            return (80, 88, 100)

        strength = min(abs(float(weight)) / max_abs, 1.0)
        alpha = int(55 + 200 * strength)

        if weight >= 0:
            return (
                25,
                min(255, 75 + alpha // 2),
                255
            )

        return (
            255,
            min(160, 50 + alpha // 3),
            min(160, 50 + alpha // 3)
        )

    def draw_network(self, state, q_values):
        data = self.get_network_data(state)

        panel = pygame.Rect(
            int(self.width * 0.51),
            135,
            int(self.width * 0.47),
            int(self.height * 0.58)
        )
        self.panel(
            panel,
            "DUELING DQN  •  LIVE NETWORK",
            "BLUE = POSITIVE WEIGHT    RED = NEGATIVE WEIGHT    NODE SIZE = ACTIVATION"
        )

        if data is None:
            self.text(
                "Unable to read network weights",
                panel.x + 30,
                panel.y + 90,
                14,
                self.RED
            )
            return

        arrays = [
            data["input"],
            data["h1"],
            data["h2"],
            data["q"]
        ]

        labels = ["STATE", "HIDDEN 1", "HIDDEN 2", "Q-VALUES"]
        selected = [
            self.sample_indices(len(arrays[0]), 11),
            self.sample_indices(len(arrays[1]), 12),
            self.sample_indices(len(arrays[2]), 12),
            [0, 1, 2]
        ]

        left = panel.x + 45
        right = panel.right - 45
        top = panel.y + 92
        bottom = panel.bottom - 80

        xs = np.linspace(left, right, 4).astype(int)
        positions = []

        for x, indices, label in zip(xs, selected, labels):
            node_positions = self.node_positions(
                x,
                top,
                bottom,
                len(indices)
            )
            positions.append(node_positions)
            label_surface = self.font(11, True).render(
                label,
                True,
                self.MUTED
            )
            self.screen.blit(
                label_surface,
                label_surface.get_rect(center=(x, panel.y + 69))
            )

        matrices = [
            data["w1"],
            data["w2"],
            data["w3"]
        ]

        for layer_index, matrix in enumerate(matrices):
            source_indices = selected[layer_index]
            target_indices = selected[layer_index + 1]

            max_abs = float(np.max(np.abs(matrix)))
            if max_abs <= 0:
                max_abs = 1.0

            for si, source_index in enumerate(source_indices):
                if source_index >= matrix.shape[1]:
                    continue

                for ti, target_index in enumerate(target_indices):
                    if target_index >= matrix.shape[0]:
                        continue

                    weight = float(matrix[target_index, source_index])

                    if abs(weight) < max_abs * 0.035:
                        continue

                    color = self.weight_color(weight, max_abs)
                    strength = min(abs(weight) / max_abs, 1.0)
                    line_width = 1 if strength < 0.5 else 2

                    pygame.draw.line(
                        self.screen,
                        color,
                        positions[layer_index][si],
                        positions[layer_index + 1][ti],
                        line_width
                    )

        for layer_index, node_positions in enumerate(positions):
            values = arrays[layer_index]
            indices = selected[layer_index]

            if layer_index == 3:
                max_q = max(0.001, float(np.max(np.abs(values))))
            else:
                max_q = max(0.001, float(np.max(np.abs(values))))

            for node_index, (x, y) in enumerate(node_positions):
                actual_index = indices[node_index]
                value = float(values[actual_index])
                strength = min(abs(value) / max_q, 1.0)
                radius = int(6 + 8 * strength)
                radius = max(6, min(radius, 14))

                if layer_index == 0:
                    color = self.BLUE
                elif layer_index == 3:
                    color = self.GREEN if value >= 0 else self.RED
                else:
                    color = (
                        int(65 + 80 * strength),
                        int(120 + 100 * strength),
                        int(160 + 80 * strength)
                    )

                pygame.draw.circle(
                    self.screen,
                    (*color, ) if len(color) == 3 else color,
                    (x, y),
                    radius
                )
                pygame.draw.circle(
                    self.screen,
                    (225, 232, 240),
                    (x, y),
                    radius,
                    1
                )

        q_x = panel.right - 250
        q_y = panel.bottom - 130
        actions = ["STRAIGHT", "RIGHT", "LEFT"]
        best_action = int(np.argmax(q_values))

        for i, action in enumerate(actions):
            rect = pygame.Rect(q_x, q_y + i * 35, 220, 28)
            selected_action = i == best_action

            pygame.draw.rect(
                self.screen,
                (25, 135, 82) if selected_action else self.PANEL_2,
                rect,
                border_radius=7
            )

            if selected_action:
                pygame.draw.rect(
                    self.screen,
                    self.GREEN,
                    rect,
                    width=2,
                    border_radius=7
                )

            self.text(
                ("▣ " if selected_action else "  ") +
                f"{action:<8} {float(q_values[i]):+.3f}",
                rect.x + 10,
                rect.y + 6,
                12,
                self.TEXT if selected_action else self.MUTED,
                selected_action
            )

    def draw_game(self):
        panel = pygame.Rect(
            20,
            135,
            int(self.width * 0.48),
            int(self.height * 0.58)
        )
        self.panel(
            panel,
            "SNAKE ENVIRONMENT",
            "LIVE AGENT STATE  •  FOOD  •  DIRECTION  •  BODY"
        )

        board_size = min(
            panel.width - 40,
            panel.height - 90
        )
        board_x = panel.x + 20
        board_y = panel.y + 70
        cell = board_size / self.env.width

        pygame.draw.rect(
            self.screen,
            (5, 8, 11),
            (board_x, board_y, board_size, board_size),
            border_radius=6
        )

        for x in range(self.env.width + 1):
            px = int(board_x + x * cell)
            pygame.draw.line(
                self.screen,
                (24, 31, 40),
                (px, board_y),
                (px, board_y + board_size),
                1
            )

        for y in range(self.env.height + 1):
            py = int(board_y + y * cell)
            pygame.draw.line(
                self.screen,
                (24, 31, 40),
                (board_x, py),
                (board_x + board_size, py),
                1
            )

        body = self.env.snake.body

        for index, (x, y) in enumerate(body):
            rect = pygame.Rect(
                int(board_x + x * cell + 2),
                int(board_y + y * cell + 2),
                max(3, int(cell - 4)),
                max(3, int(cell - 4))
            )

            color = self.GREEN if index == 0 else (25, 165, 85)
            pygame.draw.rect(
                self.screen,
                color,
                rect,
                border_radius=4
            )

            if index == 0:
                pygame.draw.rect(
                    self.screen,
                    (180, 255, 215),
                    rect,
                    width=2,
                    border_radius=4
                )

        fx, fy = self.env.snake.food
        food_rect = pygame.Rect(
            int(board_x + fx * cell + 4),
            int(board_y + fy * cell + 4),
            max(3, int(cell - 8)),
            max(3, int(cell - 8))
        )

        pygame.draw.rect(
            self.screen,
            self.RED,
            food_rect,
            border_radius=5
        )

        # Head direction indicator.
        hx, hy = self.env.snake.head
        dx, dy = self.env.snake.direction
        cx = board_x + (hx + 0.5) * cell
        cy = board_y + (hy + 0.5) * cell
        ex = cx + dx * cell * 0.32
        ey = cy + dy * cell * 0.32

        pygame.draw.line(
            self.screen,
            (240, 255, 245),
            (int(cx), int(cy)),
            (int(ex), int(ey)),
            3
        )

        direction_names = {
            (1, 0): "RIGHT",
            (-1, 0): "LEFT",
            (0, 1): "DOWN",
            (0, -1): "UP"
        }

        direction = direction_names.get(
            tuple(self.env.snake.direction),
            "UNKNOWN"
        )

        self.text(
            f"DIRECTION  {direction}",
            panel.x + 20,
            panel.bottom - 27,
            12,
            self.GREEN,
            True
        )

        self.text(
            f"BODY LENGTH  {len(body)}",
            panel.x + 260,
            panel.bottom - 27,
            12,
            self.MUTED
        )

    def draw_top_bar(self):
        self.screen.fill(self.BG)

        self.text(
            "NEUROSNAKE",
            25,
            18,
            22,
            self.GREEN,
            True
        )
        self.text(
            "REINFORCEMENT LEARNING MONITOR",
            190,
            21,
            12,
            self.MUTED,
            True
        )

        self.text(
            "● LIVE" if not self.paused else "● PAUSED",
            self.width - 105,
            22,
            11,
            self.GREEN if not self.paused else self.YELLOW,
            True
        )

        pygame.draw.line(
            self.screen,
            self.BORDER,
            (25, 55),
            (self.width - 25, 55),
            1
        )

        cards = [
            ("EPISODE", str(self.episode), self.TEXT),
            ("SCORE", str(self.env.snake.score), self.GREEN),
            ("BEST", str(self.best_score), self.YELLOW),
            ("REWARD", f"{self.last_reward:+.3f}", self.BLUE),
            ("EPSILON", f"{self.agent.epsilon:.3f}", self.RED),
        ]

        card_y = 72
        card_w = min(210, int((self.width - 100) / 5))
        gap = 15

        for i, (label, value, color) in enumerate(cards):
            x = 25 + i * (card_w + gap)
            rect = pygame.Rect(x, card_y, card_w, 48)

            pygame.draw.rect(
                self.screen,
                self.PANEL,
                rect,
                border_radius=9
            )
            pygame.draw.rect(
                self.screen,
                self.BORDER,
                rect,
                1,
                border_radius=9
            )

            self.text(label, x + 12, card_y + 7, 9, self.MUTED, True)
            self.text(value, x + 12, card_y + 22, 16, color, True)

    def state_values(self):
        state = self.current_state
        labels = [
            "Danger Straight",
            "Danger Right",
            "Danger Left",
            "Direction Right",
            "Direction Left",
            "Direction Down",
            "Direction Up",
            "Food Left",
            "Food Right",
            "Food Up",
            "Food Down",
        ]
        return labels, state

    def draw_bottom(self):
        y = int(self.height * 0.745)
        h = self.height - y - 20

        left_w = int(self.width * 0.33)
        center_w = int(self.width * 0.39)
        right_w = self.width - left_w - center_w - 65

        left = pygame.Rect(20, y, left_w, h)
        center = pygame.Rect(35 + left_w, y, center_w, h)
        right = pygame.Rect(50 + left_w + center_w, y, right_w, h)

        self.panel(left, "CURRENT STATE", "11 FEATURES SENT TO THE DQN")
        self.panel(center, "SCORE HISTORY", "LAST 100 EPISODES")
        self.panel(right, "AI PERFORMANCE", "LIVE CONTROL / METRICS")

        labels, values = self.state_values()

        half = math.ceil(len(labels) / 2)
        for column in range(2):
            start = column * half
            end = min(start + half, len(labels))
            x = left.x + 18 + column * int(left.width / 2)

            for i in range(start, end):
                value = int(values[i]) if values[i] in (0, 1) else float(values[i])
                color = self.RED if "Danger" in labels[i] and value else self.GREEN
                self.text(
                    f"{labels[i][:16]:<17} {value}",
                    x,
                    left.y + 65 + (i - start) * 21,
                    10,
                    color if value else self.MUTED
                )

        if len(self.score_history) < 2:
            self.text(
                "Waiting for episode history...",
                center.x + 20,
                center.y + 75,
                12,
                self.MUTED
            )
        else:
            chart = pygame.Rect(
                center.x + 20,
                center.y + 65,
                center.width - 40,
                center.height - 90
            )

            pygame.draw.rect(
                self.screen,
                (9, 12, 17),
                chart,
                border_radius=6
            )

            scores = self.score_history[-self.max_history:]
            max_score = max(1, max(scores))

            for i in range(1, 5):
                gy = chart.bottom - int(i * chart.height / 5)
                pygame.draw.line(
                    self.screen,
                    (27, 34, 44),
                    (chart.x, gy),
                    (chart.right, gy),
                    1
                )

            points = []
            for i, score in enumerate(scores):
                px = chart.x + int(
                    i * chart.width / max(1, len(scores) - 1)
                )
                py = chart.bottom - int(
                    score / max_score * (chart.height - 10)
                )
                points.append((px, py))

            if len(points) >= 2:
                pygame.draw.lines(
                    self.screen,
                    self.GREEN,
                    False,
                    points,
                    2
                )

            if points:
                pygame.draw.circle(
                    self.screen,
                    self.GREEN,
                    points[-1],
                    4
                )

        avg = (
            float(np.mean(self.score_history[-100:]))
            if self.score_history else 0.0
        )

        best_action = int(np.argmax(self.current_q))
        action_names = ["STRAIGHT", "RIGHT", "LEFT"]

        metrics = [
            ("BEST SCORE", self.best_score, self.YELLOW),
            ("AVG SCORE", f"{avg:.2f}", self.BLUE),
            ("AI SPEED", f"{self.speed} FPS", self.GREEN),
            ("ACTION", action_names[best_action], self.GREEN),
            ("BODY", len(self.env.snake.body), self.TEXT),
        ]

        for i, (label, value, color) in enumerate(metrics):
            self.text(
                label,
                right.x + 18,
                right.y + 62 + i * 27,
                10,
                self.MUTED,
                True
            )
            self.text(
                value,
                right.x + 130,
                right.y + 61 + i * 27,
                12,
                color,
                True
            )

        controls_y = right.bottom - 50
        self.text(
            "SPACE  Pause / Resume",
            right.x + 18,
            controls_y,
            10,
            self.MUTED
        )
        self.text(
            "↑ ↓  Speed    ESC  Exit",
            right.x + 18,
            controls_y + 18,
            10,
            self.MUTED
        )

    def draw(self, episode, best_score, reward, q_values, state):
        self.episode = episode
        self.best_score = best_score
        self.last_reward = reward
        self.current_q = np.asarray(q_values, dtype=np.float32)
        self.current_state = np.asarray(state, dtype=np.float32)

        self.draw_top_bar()
        self.draw_game()
        self.draw_network(state, q_values)
        self.draw_bottom()
        pygame.display.flip()

    def tick(self):
        self.clock.tick(self.speed)

    def close(self):
        pygame.quit()


def watch_model(model_path, model_type):
    env = SnakeEnvironment(
        width=20,
        height=20,
        cell_size=25,
        render=False
    )

    agent = DQNAgent(
        model_type=model_type,
        epsilon=0.0
    )

    print("Loading model:", model_path)
    agent.load(model_path)
    print("Model loaded successfully!")

    dashboard = ProfessionalDashboard(
        env,
        agent,
        width=1500,
        height=900
    )

    print("NeuroSnake AI live visualization started.")
    print("SPACE = pause/resume")
    print("UP/DOWN = speed")
    print("ESC = exit")
    print("The normal Windows title bar provides minimize, maximize and close.")

    episode = 0
    best_score = 0

    try:
        while dashboard.running:
            episode += 1
            state = env.reset()
            done = False
            total_reward = 0.0
            info = {"score": 0}

            while not done and dashboard.running:
                dashboard.handle_events()

                if not dashboard.running:
                    break

                if dashboard.paused:
                    q_values = dashboard.get_q_values(state)
                    dashboard.draw(
                        episode,
                        best_score,
                        dashboard.last_reward,
                        q_values,
                        state
                    )
                    dashboard.tick()
                    continue

                q_values = dashboard.get_q_values(state)
                action = agent.act(state, training=False)

                next_state, reward, done, info = env.step(action)
                total_reward += reward
                state = next_state

                best_score = max(
                    best_score,
                    int(info.get("score", 0))
                )

                dashboard.draw(
                    episode,
                    best_score,
                    reward,
                    q_values,
                    state
                )
                dashboard.tick()

            if dashboard.running:
                score = int(info.get("score", env.snake.score))
                dashboard.score_history.append(score)

                if len(dashboard.score_history) > dashboard.max_history:
                    dashboard.score_history.pop(0)

                print(
                    f"Episode {episode:4d} | "
                    f"Score {score:3d} | "
                    f"Reward {total_reward:+.3f} | "
                    f"Best {best_score:3d}"
                )

                time.sleep(0.15)

    except KeyboardInterrupt:
        print("\nStopped by user.")

    finally:
        dashboard.close()
        env.close()


def human_mode():
    env = SnakeEnvironment(
        width=20,
        height=20,
        cell_size=25,
        render=True
    )

    state = env.reset()

    action_map = {
        pygame.K_UP: 0,
        pygame.K_RIGHT: 1,
        pygame.K_LEFT: 2,
    }

    running = True

    print("Human mode started.")
    print("UP = straight | RIGHT = turn right | LEFT = turn left")
    print("Close the window to exit.")

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

                elif event.key in action_map:
                    state, reward, done, info = env.step(
                        action_map[event.key]
                    )

                    if done:
                        print(
                            f"Game Over | Score: {info['score']}"
                        )
                        state = env.reset()

        env.render()

    env.close()


def main():
    parser = argparse.ArgumentParser(
        description="NeuroSnake AI Professional Evaluation Dashboard"
    )

    parser.add_argument(
        "--model",
        default="models/neurosnake_dueling.pth"
    )

    parser.add_argument(
        "--model-type",
        choices=["dqn", "double", "dueling"],
        default="dueling"
    )

    parser.add_argument(
        "--human",
        action="store_true"
    )

    args = parser.parse_args()

    model_path = Path(args.model)

    if not model_path.is_absolute():
        model_path = ROOT / model_path

    if args.human:
        human_mode()
        return

    if not model_path.exists():
        print("ERROR: Model file not found:")
        print(model_path)
        print()
        print("Check that your trained model exists in the models folder.")
        return

    watch_model(
        str(model_path),
        args.model_type
    )


if __name__ == "__main__":
    main()

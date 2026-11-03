import os
import sys
import math
from collections import deque

import pygame
import torch


class LiveDashboard:

    BG = (8, 10, 14)
    PANEL = (15, 18, 25)
    PANEL_ALT = (19, 23, 31)

    BORDER = (42, 48, 61)
    GRID = (28, 33, 43)

    WHITE = (238, 242, 248)
    MUTED = (125, 135, 150)

    GREEN = (45, 220, 120)
    GREEN_DARK = (25, 115, 70)

    BLUE = (55, 145, 245)
    BLUE_DARK = (30, 80, 140)

    RED = (245, 75, 85)
    RED_DARK = (130, 45, 55)

    YELLOW = (245, 190, 70)

    def __init__(self, env, agent):

        os.environ["SDL_VIDEO_CENTERED"] = "1"

        self.env = env
        self.agent = agent

        self.running = True
        self.paused = False

        self.fps = 12

        self.min_width = 1200
        self.min_height = 720

        self.width = 1600
        self.height = 950

        pygame.init()

        pygame.display.set_caption(
            "NeuroSnake AI | Reinforcement Learning Monitor"
        )

        self.screen = pygame.display.set_mode(
            (self.width, self.height),
            pygame.RESIZABLE | pygame.DOUBLEBUF
        )

        self._enable_windows_controls()

        self.clock = pygame.time.Clock()

        self.font = pygame.font.SysFont(
            "consolas",
            15
        )

        self.small = pygame.font.SysFont(
            "consolas",
            12
        )

        self.medium = pygame.font.SysFont(
            "consolas",
            17,
            bold=True
        )

        self.large = pygame.font.SysFont(
            "consolas",
            23,
            bold=True
        )

        self.title_font = pygame.font.SysFont(
            "consolas",
            28,
            bold=True
        )

        self.scores = deque(
            maxlen=100
        )

        self.rewards = deque(
            maxlen=100
        )

        self.best_score = 0

        self.activations = {}

        self.linear_layers = []

        self.network = None

        self._find_network_layers()

    # ==========================================================
    # WINDOWS WINDOW CONTROLS
    # ==========================================================

    def _enable_windows_controls(self):

        if sys.platform != "win32":
            return

        try:

            import ctypes

            hwnd = pygame.display.get_wm_info()["window"]

            GWL_STYLE = -16

            WS_MINIMIZEBOX = 0x00020000
            WS_MAXIMIZEBOX = 0x00010000
            WS_THICKFRAME = 0x00040000
            WS_SYSMENU = 0x00080000

            style = ctypes.windll.user32.GetWindowLongW(
                hwnd,
                GWL_STYLE
            )

            style |= (
                WS_MINIMIZEBOX
                | WS_MAXIMIZEBOX
                | WS_THICKFRAME
                | WS_SYSMENU
            )

            ctypes.windll.user32.SetWindowLongW(
                hwnd,
                GWL_STYLE,
                style
            )

            SWP_NOMOVE = 0x0002
            SWP_NOSIZE = 0x0001
            SWP_NOZORDER = 0x0004
            SWP_FRAMECHANGED = 0x0020

            ctypes.windll.user32.SetWindowPos(
                hwnd,
                0,
                0,
                0,
                0,
                0,
                SWP_NOMOVE
                | SWP_NOSIZE
                | SWP_NOZORDER
                | SWP_FRAMECHANGED
            )

        except Exception:
            pass

    # ==========================================================
    # NETWORK
    # ==========================================================

    def _find_network_layers(self):

        self.network = getattr(
            self.agent,
            "policy_net",
            None
        )

        if self.network is None:

            self.network = getattr(
                self.agent,
                "model",
                None
            )

        if self.network is None:
            return

        for name, module in self.network.named_modules():

            if isinstance(
                module,
                torch.nn.Linear
            ):

                self.linear_layers.append(
                    (name, module)
                )

                module.register_forward_hook(
                    self._make_activation_hook(name)
                )

    def _make_activation_hook(self, name):

        def hook(module, inputs, output):

            try:

                if isinstance(
                    output,
                    tuple
                ):

                    output = output[0]

                values = (
                    output
                    .detach()
                    .cpu()
                    .flatten()
                    .numpy()
                )

                self.activations[name] = values

            except Exception:
                pass

        return hook

    # ==========================================================
    # TEXT
    # ==========================================================

    def draw_text(
        self,
        text,
        x,
        y,
        font=None,
        color=None
    ):

        font = font or self.font
        color = color or self.WHITE

        surface = font.render(
            str(text),
            True,
            color
        )

        self.screen.blit(
            surface,
            (int(x), int(y))
        )

    # ==========================================================
    # PANEL
    # ==========================================================

    def draw_panel(
        self,
        rect,
        title=None
    ):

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
            1,
            border_radius=12
        )

        if title:

            self.draw_text(
                title,
                rect.x + 18,
                rect.y + 13,
                self.medium,
                self.WHITE
            )

    # ==========================================================
    # EVENT HANDLING
    # ==========================================================

    def handle_events(self):

        for event in pygame.event.get():

            if event.type == pygame.QUIT:

                self.running = False

            elif event.type == pygame.VIDEORESIZE:

                self.width = max(
                    self.min_width,
                    event.w
                )

                self.height = max(
                    self.min_height,
                    event.h
                )

                self.screen = pygame.display.set_mode(
                    (
                        self.width,
                        self.height
                    ),
                    pygame.RESIZABLE
                    | pygame.DOUBLEBUF
                )

            elif event.type == pygame.KEYDOWN:

                if event.key == pygame.K_SPACE:

                    self.paused = not self.paused

                elif event.key == pygame.K_UP:

                    self.fps = min(
                        60,
                        self.fps + 2
                    )

                elif event.key == pygame.K_DOWN:

                    self.fps = max(
                        2,
                        self.fps - 2
                    )

                elif event.key == pygame.K_ESCAPE:

                    self.running = False

        return self.running

    # ==========================================================
    # HEADER
    # ==========================================================

    def draw_header(
        self,
        episode,
        score,
        reward
    ):

        margin = 24

        self.draw_text(
            "NEUROSNAKE",
            margin,
            18,
            self.title_font,
            self.GREEN
        )

        self.draw_text(
            "REINFORCEMENT LEARNING MONITOR",
            margin + 205,
            28,
            self.small,
            self.MUTED
        )

        status_text = (
            "PAUSED"
            if self.paused
            else "● LIVE"
        )

        status_color = (
            self.YELLOW
            if self.paused
            else self.GREEN
        )

        self.draw_text(
            status_text,
            self.width - 95,
            26,
            self.small,
            status_color
        )

        pygame.draw.line(
            self.screen,
            self.BORDER,
            (
                margin,
                58
            ),
            (
                self.width - margin,
                58
            ),
            1
        )

        card_y = 72

        card_width = 175
        card_height = 65
        gap = 15

        epsilon = getattr(
            self.agent,
            "epsilon",
            0.0
        )

        cards = [

            (
                "EPISODE",
                str(episode),
                self.WHITE
            ),

            (
                "SCORE",
                str(score),
                self.GREEN
            ),

            (
                "BEST",
                str(self.best_score),
                self.YELLOW
            ),

            (
                "REWARD",
                f"{reward:+.3f}",
                self.BLUE
            ),

            (
                "EPSILON",
                f"{epsilon:.3f}",
                self.RED
            )
        ]

        for i, (
            label,
            value,
            color
        ) in enumerate(cards):

            x = (
                margin
                + i * (
                    card_width + gap
                )
            )

            rect = pygame.Rect(
                x,
                card_y,
                card_width,
                card_height
            )

            self.draw_panel(
                rect
            )

            self.draw_text(
                label,
                x + 14,
                card_y + 10,
                self.small,
                self.MUTED
            )

            self.draw_text(
                value,
                x + 14,
                card_y + 32,
                self.medium,
                color
            )

    # ==========================================================
    # SNAKE DIRECTION
    # ==========================================================

    def get_direction(self):

        body = getattr(
            self.env.snake,
            "body",
            []
        )

        if len(body) < 2:
            return "UNKNOWN"

        hx, hy = body[0]
        tx, ty = body[1]

        dx = hx - tx
        dy = hy - ty

        if dx > 0:
            return "RIGHT"

        if dx < 0:
            return "LEFT"

        if dy > 0:
            return "DOWN"

        return "UP"

    # ==========================================================
    # FOOD
    # ==========================================================

    def get_food_position(self):

        food = getattr(
            self.env.snake,
            "food",
            None
        )

        if food is not None:
            return food

        food = getattr(
            self.env.snake,
            "food_pos",
            None
        )

        return food

    # ==========================================================
    # DANGER
    # ==========================================================

    def get_danger_values(self):

        body = getattr(
            self.env.snake,
            "body",
            []
        )

        if not body:
            return [0, 0, 0]

        body_set = set(body)

        hx, hy = body[0]

        direction = self.get_direction()

        directions = {

            "UP": [
                (0, -1),
                (1, 0),
                (-1, 0)
            ],

            "RIGHT": [
                (1, 0),
                (0, 1),
                (0, -1)
            ],

            "DOWN": [
                (0, 1),
                (-1, 0),
                (1, 0)
            ],

            "LEFT": [
                (-1, 0),
                (0, -1),
                (0, 1)
            ]
        }

        checks = directions.get(
            direction,
            directions["UP"]
        )

        result = []

        width = getattr(
            self.env,
            "width",
            20
        )

        height = getattr(
            self.env,
            "height",
            20
        )

        for dx, dy in checks:

            nx = hx + dx
            ny = hy + dy

            danger = (

                nx < 0

                or nx >= width

                or ny < 0

                or ny >= height

                or (nx, ny) in body_set

            )

            result.append(
                int(danger)
            )

        return result

    # ==========================================================
    # STATE INFORMATION
    # ==========================================================

    def get_state_information(self):

        body = getattr(
            self.env.snake,
            "body",
            []
        )

        food = self.get_food_position()

        if not body or food is None:

            return {

                "Danger Straight": 0,

                "Danger Right": 0,

                "Danger Left": 0,

                "Food Left": 0,

                "Food Right": 0,

                "Food Up": 0,

                "Food Down": 0,

                "Food Distance": 0
            }

        hx, hy = body[0]

        fx, fy = food

        dx = fx - hx
        dy = fy - hy

        danger = self.get_danger_values()

        return {

            "Danger Straight": danger[0],

            "Danger Right": danger[1],

            "Danger Left": danger[2],

            "Food Left": int(dx < 0),

            "Food Right": int(dx > 0),

            "Food Up": int(dy < 0),

            "Food Down": int(dy > 0),

            "Food Distance":
                abs(dx) + abs(dy)
        }

    # ==========================================================
    # GAME BOARD
    # ==========================================================

    def draw_game(self):

        margin = 24

        top = 155

        available_width = (
            self.width * 0.47
        )

        available_height = (
            self.height * 0.64
        )

        panel_width = int(
            available_width
        )

        panel_height = int(
            available_height
        )

        rect = pygame.Rect(
            margin,
            top,
            panel_width,
            panel_height
        )

        self.draw_panel(
            rect,
            "SNAKE ENVIRONMENT"
        )

        board_margin = 22

        board_x = (
            rect.x + board_margin
        )

        board_y = (
            rect.y + 52
        )

        board_size = min(
            rect.width - 44,
            rect.height - 75
        )

        board_size = int(
            board_size
        )

        pygame.draw.rect(
            self.screen,
            (6, 8, 12),
            (
                board_x,
                board_y,
                board_size,
                board_size
            ),
            border_radius=8
        )

        grid_width = getattr(
            self.env,
            "width",
            20
        )

        grid_height = getattr(
            self.env,
            "height",
            20
        )

        cell_x = (
            board_size /
            grid_width
        )

        cell_y = (
            board_size /
            grid_height
        )

        for x in range(
            grid_width
        ):

            for y in range(
                grid_height
            ):

                px = int(
                    board_x +
                    x * cell_x
                )

                py = int(
                    board_y +
                    y * cell_y
                )

                pygame.draw.rect(
                    self.screen,
                    self.GRID,
                    (
                        px,
                        py,
                        max(
                            1,
                            int(cell_x)
                        ),
                        max(
                            1,
                            int(cell_y)
                        )
                    ),
                    1
                )

        body = getattr(
            self.env.snake,
            "body",
            []
        )

        for index, (
            x,
            y
        ) in enumerate(body):

            px = int(
                board_x +
                x * cell_x
            )

            py = int(
                board_y +
                y * cell_y
            )

            padding = 3

            if index == 0:

                color = self.GREEN

            else:

                fade = max(
                    80,
                    180 - index * 4
                )

                color = (
                    25,
                    fade,
                    85
                )

            pygame.draw.rect(
                self.screen,
                color,
                (
                    px + padding,
                    py + padding,
                    max(
                        4,
                        int(cell_x) - padding * 2
                    ),
                    max(
                        4,
                        int(cell_y) - padding * 2
                    )
                ),
                border_radius=5
            )

        food = self.get_food_position()

        if food is not None:

            fx, fy = food

            px = int(
                board_x +
                fx * cell_x
            )

            py = int(
                board_y +
                fy * cell_y
            )

            food_size = max(
                8,
                int(
                    min(
                        cell_x,
                        cell_y
                    ) * 0.65
                )
            )

            food_rect = pygame.Rect(
                px + int(cell_x / 2 - food_size / 2),
                py + int(cell_y / 2 - food_size / 2),
                food_size,
                food_size
            )

            pygame.draw.rect(
                self.screen,
                self.RED,
                food_rect,
                border_radius=5
            )

        direction = self.get_direction()

        self.draw_text(
            f"DIRECTION  {direction}",
            board_x,
            rect.bottom - 29,
            self.small,
            self.GREEN
        )

        self.draw_text(
            f"BODY LENGTH  {len(body)}",
            board_x + 210,
            rect.bottom - 29,
            self.small,
            self.MUTED
        )

    # ==========================================================
    # NETWORK
    # ==========================================================

    def draw_network(
        self,
        q_values
    ):

        margin = 24

        top = 155

        left = int(
            self.width * 0.49
        )

        panel_width = (
            self.width -
            left -
            margin
        )

        panel_height = int(
            self.height * 0.64
        )

        rect = pygame.Rect(
            left,
            top,
            panel_width,
            panel_height
        )

        self.draw_panel(
            rect,
            "DUELING DQN  •  LIVE NETWORK"
        )

        if not self.linear_layers:

            self.draw_text(
                "Neural network layers unavailable",
                rect.x + 25,
                rect.y + 100,
                self.font,
                self.RED
            )

            return

        layers = self.linear_layers[:3]

        if len(layers) == 0:
            return

        input_count = min(
            8,
            layers[0][1].in_features
        )

        hidden_counts = [

            min(
                8,
                layer.out_features
            )

            for _, layer in layers
        ]

        counts = [
            input_count
        ] + hidden_counts

        x_left = rect.x + 55
        x_right = rect.right - 120

        usable_width = (
            x_right -
            x_left
        )

        if len(counts) == 1:

            x_positions = [
                x_left
            ]

        else:

            spacing = (
                usable_width /
                (len(counts) - 1)
            )

            x_positions = [

                int(
                    x_left +
                    i * spacing
                )

                for i in range(
                    len(counts)
                )
            ]

        node_positions = []

        top_y = rect.y + 85
        bottom_y = rect.bottom - 120

        for count, x in zip(
            counts,
            x_positions
        ):

            if count <= 1:

                ys = [
                    int(
                        (
                            top_y +
                            bottom_y
                        ) / 2
                    )
                ]

            else:

                spacing = (
                    bottom_y -
                    top_y
                ) / (
                    count - 1
                )

                ys = [

                    int(
                        top_y +
                        i * spacing
                    )

                    for i in range(
                        count
                    )
                ]

            node_positions.append(
                [
                    (
                        x,
                        y
                    )

                    for y in ys
                ]
            )

        headings = [

            "STATE",

            "HIDDEN 1",

            "HIDDEN 2",

            "Q-VALUES"

        ]

        for i, heading in enumerate(
            headings[:len(node_positions)]
        ):

            self.draw_text(
                heading,
                x_positions[i] - 25,
                rect.y + 48,
                self.small,
                self.MUTED
            )

        # ------------------------------------------------------
        # CONNECTIONS
        # ------------------------------------------------------

        for layer_index in range(
            len(node_positions) - 1
        ):

            if layer_index >= len(layers):
                continue

            weight = (
                layers[layer_index][1]
                .weight
                .detach()
                .cpu()
            )

            max_weight = max(
                0.00001,
                float(
                    weight.abs().max()
                )
            )

            for i, p1 in enumerate(
                node_positions[layer_index]
            ):

                for j, p2 in enumerate(
                    node_positions[layer_index + 1]
                ):

                    if (
                        j >= weight.shape[0]
                        or i >= weight.shape[1]
                    ):
                        continue

                    w = float(
                        weight[j][i]
                    )

                    strength = (
                        abs(w) /
                        max_weight
                    )

                    if strength < 0.18:
                        continue

                    if w >= 0:

                        color = (
                            35,
                            105,
                            190
                        )

                    else:

                        color = (
                            180,
                            55,
                            65
                        )

                    alpha_strength = max(
                        70,
                        int(
                            80 +
                            strength * 150
                        )
                    )

                    color = (
                        min(
                            255,
                            int(
                                color[0] *
                                alpha_strength /
                                150
                            )
                        ),

                        min(
                            255,
                            int(
                                color[1] *
                                alpha_strength /
                                150
                            )
                        ),

                        min(
                            255,
                            int(
                                color[2] *
                                alpha_strength /
                                150
                            )
                        )
                    )

                    pygame.draw.line(
                        self.screen,
                        color,
                        p1,
                        p2,
                        1 if strength < 0.55 else 2
                    )

        # ------------------------------------------------------
        # NODES
        # ------------------------------------------------------

        for layer_index, nodes in enumerate(
            node_positions
        ):

            values = []

            if layer_index > 0:

                activation_index = (
                    layer_index - 1
                )

                if activation_index < len(
                    layers
                ):

                    name = layers[
                        activation_index
                    ][0]

                    values = (
                        self.activations.get(
                            name,
                            []
                        )
                    )

            for node_index, (
                x,
                y
            ) in enumerate(nodes):

                value = 0.0

                if node_index < len(values):

                    try:

                        value = float(
                            values[node_index]
                        )

                    except Exception:

                        value = 0.0

                strength = min(
                    1.0,
                    abs(value) / 5.0
                )

                radius = int(
                    7 +
                    strength * 6
                )

                if layer_index == 0:

                    color = (
                        70,
                        110,
                        155
                    )

                elif value >= 0:

                    color = (
                        45,
                        int(
                            120 +
                            100 * strength
                        ),
                        125
                    )

                else:

                    color = (
                        int(
                            140 +
                            90 * strength
                        ),
                        65,
                        75
                    )

                pygame.draw.circle(
                    self.screen,
                    color,
                    (
                        x,
                        y
                    ),
                    radius
                )

                pygame.draw.circle(
                    self.screen,
                    self.BORDER,
                    (
                        x,
                        y
                    ),
                    radius + 1,
                    1
                )

        # ------------------------------------------------------
        # Q VALUES
        # ------------------------------------------------------

        q_values = list(
            q_values
        )

        actions = [
            "STRAIGHT",
            "RIGHT",
            "LEFT"
        ]

        if q_values:

            best_index = max(
                range(
                    min(
                        len(actions),
                        len(q_values)
                    )
                ),
                key=lambda i:
                q_values[i]
            )

        else:

            best_index = -1

        q_x = rect.right - 285

        q_y = rect.bottom - 175

        for i, action in enumerate(
            actions
        ):

            if i >= len(q_values):
                break

            q = float(
                q_values[i]
            )

            selected = (
                i == best_index
            )

            card = pygame.Rect(
                q_x,
                q_y + i * 45,
                250,
                36
            )

            if selected:

                pygame.draw.rect(
                    self.screen,
                    self.GREEN_DARK,
                    card,
                    border_radius=7
                )

                pygame.draw.rect(
                    self.screen,
                    self.GREEN,
                    card,
                    1,
                    border_radius=7
                )

                prefix = "▶"

            else:

                pygame.draw.rect(
                    self.screen,
                    self.PANEL_ALT,
                    card,
                    border_radius=7
                )

                prefix = " "

            self.draw_text(
                f"{prefix} {action}",
                card.x + 12,
                card.y + 9,
                self.small,
                self.WHITE
            )

            self.draw_text(
                f"{q:+.3f}",
                card.right - 70,
                card.y + 9,
                self.small,
                self.GREEN
                if selected
                else self.MUTED
            )

        self.draw_text(
            "BLUE = POSITIVE WEIGHT",
            rect.x + 25,
            rect.bottom - 40,
            self.small,
            self.BLUE
        )

        self.draw_text(
            "RED = NEGATIVE WEIGHT",
            rect.x + 220,
            rect.bottom - 40,
            self.small,
            self.RED
        )

    # ==========================================================
    # STATE PANEL
    # ==========================================================

    def draw_state_panel(self):

        margin = 24

        y = int(
            self.height * 0.825
        )

        width = int(
            self.width * 0.31
        )

        height = (
            self.height -
            y -
            24
        )

        rect = pygame.Rect(
            margin,
            y,
            width,
            height
        )

        self.draw_panel(
            rect,
            "CURRENT STATE"
        )

        data = (
            self.get_state_information()
        )

        entries = [

            (
                "D-Straight",
                data["Danger Straight"]
            ),

            (
                "D-Right",
                data["Danger Right"]
            ),

            (
                "D-Left",
                data["Danger Left"]
            ),

            (
                "Food Left",
                data["Food Left"]
            ),

            (
                "Food Right",
                data["Food Right"]
            ),

            (
                "Food Up",
                data["Food Up"]
            ),

            (
                "Food Down",
                data["Food Down"]
            ),

            (
                "Distance",
                data["Food Distance"]
            )
        ]

        columns = 2

        col_width = (
            rect.width - 30
        ) / columns

        for i, (
            label,
            value
        ) in enumerate(entries):

            col = i % columns
            row = i // columns

            x = int(
                rect.x +
                15 +
                col * col_width
            )

            yy = int(
                rect.y +
                48 +
                row * 23
            )

            if label.startswith("D-"):

                color = (
                    self.RED
                    if value
                    else self.GREEN
                )

            else:

                color = (
                    self.GREEN
                    if value
                    else self.MUTED
                )

            self.draw_text(
                f"{label:<12} {value}",
                x,
                yy,
                self.small,
                color
            )

    # ==========================================================
    # SCORE GRAPH
    # ==========================================================

    def draw_score_history(self):

        margin = 24

        left = int(
            self.width * 0.33
        )

        right = int(
            self.width * 0.69
        )

        y = int(
            self.height * 0.825
        )

        rect = pygame.Rect(
            left,
            y,
            right - left,
            self.height - y - 24
        )

        self.draw_panel(
            rect,
            "SCORE HISTORY  •  LAST 100 EPISODES"
        )

        values = list(
            self.scores
        )

        if len(values) < 2:

            self.draw_text(
                "Waiting for episode history...",
                rect.x + 20,
                rect.y + 58,
                self.small,
                self.MUTED
            )

            return

        graph_x = rect.x + 20
        graph_y = rect.y + 48

        graph_width = (
            rect.width - 40
        )

        graph_height = (
            rect.height - 65
        )

        max_value = max(
            1,
            max(values)
        )

        min_value = min(
            values
        )

        value_range = max(
            1,
            max_value - min_value
        )

        pygame.draw.line(
            self.screen,
            self.BORDER,
            (
                graph_x,
                graph_y + graph_height
            ),
            (
                graph_x + graph_width,
                graph_y + graph_height
            ),
            1
        )

        for i in range(
            len(values) - 1
        ):

            x1 = int(
                graph_x +
                i *
                graph_width /
                (len(values) - 1)
            )

            x2 = int(
                graph_x +
                (i + 1) *
                graph_width /
                (len(values) - 1)
            )

            y1 = int(
                graph_y +
                graph_height -
                (
                    (
                        values[i] -
                        min_value
                    ) /
                    value_range
                ) *
                graph_height
            )

            y2 = int(
                graph_y +
                graph_height -
                (
                    (
                        values[i + 1] -
                        min_value
                    ) /
                    value_range
                ) *
                graph_height
            )

            pygame.draw.line(
                self.screen,
                self.GREEN,
                (
                    x1,
                    y1
                ),
                (
                    x2,
                    y2
                ),
                2
            )

        average = (
            sum(values) /
            len(values)
        )

        self.draw_text(
            f"AVG  {average:.2f}",
            rect.right - 125,
            rect.y + 15,
            self.small,
            self.BLUE
        )

    # ==========================================================
    # PERFORMANCE
    # ==========================================================

    def draw_performance(self):

        margin = 24

        left = int(
            self.width * 0.71
        )

        y = int(
            self.height * 0.825
        )

        rect = pygame.Rect(
            left,
            y,
            self.width -
            left -
            margin,
            self.height - y - 24
        )

        self.draw_panel(
            rect,
            "AI PERFORMANCE"
        )

        values = list(
            self.scores
        )

        average = (
            sum(values) /
            len(values)
            if values
            else 0
        )

        best = (
            max(values)
            if values
            else 0
        )

        self.draw_text(
            f"BEST SCORE      {best}",
            rect.x + 20,
            rect.y + 48,
            self.small,
            self.YELLOW
        )

        self.draw_text(
            f"AVG SCORE       {average:.2f}",
            rect.x + 20,
            rect.y + 70,
            self.small,
            self.BLUE
        )

        self.draw_text(
            f"AI SPEED        {self.fps} FPS",
            rect.x + 20,
            rect.y + 92,
            self.small,
            self.GREEN
        )

        self.draw_text(
            "SPACE  Pause / Resume",
            rect.x + 190,
            rect.y + 48,
            self.small,
            self.MUTED
        )

        self.draw_text(
            "↑ ↓  Speed",
            rect.x + 190,
            rect.y + 70,
            self.small,
            self.MUTED
        )

        self.draw_text(
            "ESC  Exit",
            rect.x + 190,
            rect.y + 92,
            self.small,
            self.MUTED
        )

    # ==========================================================
    # Q VALUES
    # ==========================================================

    def get_q_values(
        self,
        state
    ):

        try:

            device = getattr(
                self.agent,
                "device",
                "cpu"
            )

            state_tensor = torch.tensor(
                state,
                dtype=torch.float32,
                device=device
            ).unsqueeze(0)

            network = getattr(
                self.agent,
                "policy_net",
                None
            )

            if network is None:

                network = getattr(
                    self.agent,
                    "model",
                    None
                )

            if network is None:

                return [0.0, 0.0, 0.0]

            self.activations = {}

            with torch.no_grad():

                output = network(
                    state_tensor
                )

            if isinstance(
                output,
                tuple
            ):

                output = output[0]

            if hasattr(
                output,
                "detach"
            ):

                output = (
                    output[0]
                    .detach()
                    .cpu()
                    .flatten()
                    .tolist()
                )

            return output

        except Exception:

            return [
                0.0,
                0.0,
                0.0
            ]

    # ==========================================================
    # EPISODE
    # ==========================================================

    def add_episode(
        self,
        score,
        reward
    ):

        self.scores.append(
            score
        )

        self.rewards.append(
            reward
        )

        self.best_score = max(
            self.best_score,
            score
        )

    # ==========================================================
    # DRAW EVERYTHING
    # ==========================================================

    def draw(
        self,
        episode,
        reward,
        q_values
    ):

        self.screen.fill(
            self.BG
        )

        score = getattr(
            self.env.snake,
            "score",
            0
        )

        self.draw_header(
            episode,
            score,
            reward
        )

        self.draw_game()

        self.draw_network(
            q_values
        )

        self.draw_state_panel()

        self.draw_score_history()

        self.draw_performance()

        pygame.display.flip()

    # ==========================================================
    # CLOCK
    # ==========================================================

    def tick(self):

        if self.paused:

            self.clock.tick(
                30
            )

        else:

            self.clock.tick(
                self.fps
            )

    # ==========================================================
    # CLOSE
    # ==========================================================

    def close(self):

        self.running = False

        pygame.quit()
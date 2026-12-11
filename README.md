# NeuroSnake AI 🐍🧠

A Deep Reinforcement Learning Snake agent built with Python, PyTorch and Pygame.

## Features
- DQN agent
- Double DQN option
- Dueling DQN architecture
- Experience Replay
- Target Network
- Epsilon-Greedy exploration
- Reward shaping
- Model checkpoint saving/loading
- Training statistics and plots
- Human-play mode
- Streamlit dashboard for training metrics
- Configurable board size and training parameters

## Project structure

```text
NeuroSnake-AI/
├── agents/
│   ├── dqn_agent.py
│   └── replay_buffer.py
├── game/
│   ├── environment.py
│   └── snake.py
├── models/
├── scripts/
│   ├── evaluate.py
│   └── train.py
├── visualization/
│   └── plots.py
├── dashboard.py
├── requirements.txt
└── README.md
```

## Installation

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

Install:
```bash
pip install -r requirements.txt
```

## Train

Basic DQN:
```bash
python scripts/train.py --episodes 3000 --model dqn
```

Double DQN:
```bash
python scripts/train.py --episodes 3000 --model double
```

Dueling Double DQN:
```bash
python scripts/train.py --episodes 3000 --model dueling
```

The trained model and training history are saved in `models/`.

## Watch the trained AI

```bash
python scripts/evaluate.py --model models/neurosnake_dueling.pth
```

## Human mode

```bash
python scripts/evaluate.py --human
```

## Dashboard

```bash
streamlit run dashboard.py
```

## State representation

The agent observes:
- danger straight
- danger right
- danger left
- current direction
- food location relative to the head

The network outputs Q-values for:
- straight
- right
- left

## Reward design

- Eating food: +10
- Dying: -10
- Moving closer to food: +0.15
- Moving farther from food: -0.15
- Normal movement: -0.01

## Notes

Training speed depends heavily on CPU/GPU. Start with 500–1000 episodes to verify everything works, then increase the episode count.

This is an educational portfolio project. For a stronger research-style project, compare DQN, Double DQN and Dueling Double DQN using the generated metrics.


## Contributing

Contributions are welcome!

If you would like to improve NeuroSnake AI:

1. Fork the repository.
2. Create a new branch.
3. Make your changes.
4. Test your changes.
5. Submit a Pull Request with a clear description.

Suggestions, bug fixes and improvements are appreciated.


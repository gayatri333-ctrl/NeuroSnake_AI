import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import time

from game.environment import SnakeEnvironment
from agents.dqn_agent import create_agent
from visualization.plots import save_training_plots

def train(episodes, model_type, render=False):
    env = SnakeEnvironment(render=render)
    agent = create_agent(model_type)

    history = {
        "scores": [],
        "rewards": [],
        "losses": [],
        "epsilon": [],
        "duration": [],
        "model_type": model_type,
    }

    best_score = 0
    start = time.time()

    for episode in range(1, episodes + 1):
        state = env.reset()
        total_reward = 0
        losses = []
        done = False

        while not done:
            action = agent.act(state, training=True)
            next_state, reward, done, info = env.step(action)

            agent.remember(state, action, reward, next_state, done)
            loss = agent.learn()

            if loss is not None:
                losses.append(loss)

            state = next_state
            total_reward += reward

            if render:
                env.render()

        score = info["score"]
        best_score = max(best_score, score)

        history["scores"].append(score)
        history["rewards"].append(round(total_reward, 4))
        history["losses"].append(sum(losses) / len(losses) if losses else None)
        history["epsilon"].append(agent.epsilon)
        history["duration"].append(time.time() - start)

        if episode == 1 or episode % 25 == 0:
            avg = sum(history["scores"][-50:]) / len(history["scores"][-50:])
            print(
                f"Episode {episode:5d}/{episodes} | "
                f"Score {score:3d} | Best {best_score:3d} | "
                f"Avg50 {avg:6.2f} | Epsilon {agent.epsilon:.3f}"
            )

    env.close()

    model_path = Path("models") / f"neurosnake_{model_type}.pth"
    agent.save(model_path, {
        "episodes": episodes,
        "best_score": best_score,
    })
    save_training_plots(history)

    print(f"\nTraining complete.")
    print(f"Best score: {best_score}")
    print(f"Model: {model_path}")
    print("Plots/history saved in models/")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument(
        "--model",
        choices=["dqn", "double", "dueling"],
        default="dueling",
    )
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    train(args.episodes, args.model, args.render)

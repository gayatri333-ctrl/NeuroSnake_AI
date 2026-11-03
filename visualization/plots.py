from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np

def moving_average(values, window=50):
    if len(values) < window:
        return np.asarray(values)
    return np.convolve(values, np.ones(window) / window, mode="valid")

def save_training_plots(history, output_dir="models"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scores = history["scores"]
    rewards = history["rewards"]
    losses = [x for x in history["losses"] if x is not None]

    plt.figure(figsize=(10, 5))
    plt.plot(scores, alpha=0.35, label="Episode score")
    if len(scores) >= 50:
        ma = moving_average(scores, 50)
        plt.plot(range(49, len(scores)), ma, label="50-episode average")
    plt.title("Snake Score")
    plt.xlabel("Episode")
    plt.ylabel("Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "scores.png")
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(rewards, alpha=0.35, label="Episode reward")
    if len(rewards) >= 50:
        ma = moving_average(rewards, 50)
        plt.plot(range(49, len(rewards)), ma, label="50-episode average")
    plt.title("Episode Reward")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "rewards.png")
    plt.close()

    if losses:
        plt.figure(figsize=(10, 5))
        plt.plot(losses)
        plt.title("Training Loss")
        plt.xlabel("Learning step")
        plt.ylabel("Loss")
        plt.tight_layout()
        plt.savefig(output_dir / "loss.png")
        plt.close()

    with open(output_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

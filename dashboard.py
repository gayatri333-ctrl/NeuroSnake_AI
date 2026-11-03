from pathlib import Path
import json
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="NeuroSnake AI Dashboard",
    page_icon="🐍",
    layout="wide",
)

st.title("🐍 NeuroSnake AI")
st.caption("Deep Reinforcement Learning training dashboard")

history_file = Path("models/training_history.json")

if not history_file.exists():
    st.warning(
        "No training history found. Run `python scripts/train.py --episodes 1000 --model dueling` first."
    )
    st.stop()

with open(history_file, "r", encoding="utf-8") as f:
    history = json.load(f)

scores = history["scores"]
rewards = history["rewards"]
eps = history["epsilon"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Episodes", len(scores))
c2.metric("Best Score", max(scores) if scores else 0)
c3.metric("Average Score", f"{sum(scores[-50:]) / max(1, len(scores[-50:])):.2f}")
c4.metric("Final Epsilon", f"{eps[-1]:.3f}" if eps else "N/A")

st.subheader("Score over Episodes")
score_df = pd.DataFrame({"Score": scores})
st.line_chart(score_df)

st.subheader("Reward over Episodes")
reward_df = pd.DataFrame({"Reward": rewards})
st.line_chart(reward_df)

st.subheader("Exploration")
epsilon_df = pd.DataFrame({"Epsilon": eps})
st.line_chart(epsilon_df)

st.subheader("Model")
st.write(f"Training model: **{history.get('model_type', 'unknown')}**")

for image_name in ["scores.png", "rewards.png", "loss.png"]:
    image_path = Path("models") / image_name
    if image_path.exists():
        st.image(str(image_path), caption=image_name)

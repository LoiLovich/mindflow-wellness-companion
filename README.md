# 🌿 MindFlow: Emotion-Adaptive Mental Wellness Companion

An NLP-powered conversational companion that tracks a user's **emotional trajectory** across dialogue turns using fine-grained emotion classification and dynamically shifts its **tone**, **pacing**, and **evidence-informed coping prompts**.

---

## 🎯 Project Purpose

Conventional chatbots treat messages in isolation or rely on coarse sentiment scores (`positive` / `negative`). In mental wellness support, knowing a message is "negative" is not enough—**acute anxiety**, **grief**, **frustration**, and **cognitive overwhelm** require completely different pacing and interventions, and a single turn cannot show whether a user is escalating or recovering.

**MindFlow** solves this through a 4-stage stateful pipeline:
1. **Fine-Grained Emotion Classification (`train.py` & `app.py`):** A fine-tuned `DistilRoBERTa` transformer trained on harmonized data from `GoEmotions` and `dair-ai/emotion` predicts probability distributions across six therapeutic clusters (`anxiety_fear`, `sadness_grief`, `anger_frustration`, `overwhelm_confusion`, `positive_recovery`, and `neutral`).
2. **Emotional Trajectory & Momentum ($\Delta V$):** Computes a probability-weighted valence score ($[-1.0, +1.0]$) per turn and compares it against a rolling window of previous turns to classify conversation momentum (*Escalating Distress*, *Persistent Low Mood*, *Gradual Recovery*, or *Steady State*).
3. **Dynamic Adaptation Policy Engine:** Adjusts response tone, cognitive load/pacing (e.g., short 2-sentence grounding during panic vs. open reflection during recovery), and targeted coping exercises (such as *5-4-3-2-1 Sensory Grounding* or *Micro-Task Chunking*).
4. **Safety Guardrail & Telemetry:** Includes deterministic crisis keyword detection that surfaces live helpline resources and a real-time Streamlit dashboard visualizing emotional trajectory.

---

## 📂 Repository Structure

- `requirements.txt` — Python dependencies for model training and Streamlit deployment.
- `train.py` — Data harmonization (`GoEmotions` + `dair-ai/emotion`), `DistilRoBERTa` fine-tuning, test evaluation, and model export script.
- `app.py` — Streamlit web application with real-time emotion tracking, trajectory charting, adaptive policy controller, and optional LLM integration.
- `README.md` — Project documentation and setup instructions.

---

## 🚀 Quickstart (Local Setup)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
2.Train the emotion classifier (optional—app.py includes a pre-trained fallback):

python train.py --epochs 3 --output_dir ./mindflow_emotion_model

3.Launch the Streamlit app:
streamlit run app.py

⚠️ Ethical Disclaimer
MindFlow is a non-clinical educational NLP prototype for emotional self-reflection and self-regulation. It does not provide medical or psychological diagnosis and automatically redirects users to professional crisis lifelines if self-harm indicators are detected.
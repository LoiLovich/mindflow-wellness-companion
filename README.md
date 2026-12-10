# 🌿 MindFlow: Multimodal Emotion-Adaptive Mental Wellness Companion

An NLP-powered conversational companion that tracks a user's **emotional trajectory** across both **written text and voice recordings** (spoken words + vocal tone), dynamically adapting its **tone**, **pacing**, and **evidence-informed coping prompts** while logging categorized interactions for continual model training.

---

## 🎯 Project Purpose

Conventional chatbots treat messages in isolation or rely on coarse sentiment scores (`positive` / `negative`). In mental wellness support, knowing a message is "negative" is not enough—**acute anxiety**, **grief**, **frustration**, and **cognitive overwhelm** require completely different pacing and interventions, and a single turn cannot reveal whether a user is escalating or recovering.

**MindFlow** solves this through a 5-stage stateful multimodal pipeline:

1. **Multimodal Input (Text & Voice Prosody):** Supports both written chat and browser-based voice recording (`st.audio_input`). Acoustic DSP metrics (RMS energy, Zero-Crossing Rate) and **Gemini (`gemini-3.5-flash-lite`)** analyze vocal tone, cadence, and speech, fusing vocal prosody (35%) with text emotion scores (65%).
2. **Fine-Grained Emotion Classification (`train.py`):** A fine-tuned `DistilRoBERTa` transformer ([`Loilovich/mindflow-distilroberta-emotion`](https://huggingface.co/Loilovich/mindflow-distilroberta-emotion)) trained on harmonized data from `GoEmotions` and `dair-ai/emotion` predicts probability distributions across six therapeutic clusters (`anxiety_fear`, `sadness_grief`, `anger_frustration`, `overwhelm_confusion`, `positive_recovery`, and `neutral`), achieving **81.9% accuracy** and **0.763 Macro-F1** on 7,223 held-out test samples.
3. **Emotional Trajectory & Momentum ($\Delta V$):** Computes a probability-weighted valence score ($[-1.0, +1.0]$) per turn and compares it against a rolling window of previous turns to classify conversation momentum (*Escalating Distress*, *Persistent Low Mood*, *Gradual Recovery*, *Emotional Shift*, or *Steady State*).
4. **Dynamic Adaptation Policy Engine:** Adjusts response tone, cognitive load/pacing (e.g., brief 2–3 sentence grounding during panic vs. open reflection during recovery), and targeted coping exercises (*5-4-3-2-1 Sensory Grounding*, *Micro-Task Chunking*, *Self-Compassion Validation*, *Cognitive Defusion*, and *Strengths Anchoring*).
5. **Active-Learning Database & Safety Guardrails:** Includes deterministic crisis keyword detection that surfaces live helpline resources, a real-time Streamlit trajectory dashboard, and an integrated **SQLite database (`mindflow_interactions.db`)** that records all analyzed prompts with their detected emotion and timestamp (`YYYY-MM-DD HH:MM:SS`) for future model retraining.

---

## 📂 Repository Structure

- `app.py` — Full Streamlit application using local `transformers` / PyTorch inference (for local machines & Streamlit Community Cloud).
- `app_render.py` — Lightweight Streamlit application using the Hugging Face Inference API (optimized for Render's 512 MB RAM tier).
- `train.py` — Dataset harmonization (`GoEmotions` + `dair-ai/emotion` + collected SQLite records), `DistilRoBERTa` fine-tuning, evaluation, and Hugging Face Hub upload script.
- `requirements.txt` — Full Python dependencies for local training and Streamlit Community Cloud.
- `requirement_render.txt` — Lightweight dependencies for Render deployment.
- `.python-version` — Pins Python `3.11.9` for cloud builds.
- `.gitignore` — Excludes `.env`, virtual environments, local model weights, and `*.db` files from version control.
- `README.md` — Project documentation and deployment instructions.

---

## 🚀 Quickstart (Local Setup)

1. **Create a virtual environment and install dependencies:**

   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. **Configure environment variables:**
   Create a `.env` file in the project root:

   ```env
   GEMINI_API_KEY=your_gemini_api_key
   HF_MODEL_ID=Loilovich/mindflow-distilroberta-emotion
   HF_TOKEN=your_huggingface_token
   ```
3. **Launch the Streamlit app:**

   ```bash
   streamlit run app.py
   ```

   *(To test the lightweight Render API version locally, run `streamlit run app_render.py`.)*

---

## 🔁 Continual Training with Collected User Data (`train.py`)

Every typed or spoken prompt analyzed in the app is saved to `mindflow_interactions.db` and can be inspected or downloaded from the **Emotion Database & Training Export** tab. To retrain your classifier with newly collected sentences (recommended on a GPU runtime such as Google Colab):

```bash
export HF_TOKEN="your_huggingface_write_token"
python train.py --db_path ./mindflow_interactions.db --epochs 3 --push_to_hub
```

---

## ☁️ Cloud Deployment

### Option A: Render (Free Web Service)

- **Build Command:** `pip install -r requirement_render.txt`
- **Start Command:**
  ```bash
  streamlit run app_render.py --server.port=$PORT --server.address=0.0.0.0 --server.enableXsrfProtection=false --server.enableCORS=false
  ```
- **Environment Variables:** `GEMINI_API_KEY`, `HF_MODEL_ID`, `HF_TOKEN`

### Option B: Streamlit Community Cloud

- **Main file path:** `app.py` (automatically installs `requirements.txt`)
- **App Secrets:** `GEMINI_API_KEY`, `HF_MODEL_ID`

---

## ⚠️ Ethical Disclaimer

MindFlow is a non-clinical educational NLP prototype designed for emotional self-reflection and self-regulation. It does not provide medical or psychological diagnosis and automatically redirects users to verified crisis support lifelines if self-harm indicators are detected.

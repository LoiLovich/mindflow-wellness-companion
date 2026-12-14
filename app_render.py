import hashlib
import hmac
import io
import json
import os
import re
import sqlite3
import wave
from datetime import datetime
from typing import Optional
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

load_dotenv()

# ---------------------------------------------------------
# 1. Page Setup & Hugging Face Inference API Client
# ---------------------------------------------------------
st.set_page_config(
    page_title="MindFlow | Multimodal Emotion-Adaptive Companion",
    page_icon="🌿",
    layout="wide",
)

DB_PATH = "mindflow_interactions.db"
FALLBACK_MODEL_ID = "SamLowe/roberta-base-go_emotions"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

TARGET_LABELS = [
    "anxiety_fear",
    "sadness_grief",
    "anger_frustration",
    "overwhelm_confusion",
    "positive_recovery",
    "neutral",
]


def get_secret_or_env(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return os.getenv(key, default)


def resolve_model_source() -> tuple[str, str]:
    hub_model = get_secret_or_env("HF_MODEL_ID", "Loilovich/mindflow-distilroberta-emotion").strip()
    if hub_model:
        return hub_model, "Hugging Face Hub Model (API)"
    return FALLBACK_MODEL_ID, "Pre-trained GoEmotions (API)"


MODEL_SOURCE, MODEL_BADGE = resolve_model_source()


@st.cache_resource
def get_hf_client():
    hf_token = get_secret_or_env("HF_TOKEN", "").strip()
    return InferenceClient(token=hf_token if hf_token else None)


hf_client = get_hf_client()

# ---------------------------------------------------------
# 2. SQLite Database Layer (Logs Text & Voice Transcripts)
# ---------------------------------------------------------
def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analyzed_prompts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                input_type TEXT NOT NULL,
                sentence TEXT NOT NULL,
                detected_emotion TEXT NOT NULL,
                emotion_cluster TEXT NOT NULL,
                confidence REAL NOT NULL,
                vocal_tone TEXT,
                valence REAL NOT NULL,
                trajectory_trend TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_detected_emotion ON analyzed_prompts(detected_emotion)"
        )


def log_interaction_to_db(
    input_type: str,
    sentence: str,
    detected_emotion: str,
    emotion_cluster: str,
    confidence: float,
    vocal_tone: str,
    valence: float,
    trajectory_trend: str,
):
    timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO analyzed_prompts (
                created_at, input_type, sentence, detected_emotion,
                emotion_cluster, confidence, vocal_tone, valence, trajectory_trend
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp_str,
                input_type,
                sentence.strip(),
                detected_emotion,
                emotion_cluster,
                round(float(confidence), 4),
                vocal_tone,
                round(float(valence), 4),
                trajectory_trend,
            ),
        )


def fetch_db_records(emotion_filter: str = "All") -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        if emotion_filter == "All":
            return pd.read_sql_query("SELECT * FROM analyzed_prompts ORDER BY id DESC", conn)
        return pd.read_sql_query(
            "SELECT * FROM analyzed_prompts WHERE detected_emotion = ? ORDER BY id DESC",
            conn,
            params=(emotion_filter,),
        )


init_db()

# ---------------------------------------------------------
# 3. Valence, Label Normalization & Trajectory Logic
# ---------------------------------------------------------
VALENCE_MAP = {
    "anxiety_fear": -0.75,
    "sadness_grief": -0.80,
    "anger_frustration": -0.65,
    "overwhelm_confusion": -0.45,
    "positive_recovery": 0.80,
    "admiration": 0.70, "amusement": 0.80, "anger": -0.80, "annoyance": -0.50,
    "approval": 0.50, "caring": 0.70, "confusion": -0.30, "curiosity": 0.30,
    "desire": 0.20, "disappointment": -0.60, "disapproval": -0.50, "disgust": -0.70,
    "embarrassment": -0.50, "excitement": 0.80, "fear": -0.80, "gratitude": 0.90,
    "grief": -0.95, "joy": 0.90, "love": 0.90, "nervousness": -0.65,
    "optimism": 0.75, "pride": 0.75, "realization": 0.10, "relief": 0.65,
    "remorse": -0.65, "sadness": -0.80, "surprise": 0.10, "neutral": 0.00,
}

CANONICAL_LABEL_MAP = {
    "anxiety_fear": "anxiety_fear", "fear": "anxiety_fear", "nervousness": "anxiety_fear",
    "sadness_grief": "sadness_grief", "sadness": "sadness_grief", "grief": "sadness_grief",
    "disappointment": "sadness_grief", "remorse": "sadness_grief",
    "anger_frustration": "anger_frustration", "anger": "anger_frustration",
    "annoyance": "anger_frustration", "disgust": "anger_frustration", "disapproval": "anger_frustration",
    "overwhelm_confusion": "overwhelm_confusion", "confusion": "overwhelm_confusion", "embarrassment": "overwhelm_confusion",
    "positive_recovery": "positive_recovery", "joy": "positive_recovery", "relief": "positive_recovery",
    "optimism": "positive_recovery", "gratitude": "positive_recovery", "pride": "positive_recovery",
    "caring": "positive_recovery", "admiration": "positive_recovery", "amusement": "positive_recovery",
    "excitement": "positive_recovery", "love": "positive_recovery",
    "neutral": "neutral",
}

CLUSTER_DISPLAY_MAP = {
    "anxiety_fear": "Anxiety & Fear",
    "sadness_grief": "Sadness & Grief",
    "anger_frustration": "Frustration & Anger",
    "overwhelm_confusion": "Overwhelm & Uncertainty",
    "positive_recovery": "Positive & Recovery",
    "neutral": "Reflective & Neutral",
}

CRISIS_PATTERNS = [
    r"\bsuicide\b", r"\bkill myself\b", r"\bend my life\b",
    r"\bself[- ]?harm\b", r"\bwant to die\b", r"\bhurt myself\b",
]


def check_crisis(text: str) -> bool:
    lowered = text.lower()
    return any(re.search(pattern, lowered) for pattern in CRISIS_PATTERNS)


def _query_hf_classification(text: str, model_id: str) -> list[tuple[str, float]]:
    results = hf_client.text_classification(text, model=model_id)
    return [
        (
            item.label if hasattr(item, "label") else item["label"],
            round(float(item.score if hasattr(item, "score") else item["score"]), 4),
        )
        for item in results[:5]
    ]


def _classify_with_gemini_fallback(text: str) -> Optional[list[tuple[str, float]]]:
    api_key = (
        st.session_state.get("active_gemini_key")
        or get_secret_or_env("GEMINI_API_KEY")
        or get_secret_or_env("GOOGLE_API_KEY")
    ).strip()
    model_name = (
        st.session_state.get("active_gemini_model")
        or get_secret_or_env("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    ).strip() or DEFAULT_GEMINI_MODEL

    if not api_key or genai is None or types is None:
        return None

    client = genai.Client(api_key=api_key)
    prompt = (
        "Classify the emotional state of the user message across these exact 6 labels: "
        "anxiety_fear, sadness_grief, anger_frustration, overwhelm_confusion, positive_recovery, neutral.\n"
        "Return ONLY a JSON object where each key is one of those 6 exact labels and each value is a float "
        "probability between 0.0 and 1.0 summing to 1.0.\n"
        f"User message: {text}"
    )

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )

    scores = json.loads(response.text)
    if not isinstance(scores, dict):
        return None

    raw_pairs = [(lbl, max(0.0, float(scores.get(lbl, 0.0)))) for lbl in TARGET_LABELS]
    total_prob = sum(score for _, score in raw_pairs)
    if total_prob <= 0:
        return None

    normalized = [(lbl, round(score / total_prob, 4)) for lbl, score in raw_pairs]
    ranked = sorted(normalized, key=lambda x: x[1], reverse=True)
    return ranked[:5]


def analyze_text_emotion(text: str) -> dict:
    top_emotions = None
    try:
        top_emotions = _query_hf_classification(text, MODEL_SOURCE)
        st.session_state.classifier_status = f"Active: `{MODEL_SOURCE}`"
    except Exception:
        if MODEL_SOURCE != FALLBACK_MODEL_ID:
            try:
                top_emotions = _query_hf_classification(text, FALLBACK_MODEL_ID)
                st.session_state.classifier_status = f"Fallback active: `{FALLBACK_MODEL_ID}`"
            except Exception:
                pass

    if not top_emotions:
        try:
            top_emotions = _classify_with_gemini_fallback(text)
            if top_emotions:
                st.session_state.classifier_status = "Active: Gemini Emotion Classifier (HF fallback)"
        except Exception:
            pass

    if not top_emotions:
        st.session_state.classifier_status = "Classifier unavailable (check HF_TOKEN / GEMINI_API_KEY)"
        top_emotions = [("neutral", 0.60)]

    raw_primary, primary_score = top_emotions[0]
    canonical_label = CANONICAL_LABEL_MAP.get(raw_primary, "neutral")
    cluster = CLUSTER_DISPLAY_MAP.get(canonical_label, "Reflective & Neutral")

    total_weight = sum(score for _, score in top_emotions) or 1.0
    valence = sum(VALENCE_MAP.get(lbl, 0.0) * score for lbl, score in top_emotions) / total_weight

    return {
        "primary_emotion": canonical_label,
        "raw_emotion": raw_primary,
        "confidence": primary_score,
        "top_emotions": top_emotions,
        "valence": round(valence, 3),
        "cluster": cluster,
        "vocal_tone": "Text input (no audio)",
    }


# ---------------------------------------------------------
# 4. Vocal Prosody DSP & Multimodal Voice Emotion Analyzer
# ---------------------------------------------------------
def extract_acoustic_prosody(audio_bytes: bytes) -> dict:
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            frames = wf.readframes(wf.getnframes())

        if sampwidth == 2:
            samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 1:
            samples = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            return {"summary": "Standard vocal cadence", "rms": 0.0, "zcr": 0.0, "speech_ratio": 0.5}

        if n_channels > 1:
            samples = samples.reshape(-1, n_channels).mean(axis=1)

        if len(samples) == 0:
            return {"summary": "Empty audio", "rms": 0.0, "zcr": 0.0, "speech_ratio": 0.0}

        rms = float(np.sqrt(np.mean(samples ** 2)))
        zcr = float(np.mean(np.abs(np.diff(np.sign(samples)))) / 2.0)

        frame_len = max(1, int(framerate * 0.03))
        n_frames = len(samples) // frame_len
        if n_frames > 0:
            framed = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
            frame_rms = np.sqrt(np.mean(framed ** 2, axis=1))
            speech_ratio = float(np.mean(frame_rms > (rms * 0.35)))
        else:
            speech_ratio = 0.5

        energy_desc = "low/subdued energy" if rms < 0.03 else ("elevated/intense energy" if rms > 0.14 else "moderate energy")
        pitch_desc = "tense/high-frequency vocal tone" if zcr > 0.12 else "steady/warm vocal pitch"
        pace_desc = "frequent pauses" if speech_ratio < 0.45 else ("continuous/rushed cadence" if speech_ratio > 0.85 else "balanced pacing")

        return {
            "summary": f"{energy_desc}, {pitch_desc}, {pace_desc}",
            "rms": round(rms, 4),
            "zcr": round(zcr, 4),
            "speech_ratio": round(speech_ratio, 3),
        }
    except Exception:
        return {"summary": "Multimodal acoustic analysis", "rms": 0.0, "zcr": 0.0, "speech_ratio": 0.5}


def analyze_voice_multimodal(audio_bytes: bytes, mime_type: str, api_key: str, model_name: str) -> dict:
    prosody = extract_acoustic_prosody(audio_bytes)

    if not api_key or genai is None or types is None:
        return {"error": "Voice analysis is currently unavailable. Please type your message instead."}

    try:
        client = genai.Client(api_key=api_key.strip())
        voice_prompt = (
            "Listen carefully to both the spoken words and the speaker's tone of voice "
            "(pitch, tremor, pace, sighs, vocal energy, warmth, or tension).\n"
            f"Acoustic DSP metrics: {prosody['summary']} (RMS={prosody['rms']}, ZCR={prosody['zcr']}).\n"
            "Return ONLY valid JSON with these exact keys:\n"
            '{\n'
            '  "transcript": "exact verbatim transcription of what the user said",\n'
            '  "vocal_emotion": "one of: anxiety_fear, sadness_grief, anger_frustration, overwhelm_confusion, positive_recovery, neutral",\n'
            '  "vocal_valence": float between -1.0 (distressed) and 1.0 (positive),\n'
            '  "vocal_tone_description": "short 5-10 word description of their vocal tone and pacing"\n'
            '}'
        )

        response = client.models.generate_content(
            model=model_name,
            contents=[
                types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
                voice_prompt,
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.2,
            ),
        )

        parsed = json.loads(response.text)
        transcript = parsed.get("transcript", "").strip()
        if not transcript:
            return {"error": "No clear speech was detected in the recording. Please try speaking closer to the mic."}

        vocal_emotion = parsed.get("vocal_emotion", "neutral")
        if vocal_emotion not in TARGET_LABELS:
            vocal_emotion = CANONICAL_LABEL_MAP.get(vocal_emotion, "neutral")

        vocal_valence = float(np.clip(parsed.get("vocal_valence", 0.0), -1.0, 1.0))
        vocal_desc = parsed.get("vocal_tone_description", prosody["summary"])

        text_result = analyze_text_emotion(transcript)
        fused_valence = round(0.65 * text_result["valence"] + 0.35 * vocal_valence, 3)

        if text_result["primary_emotion"] == "neutral" and vocal_emotion != "neutral" and abs(vocal_valence) >= 0.45:
            final_emotion = vocal_emotion
        else:
            final_emotion = text_result["primary_emotion"]

        final_cluster = CLUSTER_DISPLAY_MAP.get(final_emotion, "Reflective & Neutral")

        return {
            "transcript": transcript,
            "primary_emotion": final_emotion,
            "raw_emotion": text_result["raw_emotion"],
            "confidence": text_result["confidence"],
            "top_emotions": text_result["top_emotions"],
            "valence": fused_valence,
            "cluster": final_cluster,
            "vocal_tone": f"{vocal_desc} ({prosody['summary']})",
        }
    except Exception:
        return {"error": "Voice analysis failed temporarily. Please try again or type your message."}


def compute_trajectory(history: list, current_valence: float) -> dict:
    if not history:
        return {"trend": "Baseline (First Turn)", "delta": 0.0}

    prev_valences = [entry["valence"] for entry in history[-3:]]
    rolling_avg = sum(prev_valences) / len(prev_valences)
    delta = round(current_valence - rolling_avg, 3)

    if current_valence < -0.35 and delta <= -0.15:
        trend = "Escalating Distress"
    elif current_valence < -0.35 and abs(delta) < 0.15:
        trend = "Persistent Low Mood"
    elif delta >= 0.18:
        trend = "Gradual Recovery"
    elif abs(delta) >= 0.35:
        trend = "Emotional Shift"
    else:
        trend = "Steady State"

    return {"trend": trend, "delta": delta}


# ---------------------------------------------------------
# 5. Dynamic Adaptation Policy & Gemini Response Generator
# ---------------------------------------------------------
def get_adaptation_policy(cluster: str, trend: str) -> dict:
    if cluster == "Anxiety & Fear" or trend == "Escalating Distress":
        return {
            "tone": "Calm, Anchoring & Reassuring",
            "pacing": "Slow & Minimal (short sentences, low cognitive load)",
            "strategy": "5-4-3-2-1 Sensory Grounding",
            "system_directive": (
                "Keep your response brief (2-3 short sentences). Use a calm, grounding tone. "
                "Validate their tension without amplifying worry, and offer one simple sensory grounding step."
            ),
            "fallback_template": (
                "It sounds like things feel intense right now, and it makes sense that your mind is racing. "
                "Let's pause for ten seconds together: take one slow breath out, and name **three physical things** "
                "you can see around you right now."
            ),
        }
    elif cluster == "Sadness & Grief":
        return {
            "tone": "Warm, Gentle & Empathetic",
            "pacing": "Unhurried & Spacious (validating, no forced positivity)",
            "strategy": "Self-Compassion & Emotional Validation",
            "system_directive": (
                "Respond with warmth and empathy. Do not rush to fix the situation or use forced positivity. "
                "Validate the weight of what they are carrying and ask one gentle check-in question."
            ),
            "fallback_template": (
                "I hear how heavy this feels, and you don't have to rush past it or pretend everything is fine. "
                "Carrying that kind of emotional weight takes real energy. "
                "What would feel like the gentlest way to care for yourself over the next hour?"
            ),
        }
    elif cluster == "Frustration & Anger":
        return {
            "tone": "Grounded, Steady & Non-Defensive",
            "pacing": "Concise & Clear (direct validation, zero lecturing)",
            "strategy": "Cognitive Defusion & Boundary Clarity",
            "system_directive": (
                "Acknowledge their frustration directly without judging or lecturing. Keep pacing crisp and balanced. "
                "Help them separate what is outside their control from one healthy boundary they can set."
            ),
            "fallback_template": (
                "That sounds genuinely frustrating, and it makes sense why you're feeling pushed to your limit. "
                "Before trying to solve everything at once, what is one boundary or step back you can take right now to give yourself breathing room?"
            ),
        }
    elif cluster == "Overwhelm & Uncertainty":
        return {
            "tone": "Structured, Clear & Supportive",
            "pacing": "Step-by-Step (single focus, reduced choices)",
            "strategy": "Micro-Task Chunking",
            "system_directive": (
                "Reduce cognitive load. Validate the overload, avoid giving a long list of tips, "
                "and help them isolate just one tiny, 5-minute next step."
            ),
            "fallback_template": (
                "When too many demands pile up at once, it is natural for your brain to feel overloaded. "
                "You don't need to map out the whole mountain right now—what is **one tiny, 5-minute step** you could start with?"
            ),
        }
    elif cluster == "Positive & Recovery" or trend == "Gradual Recovery":
        return {
            "tone": "Encouraging, Affirming & Reflective",
            "pacing": "Conversational & Open (reinforcing agency)",
            "strategy": "Strengths & Progress Anchoring",
            "system_directive": (
                "Match their constructive energy warmly. Highlight the shift or resilience they are showing, "
                "and ask a reflective question to help them anchor what contributed to this progress."
            ),
            "fallback_template": (
                "It is really encouraging to hear that shift in how you're feeling. "
                "Moments of clarity or relief are worth noticing—what helped create even a small bit of breathing room for you today?"
            ),
        }
    else:
        return {
            "tone": "Curious, Attentive & Balanced",
            "pacing": "Moderate & Exploratory",
            "strategy": "Open Reflective Check-In",
            "system_directive": (
                "Maintain an attentive, balanced conversational pace. "
                "Reflect back key themes and invite the user to share whatever feels most top-of-mind."
            ),
            "fallback_template": (
                "Thank you for sharing that with me. I'm right here with you—what part of what you're experiencing "
                "feels most important to unpack right now?"
            ),
        }


def generate_adaptive_response(
    user_text: str,
    emotion_data: dict,
    trajectory_data: dict,
    policy: dict,
    chat_history: list,
    api_key: str,
    model_name: str,
    input_mode: str = "text",
) -> str:
    if check_crisis(user_text):
        return (
            "It sounds like you are going through an overwhelming moment, and your safety matters most. "
            "Because I am an AI companion and not a crisis counselor, please reach out right away to people who can support you live:\n\n"
            "* **International Crisis Lines:** [findahelpline.com](https://findahelpline.com/)\n"
            "* **US & Canada:** Call or text **988** (Suicide & Crisis Lifeline)\n"
            "* **UK:** Call **111** or Samaritans at **116 123**\n"
            "* **Emergency:** Contact your local emergency services or reach out to a trusted person nearby."
        )

    if api_key and genai is not None and types is not None:
        try:
            client = genai.Client(api_key=api_key.strip())
            voice_note = (
                f"Input Modality: Voice recording. Detected Vocal Tone: {emotion_data['vocal_tone']}.\n"
                if input_mode == "voice"
                else "Input Modality: Written text.\n"
            )

            system_prompt = (
                "You are MindFlow, a supportive non-clinical mental wellness companion.\n"
                f"{voice_note}"
                f"Detected Primary Emotion: {emotion_data['primary_emotion']} ({emotion_data['cluster']})\n"
                f"Emotional Trajectory Trend: {trajectory_data['trend']} (Delta: {trajectory_data['delta']})\n"
                f"Target Tone: {policy['tone']}\n"
                f"Target Pacing: {policy['pacing']}\n"
                f"Coping Strategy: {policy['strategy']}\n"
                f"Behavioral Instruction: {policy['system_directive']}\n"
                "Never diagnose medical conditions. Keep responses natural, empathetic, and aligned with the target pacing."
            )

            contents = []
            for msg in chat_history[-6:]:
                gemini_role = "model" if msg["role"] == "assistant" else "user"
                contents.append(
                    types.Content(
                        role=gemini_role,
                        parts=[types.Part.from_text(text=msg["content"])],
                    )
                )
            contents.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=user_text)],
                )
            )

            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.7,
                    max_output_tokens=512,
                ),
            )
            if response.text:
                return response.text.strip()
        except Exception:
            return policy["fallback_template"]

    return policy["fallback_template"]


# ---------------------------------------------------------
# 6. Session State Initialization
# ---------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hi, I'm MindFlow. Type how you're feeling or record a voice note—I'll analyze both your words and tone of voice to adapt our pace and support.",
        }
    ]

if "trajectory_log" not in st.session_state:
    st.session_state.trajectory_log = []

if "last_audio_hash" not in st.session_state:
    st.session_state.last_audio_hash = ""

if "classifier_status" not in st.session_state:
    st.session_state.classifier_status = f"Target: `{MODEL_SOURCE}`"

if "is_admin" not in st.session_state:
    st.session_state.is_admin = False

# ---------------------------------------------------------
# 7. Sidebar: Telemetry (Public) & Admin Controls (Private)
# ---------------------------------------------------------
server_gemini_key = (
    get_secret_or_env("GEMINI_API_KEY") or get_secret_or_env("GOOGLE_API_KEY")
).strip()
server_gemini_model = get_secret_or_env("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
admin_password = get_secret_or_env("ADMIN_PASSWORD", "").strip()

active_api_key = server_gemini_key
active_model_name = server_gemini_model

with st.sidebar:
    st.header("🧠 Emotional Trajectory Monitor")
    st.caption(f"Classifier: **{MODEL_BADGE}**")
    st.caption(st.session_state.classifier_status)

    if st.session_state.trajectory_log:
        latest = st.session_state.trajectory_log[-1]

        col1, col2 = st.columns(2)
        col1.metric("Detected State", latest["primary_emotion"], f"{latest['confidence']*100:.0f}% conf")
        col2.metric("Valence Score", f"{latest['valence']:+.2f}", f"{latest['delta']:+.2f} trend")

        st.markdown(f"**Modality:** `{latest['input_mode'].upper()}`")
        if latest["input_mode"] == "voice":
            st.markdown(f"**Vocal Tone:** {latest['vocal_tone']}")
        st.markdown(f"**Trajectory Momentum:** `{latest['trend']}`")
        st.markdown(f"**Active Tone:** {latest['tone']}")
        st.markdown(f"**Pacing Mode:** {latest['pacing']}")
        st.markdown(f"**Coping Prompt:** {latest['strategy']}")

        st.divider()
        st.subheader("Valence Trajectory Across Turns")
        df_traj = pd.DataFrame(st.session_state.trajectory_log)
        st.line_chart(df_traj.set_index("turn")["valence"], height=200)

        with st.expander("Inspect Class Probabilities"):
            emo_df = pd.DataFrame(latest["top_emotions"], columns=["Label", "Confidence"])
            st.dataframe(emo_df, hide_index=True, use_container_width=True)
    else:
        st.info("Type a message or record a voice note to start tracking emotional trajectory.")

    st.divider()
    if st.button("Reset Current Session", use_container_width=True):
        st.session_state.messages = [st.session_state.messages[0]]
        st.session_state.trajectory_log = []
        st.session_state.last_audio_hash = ""
        st.rerun()

    # Admin-only section: hidden from normal visitors
    if st.session_state.is_admin:
        st.divider()
        with st.expander("⚙️ Gemini API Settings (Admin)", expanded=False):
            custom_api_key = st.text_input(
                "Custom Gemini API Key (Optional)",
                type="password",
                value="",
                placeholder="Using secure server key...",
            )
            active_api_key = custom_api_key.strip() if custom_api_key.strip() else server_gemini_key
            active_model_name = (
                st.text_input("Gemini Model", value=server_gemini_model).strip() or DEFAULT_GEMINI_MODEL
            )
            if active_api_key:
                st.success("Gemini API active (server secret protected)")
            else:
                st.warning("No GEMINI_API_KEY configured on server.")

        if st.button("🔒 Quitter le mode Admin", use_container_width=True):
            st.session_state.is_admin = False
            st.rerun()
    else:
        with st.expander("🔒 Admin", expanded=False):
            if not admin_password:
                st.caption("Admin access disabled (set ADMIN_PASSWORD on Render).")
            else:
                pwd_input = st.text_input("Mot de passe", type="password", key="admin_login_pwd")
                if st.button("Connexion", use_container_width=True):
                    if hmac.compare_digest(pwd_input, admin_password):
                        st.session_state.is_admin = True
                        st.rerun()
                    else:
                        st.error("Mot de passe incorrect.")

st.session_state.active_gemini_key = active_api_key
st.session_state.active_gemini_model = active_model_name


# ---------------------------------------------------------
# 8. Turn Processor & Database Logger
# ---------------------------------------------------------
def process_and_respond(
    sentence_text: str,
    emotion_data: dict,
    input_mode: str,
    api_key: str,
    model_name: str,
):
    trajectory_data = compute_trajectory(st.session_state.trajectory_log, emotion_data["valence"])
    policy = get_adaptation_policy(emotion_data["cluster"], trajectory_data["trend"])

    log_interaction_to_db(
        input_type=input_mode,
        sentence=sentence_text,
        detected_emotion=emotion_data["primary_emotion"],
        emotion_cluster=emotion_data["cluster"],
        confidence=emotion_data["confidence"],
        vocal_tone=emotion_data["vocal_tone"],
        valence=emotion_data["valence"],
        trajectory_trend=trajectory_data["trend"],
    )

    turn_number = len(st.session_state.trajectory_log) + 1
    st.session_state.trajectory_log.append(
        {
            "turn": turn_number,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "input_mode": input_mode,
            "primary_emotion": emotion_data["primary_emotion"],
            "confidence": emotion_data["confidence"],
            "top_emotions": emotion_data["top_emotions"],
            "cluster": emotion_data["cluster"],
            "vocal_tone": emotion_data["vocal_tone"],
            "valence": emotion_data["valence"],
            "delta": trajectory_data["delta"],
            "trend": trajectory_data["trend"],
            "tone": policy["tone"],
            "pacing": policy["pacing"],
            "strategy": policy["strategy"],
        }
    )

    reply = generate_adaptive_response(
        user_text=sentence_text,
        emotion_data=emotion_data,
        trajectory_data=trajectory_data,
        policy=policy,
        chat_history=st.session_state.messages[:-1],
        api_key=api_key,
        model_name=model_name,
        input_mode=input_mode,
    )

    voice_badge = f" · Vocal Tone: **{emotion_data['vocal_tone']}**" if input_mode == "voice" else ""
    meta_tag = (
        f"Mode: **{input_mode.upper()}** · Emotion: **{emotion_data['primary_emotion']}** "
        f"({emotion_data['confidence']*100:.0f}%){voice_badge} · "
        f"Trajectory: **{trajectory_data['trend']}** · Strategy: **{policy['strategy']}**"
    )

    st.session_state.messages.append({"role": "assistant", "content": reply, "meta": meta_tag})


def render_chat_interface(api_key: str, model_name: str):
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "meta" in msg:
                st.caption(msg["meta"])

    st.divider()
    audio_recording = st.audio_input("🎙️ Record a voice check-in (analyzes both spoken words & tone of voice)")

    if audio_recording is not None:
        audio_bytes = audio_recording.getvalue()
        audio_hash = hashlib.md5(audio_bytes).hexdigest()

        if audio_hash != st.session_state.last_audio_hash:
            st.session_state.last_audio_hash = audio_hash
            with st.spinner("Analyzing spoken words and vocal tone..."):
                voice_result = analyze_voice_multimodal(
                    audio_bytes=audio_bytes,
                    mime_type=audio_recording.type or "audio/wav",
                    api_key=api_key,
                    model_name=model_name,
                )

            if "error" in voice_result:
                st.error(voice_result["error"])
            else:
                spoken_text = voice_result["transcript"]
                st.session_state.messages.append(
                    {"role": "user", "content": f"🎙️ *\"{spoken_text}\"*"}
                )
                process_and_respond(
                    spoken_text,
                    voice_result,
                    input_mode="voice",
                    api_key=api_key,
                    model_name=model_name,
                )
                st.rerun()

    if prompt := st.chat_input("Or type how you're feeling or what's on your mind..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        emotion_data = analyze_text_emotion(prompt)
        process_and_respond(
            prompt,
            emotion_data,
            input_mode="text",
            api_key=api_key,
            model_name=model_name,
        )
        st.rerun()


def render_admin_database():
    st.subheader("Stored User Sentences & Voice Transcripts by Detected Emotion")
    st.caption(
        "Every typed or spoken prompt is stored in SQLite (`mindflow_interactions.db`) with its detected emotion "
        "and exact timestamp so you can download and retrain your model later."
    )

    all_df = fetch_db_records("All")

    if all_df.empty:
        st.info("No prompts recorded yet. Send a text message or voice note in the Companion tab to populate the database.")
        return

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Stored Prompts", len(all_df))
    m2.metric("Text Prompts", int((all_df["input_type"] == "text").sum()))
    m3.metric("Voice Prompts", int((all_df["input_type"] == "voice").sum()))

    st.markdown("**Distribution by Detected Emotion:**")
    counts_df = (
        all_df["detected_emotion"]
        .value_counts()
        .rename_axis("Detected Emotion")
        .reset_index(name="Sentence Count")
    )
    st.bar_chart(counts_df.set_index("Detected Emotion"), height=180)

    selected_emotion = st.selectbox(
        "Filter stored sentences by emotion category:",
        options=["All"] + TARGET_LABELS,
    )
    filtered_df = all_df if selected_emotion == "All" else fetch_db_records(selected_emotion)

    st.dataframe(
        filtered_df[
            [
                "id",
                "created_at",
                "input_type",
                "detected_emotion",
                "confidence",
                "sentence",
                "vocal_tone",
                "trajectory_trend",
            ]
        ],
        hide_index=True,
        use_container_width=True,
    )

    col_dl1, col_dl2 = st.columns(2)
    csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
    col_dl1.download_button(
        label="⬇️ Download Filtered Dataset (CSV)",
        data=csv_bytes,
        file_name=f"mindflow_training_data_{selected_emotion}.csv",
        mime="text/csv",
        use_container_width=True,
    )

    if os.path.exists(DB_PATH):
        with open(DB_PATH, "rb") as db_file:
            col_dl2.download_button(
                label="⬇️ Download Full SQLite Database (.db)",
                data=db_file.read(),
                file_name="mindflow_interactions.db",
                mime="application/x-sqlite3",
                use_container_width=True,
            )


# ---------------------------------------------------------
# 9. Main Interface (Public Chat vs. Admin View)
# ---------------------------------------------------------
st.title("🌿 Emotion-Adaptive Mental Wellness Companion")
st.caption("Tracks fine-grained emotional trajectory across text and voice to adapt tone, pacing, and coping prompts.")

if st.session_state.is_admin:
    tab_chat, tab_db = st.tabs(["💬 Wellness Companion (Text & Voice)", "🗄️ Emotion Database & Training Export"])
    with tab_chat:
        render_chat_interface(active_api_key, active_model_name)
    with tab_db:
        render_admin_database()
else:
    render_chat_interface(active_api_key, active_model_name)
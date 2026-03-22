import os
import requests
import gradio as gr

# ── API Setup ─────────────────────────────────────────────────────────────────
HF_TOKEN = os.environ.get("HF_TOKEN", "")
HEADERS  = {
    "Authorization": f"Bearer {HF_TOKEN}",
    "Content-Type": "application/json",
}

API_BASE = "https://router.huggingface.co/hf-inference/models"

MODELS = {
    "sentiment" : f"{API_BASE}/distilbert-base-uncased-finetuned-sst-2-english",
    "summarize" : f"{API_BASE}/facebook/bart-large-cnn",
    "qa"        : f"{API_BASE}/deepset/roberta-base-squad2",
    "translate" : f"{API_BASE}/Helsinki-NLP/opus-mt-en-fr",
    "emotion"   : f"{API_BASE}/j-hartmann/emotion-english-distilroberta-base",
}

def call_api(model_key, payload):
    try:
        resp = requests.post(MODELS[model_key], headers=HEADERS, json=payload, timeout=30)
        if resp.status_code == 503:
            return None, "⏳ Model is loading, please wait 20 seconds and try again."
        if resp.status_code == 401:
            return None, "❌ Invalid HF Token. Check your Space secret HF_TOKEN."
        if not resp.ok:
            return None, f"❌ API Error {resp.status_code}: {resp.text}"
        return resp.json(), None
    except requests.exceptions.Timeout:
        return None, "⏱️ Request timed out. Please try again."
    except Exception as e:
        return None, f"❌ Error: {str(e)}"

# ── Feature Functions ─────────────────────────────────────────────────────────

def analyze_sentiment(text):
    if not text.strip():
        return "⚠️ Please enter some text."
    data, err = call_api("sentiment", {"inputs": text})
    if err:
        return err
    result = data[0][0] if isinstance(data[0], list) else data[0]
    label  = result["label"]
    score  = round(result["score"] * 100, 1)
    emoji  = "🟢" if label == "POSITIVE" else "🔴"
    return f"{emoji} **{label}**\n\nConfidence: {score}%"


def summarize_text(text):
    if not text.strip():
        return "⚠️ Please enter some text."
    if len(text.split()) < 30:
        return "⚠️ Please enter at least 30 words."
    data, err = call_api("summarize", {
        "inputs": text,
        "parameters": {"max_length": 120, "min_length": 30, "do_sample": False}
    })
    if err:
        return err
    return f"📝 **Summary:**\n\n{data[0]['summary_text']}"


def answer_question(context, question):
    if not context.strip() or not question.strip():
        return "⚠️ Please provide both a context paragraph and a question."
    data, err = call_api("qa", {
        "inputs": {"question": question, "context": context}
    })
    if err:
        return err
    answer = data.get("answer", "")
    score  = round(data.get("score", 0) * 100, 1)
    if not answer.strip():
        return "❓ No clear answer found. Try rephrasing."
    return f"💡 **Answer:** {answer}\n\nConfidence: {score}%"


def translate_text(text):
    if not text.strip():
        return "⚠️ Please enter some text."
    data, err = call_api("translate", {"inputs": text})
    if err:
        return err
    return f"🇫🇷 **French Translation:**\n\n{data[0]['translation_text']}"


def detect_emotion(text):
    if not text.strip():
        return "⚠️ Please enter some text."
    data, err = call_api("emotion", {"inputs": text})
    if err:
        return err
    results  = data[0] if isinstance(data[0], list) else data
    sorted_e = sorted(results, key=lambda x: x["score"], reverse=True)
    emoji_map = {
        "joy": "😄", "sadness": "😢", "anger": "😠",
        "fear": "😨", "surprise": "😲", "disgust": "🤢", "neutral": "😐",
    }
    top    = sorted_e[0]
    t_emo  = emoji_map.get(top["label"].lower(), "🎭")
    output = f"{t_emo} **Dominant Emotion: {top['label'].upper()}**\n\n**All Emotions:**\n"
    for e in sorted_e:
        bar = "█" * int(e["score"] * 20) + "░" * (20 - int(e["score"] * 20))
        em  = emoji_map.get(e["label"].lower(), "🎭")
        output += f"\n{em} {e['label'].capitalize():<10} [{bar}] {round(e['score']*100,1)}%"
    return output


# ── CSS ───────────────────────────────────────────────────────────────────────
css = """
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&display=swap');

* { box-sizing: border-box; }

body, .gradio-container {
    background: #0a0a0f !important;
    font-family: 'Space Grotesk', sans-serif !important;
}

/* ── Fix: give the container enough horizontal padding so nothing clips ── */
.gradio-container {
    max-width: 960px !important;
    margin: 0 auto !important;
    padding: 24px 40px !important;
}

.app-header {
    text-align: center;
    padding: 40px 20px 32px;
    border-bottom: 1px solid #1e1e2e;
    margin-bottom: 32px;
}

.app-title {
    font-size: 2.4rem;
    font-weight: 700;
    background: linear-gradient(135deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -0.5px;
    margin-bottom: 8px;
}

.app-subtitle { color: #6b7280; font-size: 0.95rem; }

.tab-nav {
    background: #111118 !important;
    border: 1px solid #1e1e2e !important;
    border-radius: 12px !important;
    padding: 4px !important;
}

.tab-nav button {
    border-radius: 8px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
    color: #6b7280 !important;
    padding: 8px 14px !important;
    border: none !important;
    background: transparent !important;
    transition: all 0.2s ease !important;
}

.tab-nav button.selected {
    background: linear-gradient(135deg, #7c3aed, #2563eb) !important;
    color: #fff !important;
}

/* ── Fix: textarea and input padding so text isn't hidden behind left edge ── */
.gr-textbox, textarea, input[type="text"] {
    background: #111118 !important;
    border: 1px solid #1e1e2e !important;
    border-radius: 10px !important;
    color: #e2e8f0 !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.9rem !important;
    padding: 12px 16px 12px 16px !important;
}

textarea:focus, input[type="text"]:focus {
    border-color: #7c3aed !important;
    outline: none !important;
    box-shadow: 0 0 0 3px rgba(124,58,237,0.15) !important;
}

label span {
    color: #9ca3af !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.5px !important;
    text-transform: uppercase !important;
}

button.primary {
    background: linear-gradient(135deg, #7c3aed, #2563eb) !important;
    border: none !important;
    border-radius: 10px !important;
    color: #fff !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    padding: 12px 24px !important;
    cursor: pointer !important;
}

button.secondary {
    background: #1e1e2e !important;
    border: 1px solid #2d2d3d !important;
    border-radius: 10px !important;
    color: #9ca3af !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 500 !important;
    font-size: 0.9rem !important;
}

/* ── Fix: output markdown box left padding ── */
.gr-markdown, .prose {
    background: #111118 !important;
    border: 1px solid #1e1e2e !important;
    border-radius: 10px !important;
    padding: 16px 16px 16px 20px !important;
    color: #e2e8f0 !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.92rem !important;
    line-height: 1.7 !important;
    min-height: 80px;
    overflow: visible !important;
}

/* ── Fix: ensure tab content panels don't clip ── */
.tabitem { overflow: visible !important; padding: 8px 0 !important; }
"""

# ── UI ────────────────────────────────────────────────────────────────────────
with gr.Blocks(css=css, title="🎓 AI Assistant") as demo:

    gr.HTML("""
    <div class="app-header">
        <div class="app-title">🎓 AI Assistant</div>
        <div class="app-subtitle">5 powerful AI tools — sentiment · summarization · Q&A · translation · emotion</div>
    </div>
    """)

    with gr.Tabs():

        with gr.Tab("😊 Sentiment"):
            gr.Markdown("### Sentiment Analysis\nDetect whether text is **positive** or **negative**.")
            s_in  = gr.Textbox(lines=4, placeholder="Type any sentence, review, or feedback…", label="Your Text")
            s_out = gr.Markdown(label="Result")
            with gr.Row():
                gr.Button("Clear", variant="secondary").click(lambda: ("", ""), outputs=[s_in, s_out])
                gr.Button("Analyze →", variant="primary").click(analyze_sentiment, s_in, s_out)

        with gr.Tab("📝 Summarize"):
            gr.Markdown("### Text Summarization\nPaste a long paragraph and get a **concise summary**.")
            sm_in  = gr.Textbox(lines=7, placeholder="Paste a long paragraph (30+ words)…", label="Long Text")
            sm_out = gr.Markdown(label="Summary")
            with gr.Row():
                gr.Button("Clear", variant="secondary").click(lambda: ("", ""), outputs=[sm_in, sm_out])
                gr.Button("Summarize →", variant="primary").click(summarize_text, sm_in, sm_out)

        with gr.Tab("💡 Q&A"):
            gr.Markdown("### Question Answering\nPaste a paragraph and ask a question from it.")
            qa_ctx = gr.Textbox(lines=5, placeholder="Paste a paragraph that contains the answer…", label="Context Paragraph")
            qa_q   = gr.Textbox(lines=2, placeholder="What do you want to know?", label="Your Question")
            qa_out = gr.Markdown(label="Answer")
            with gr.Row():
                gr.Button("Clear", variant="secondary").click(lambda: ("", "", ""), outputs=[qa_ctx, qa_q, qa_out])
                gr.Button("Find Answer →", variant="primary").click(answer_question, [qa_ctx, qa_q], qa_out)

        with gr.Tab("🌐 Translate"):
            gr.Markdown("### English → French Translation")
            t_in  = gr.Textbox(lines=4, placeholder="Type your English text here…", label="English Text")
            t_out = gr.Markdown(label="French Translation")
            with gr.Row():
                gr.Button("Clear", variant="secondary").click(lambda: ("", ""), outputs=[t_in, t_out])
                gr.Button("Translate →", variant="primary").click(translate_text, t_in, t_out)

        with gr.Tab("🎭 Emotions"):
            gr.Markdown("### Emotion Detection\nDetect **7 emotions** — joy, sadness, anger, fear, surprise, disgust, neutral.")
            e_in  = gr.Textbox(lines=4, placeholder="Describe how you feel or write any expressive text…", label="Your Text")
            e_out = gr.Markdown(label="Emotion Breakdown")
            with gr.Row():
                gr.Button("Clear", variant="secondary").click(lambda: ("", ""), outputs=[e_in, e_out])
                gr.Button("Detect Emotion →", variant="primary").click(detect_emotion, e_in, e_out)

    gr.HTML("""
    <div style="text-align:center;padding:24px 0 8px;color:#374151;font-size:0.8rem;">
        Built with 🤗 Inference API · Gradio · by Deekshav543
    </div>
    """)

demo.launch()
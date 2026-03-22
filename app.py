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
            return None, "⏳ Model is loading — please wait 20 seconds and try again."
        if resp.status_code == 401:
            return None, "❌ Invalid HF Token. Check your Space secret HF_TOKEN."
        if not resp.ok:
            return None, f"❌ API Error {resp.status_code}: {resp.text}"
        return resp.json(), None
    except requests.exceptions.Timeout:
        return None, "⏱️ Request timed out. Please try again."
    except Exception as e:
        return None, f"❌ Error: {str(e)}"

def analyze_sentiment(text):
    if not text.strip(): return "⚠️ Please enter some text."
    data, err = call_api("sentiment", {"inputs": text})
    if err: return err
    result = data[0][0] if isinstance(data[0], list) else data[0]
    label  = result["label"]
    score  = round(result["score"] * 100, 1)
    emoji  = "🟢" if label == "POSITIVE" else "🔴"
    return f"{emoji} **{label}**\n\nConfidence: {score}%"

def summarize_text(text):
    if not text.strip(): return "⚠️ Please enter some text."
    if len(text.split()) < 30: return "⚠️ Please enter at least 30 words."
    data, err = call_api("summarize", {
        "inputs": text,
        "parameters": {"max_length": 120, "min_length": 30, "do_sample": False}
    })
    if err: return err
    return f"📝 **Summary:**\n\n{data[0]['summary_text']}"

def answer_question(context, question):
    if not context.strip() or not question.strip():
        return "⚠️ Please provide both a context paragraph and a question."
    data, err = call_api("qa", {"inputs": {"question": question, "context": context}})
    if err: return err
    answer = data.get("answer", "")
    score  = round(data.get("score", 0) * 100, 1)
    if not answer.strip(): return "❓ No clear answer found. Try rephrasing."
    return f"💡 **Answer:** {answer}\n\nConfidence: {score}%"

def translate_text(text):
    if not text.strip(): return "⚠️ Please enter some text."
    data, err = call_api("translate", {"inputs": text})
    if err: return err
    return f"🇫🇷 **French Translation:**\n\n{data[0]['translation_text']}"

def detect_emotion(text):
    if not text.strip(): return "⚠️ Please enter some text."
    data, err = call_api("emotion", {"inputs": text})
    if err: return err
    results  = data[0] if isinstance(data[0], list) else data
    sorted_e = sorted(results, key=lambda x: x["score"], reverse=True)
    emoji_map = {"joy":"😄","sadness":"😢","anger":"😠","fear":"😨","surprise":"😲","disgust":"🤢","neutral":"😐"}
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
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

*, *::before, *::after { box-sizing: border-box; }

/* Force entire page to dark */
html, body {
    background: #0d0d0d !important;
    color: #f1f1f1 !important;
    font-family: 'Inter', sans-serif !important;
}

.gradio-container {
    background: #0d0d0d !important;
    max-width: 820px !important;
    margin: 0 auto !important;
    padding: 32px 24px !important;
    font-family: 'Inter', sans-serif !important;
}

/* Hide gradio default title */
h1.title { display: none !important; }

/* ── Hero ── */
.hero {
    text-align: center;
    padding: 52px 20px 44px;
    margin-bottom: 36px;
}

.hero-tag {
    display: inline-block;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #818cf8;
    background: rgba(99,102,241,0.12);
    border: 1px solid rgba(99,102,241,0.25);
    padding: 5px 14px;
    border-radius: 100px;
    margin-bottom: 22px;
}

.hero-title {
    font-size: 3rem;
    font-weight: 700;
    letter-spacing: -1.5px;
    line-height: 1.15;
    color: #ffffff;
    margin-bottom: 14px;
}

.hero-title .accent { color: #818cf8; }

.hero-sub {
    font-size: 1rem;
    color: #6b7280;
    line-height: 1.65;
    max-width: 480px;
    margin: 0 auto;
}

/* ── Tool Cards ── */
.card {
    background: #161616 !important;
    border: 1px solid #262626 !important;
    border-radius: 16px !important;
    padding: 28px 24px 24px !important;
    margin-bottom: 20px !important;
}

.card-header {
    display: flex;
    align-items: center;
    gap: 14px;
    margin-bottom: 22px;
    padding-bottom: 18px;
    border-bottom: 1px solid #1f1f1f;
}

.card-icon {
    width: 46px;
    height: 46px;
    border-radius: 12px;
    font-size: 1.4rem;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.c1 { background: rgba(251,191,36,0.15); }
.c2 { background: rgba(59,130,246,0.15); }
.c3 { background: rgba(52,211,153,0.15); }
.c4 { background: rgba(167,139,250,0.15); }
.c5 { background: rgba(244,114,182,0.15); }

.card-label {
    font-size: 1.05rem;
    font-weight: 600;
    color: #f9fafb;
    margin-bottom: 3px;
}

.card-desc {
    font-size: 0.82rem;
    color: #6b7280;
}

/* ── Inputs ── */
.gradio-container textarea,
.gradio-container input[type="text"] {
    background: #1a1a1a !important;
    border: 1px solid #2a2a2a !important;
    border-radius: 10px !important;
    color: #f1f5f9 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.97rem !important;
    padding: 14px 16px !important;
    line-height: 1.6 !important;
    transition: border-color 0.2s !important;
    width: 100% !important;
    resize: vertical !important;
}

.gradio-container textarea:focus,
.gradio-container input[type="text"]:focus {
    border-color: #6366f1 !important;
    outline: none !important;
    box-shadow: 0 0 0 3px rgba(99,102,241,0.12) !important;
}

/* ── Labels ── */
.gradio-container label span {
    color: #9ca3af !important;
    font-size: 0.75rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.8px !important;
    text-transform: uppercase !important;
}

/* ── Buttons ── */
.gradio-container button.primary {
    background: #6366f1 !important;
    border: none !important;
    border-radius: 10px !important;
    color: #fff !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.97rem !important;
    padding: 13px 26px !important;
    cursor: pointer !important;
    transition: background 0.2s, transform 0.1s !important;
}

.gradio-container button.primary:hover {
    background: #4f46e5 !important;
    transform: translateY(-1px) !important;
}

.gradio-container button.secondary {
    background: #1f1f1f !important;
    border: 1px solid #303030 !important;
    border-radius: 10px !important;
    color: #9ca3af !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 500 !important;
    font-size: 0.97rem !important;
    padding: 13px 26px !important;
    cursor: pointer !important;
    transition: border-color 0.2s !important;
}

.gradio-container button.secondary:hover {
    border-color: #4a4a4a !important;
    color: #d1d5db !important;
}

/* ── Output boxes ── */
.gradio-container .gr-markdown,
.gradio-container .prose {
    background: #1a1a1a !important;
    border: 1px solid #2a2a2a !important;
    border-radius: 10px !important;
    padding: 16px 20px !important;
    color: #f1f5f9 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.97rem !important;
    line-height: 1.75 !important;
    min-height: 72px !important;
    overflow: visible !important;
    white-space: pre-wrap !important;
}

/* ── Footer ── */
.footer {
    text-align: center;
    padding: 28px 0 8px;
    color: #3f3f3f;
    font-size: 0.8rem;
    border-top: 1px solid #1a1a1a;
    margin-top: 12px;
}
"""

# ── UI ────────────────────────────────────────────────────────────────────────
with gr.Blocks(css=css, title="AI Assistant", theme=gr.themes.Base()) as demo:

    gr.HTML("""
    <div class="hero">
        <div class="hero-tag">✦ Hugging Face Powered</div>
        <div class="hero-title">AI <span class="accent">Assistant</span></div>
        <div class="hero-sub">
            5 professional AI tools in one place.<br>
            Analyze, summarize, answer, translate, and detect emotions.
        </div>
    </div>
    """)

    # ── 1. Sentiment ─────────────────────────────────────────────────────
    gr.HTML("""<div class="card">
    <div class="card-header">
        <div class="card-icon c1">😊</div>
        <div>
            <div class="card-label">Sentiment Analysis</div>
            <div class="card-desc">Detect whether your text is positive or negative</div>
        </div>
    </div>""")
    s_in  = gr.Textbox(lines=3, placeholder="Type any sentence, review, or feedback…", label="Your Text")
    s_out = gr.Markdown(label="Result")
    with gr.Row():
        gr.Button("Clear", variant="secondary").click(lambda: ("", ""), outputs=[s_in, s_out])
        gr.Button("Analyze →", variant="primary").click(analyze_sentiment, s_in, s_out)
    gr.HTML("</div>")

    # ── 2. Summarize ─────────────────────────────────────────────────────
    gr.HTML("""<div class="card">
    <div class="card-header">
        <div class="card-icon c2">📝</div>
        <div>
            <div class="card-label">Text Summarization</div>
            <div class="card-desc">Compress long paragraphs into a concise summary</div>
        </div>
    </div>""")
    sm_in  = gr.Textbox(lines=5, placeholder="Paste a long paragraph or article (30+ words)…", label="Long Text")
    sm_out = gr.Markdown(label="Summary")
    with gr.Row():
        gr.Button("Clear", variant="secondary").click(lambda: ("", ""), outputs=[sm_in, sm_out])
        gr.Button("Summarize →", variant="primary").click(summarize_text, sm_in, sm_out)
    gr.HTML("</div>")

    # ── 3. Q&A ───────────────────────────────────────────────────────────
    gr.HTML("""<div class="card">
    <div class="card-header">
        <div class="card-icon c3">💡</div>
        <div>
            <div class="card-label">Question Answering</div>
            <div class="card-desc">Ask a question based on any paragraph you provide</div>
        </div>
    </div>""")
    qa_ctx = gr.Textbox(lines=4, placeholder="Paste a paragraph that contains the answer…", label="Context Paragraph")
    qa_q   = gr.Textbox(lines=2, placeholder="What do you want to know from the paragraph?", label="Your Question")
    qa_out = gr.Markdown(label="Answer")
    with gr.Row():
        gr.Button("Clear", variant="secondary").click(lambda: ("", "", ""), outputs=[qa_ctx, qa_q, qa_out])
        gr.Button("Find Answer →", variant="primary").click(answer_question, [qa_ctx, qa_q], qa_out)
    gr.HTML("</div>")

    # ── 4. Translate ─────────────────────────────────────────────────────
    gr.HTML("""<div class="card">
    <div class="card-header">
        <div class="card-icon c4">🌐</div>
        <div>
            <div class="card-label">English → French Translation</div>
            <div class="card-desc">Instantly translate any English text to French</div>
        </div>
    </div>""")
    t_in  = gr.Textbox(lines=3, placeholder="Type your English text here…", label="English Text")
    t_out = gr.Markdown(label="French Translation")
    with gr.Row():
        gr.Button("Clear", variant="secondary").click(lambda: ("", ""), outputs=[t_in, t_out])
        gr.Button("Translate →", variant="primary").click(translate_text, t_in, t_out)
    gr.HTML("</div>")

    # ── 5. Emotions ──────────────────────────────────────────────────────
    gr.HTML("""<div class="card">
    <div class="card-header">
        <div class="card-icon c5">🎭</div>
        <div>
            <div class="card-label">Emotion Detection</div>
            <div class="card-desc">Detect 7 emotions — joy, sadness, anger, fear, surprise, disgust, neutral</div>
        </div>
    </div>""")
    e_in  = gr.Textbox(lines=3, placeholder="Describe how you feel or write any expressive text…", label="Your Text")
    e_out = gr.Markdown(label="Emotion Breakdown")
    with gr.Row():
        gr.Button("Clear", variant="secondary").click(lambda: ("", ""), outputs=[e_in, e_out])
        gr.Button("Detect Emotion →", variant="primary").click(detect_emotion, e_in, e_out)
    gr.HTML("</div>")

    gr.HTML("""
    <div class="footer">
        Built with 🤗 Hugging Face Inference API · Gradio · by Deekshav543
    </div>
    """)

demo.launch()
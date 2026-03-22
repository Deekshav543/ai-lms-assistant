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

# ── Feature Functions ─────────────────────────────────────────────────────────

def analyze_sentiment(text):
    if not text.strip():
        return "⚠️ Please enter some text."
    data, err = call_api("sentiment", {"inputs": text})
    if err: return err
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
    if err: return err
    return f"📝 **Summary:**\n\n{data[0]['summary_text']}"

def answer_question(context, question):
    if not context.strip() or not question.strip():
        return "⚠️ Please provide both a context paragraph and a question."
    data, err = call_api("qa", {"inputs": {"question": question, "context": context}})
    if err: return err
    answer = data.get("answer", "")
    score  = round(data.get("score", 0) * 100, 1)
    if not answer.strip():
        return "❓ No clear answer found. Try rephrasing."
    return f"💡 **Answer:** {answer}\n\nConfidence: {score}%"

def translate_text(text):
    if not text.strip():
        return "⚠️ Please enter some text."
    data, err = call_api("translate", {"inputs": text})
    if err: return err
    return f"🇫🇷 **French Translation:**\n\n{data[0]['translation_text']}"

def detect_emotion(text):
    if not text.strip():
        return "⚠️ Please enter some text."
    data, err = call_api("emotion", {"inputs": text})
    if err: return err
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
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

* { box-sizing: border-box; margin: 0; padding: 0; }

body, .gradio-container {
    background: #f8f9fb !important;
    font-family: 'Inter', sans-serif !important;
    color: #1a1a2e !important;
}

.gradio-container {
    max-width: 860px !important;
    margin: 0 auto !important;
    padding: 32px 28px !important;
}

/* ── Header ── */
.hero {
    text-align: center;
    padding: 48px 24px 40px;
    margin-bottom: 40px;
    border-bottom: 1px solid #e5e7eb;
}

.hero-badge {
    display: inline-block;
    background: #f0f4ff;
    color: #4f46e5;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 1px;
    text-transform: uppercase;
    padding: 6px 14px;
    border-radius: 100px;
    margin-bottom: 20px;
    border: 1px solid #e0e7ff;
}

.hero-title {
    font-size: 2.8rem;
    font-weight: 700;
    color: #0f172a;
    letter-spacing: -1px;
    line-height: 1.2;
    margin-bottom: 12px;
}

.hero-title span {
    color: #4f46e5;
}

.hero-subtitle {
    color: #64748b;
    font-size: 1.05rem;
    font-weight: 400;
    line-height: 1.6;
}

/* ── Section cards ── */
.tool-section {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 16px;
    padding: 28px 28px 24px;
    margin-bottom: 24px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.04);
}

.tool-header {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 20px;
    padding-bottom: 16px;
    border-bottom: 1px solid #f1f5f9;
}

.tool-icon {
    width: 44px;
    height: 44px;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.3rem;
    flex-shrink: 0;
}

.icon-sentiment  { background: #fef3c7; }
.icon-summarize  { background: #dbeafe; }
.icon-qa         { background: #dcfce7; }
.icon-translate  { background: #ede9fe; }
.icon-emotion    { background: #fce7f3; }

.tool-title {
    font-size: 1.15rem;
    font-weight: 600;
    color: #0f172a;
}

.tool-desc {
    font-size: 0.875rem;
    color: #64748b;
    margin-top: 2px;
}

/* ── Inputs ── */
.gradio-container textarea,
.gradio-container input[type="text"] {
    background: #f8f9fb !important;
    border: 1.5px solid #e2e8f0 !important;
    border-radius: 10px !important;
    color: #0f172a !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 1rem !important;
    padding: 14px 16px !important;
    transition: border-color 0.2s !important;
    width: 100% !important;
}

.gradio-container textarea:focus,
.gradio-container input[type="text"]:focus {
    border-color: #4f46e5 !important;
    outline: none !important;
    background: #ffffff !important;
    box-shadow: 0 0 0 3px rgba(79,70,229,0.1) !important;
}

/* ── Labels ── */
.gradio-container label span,
.gradio-container .gr-block label {
    color: #374151 !important;
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.3px !important;
    text-transform: uppercase !important;
    margin-bottom: 6px !important;
    display: block !important;
}

/* ── Buttons ── */
.gradio-container button.primary {
    background: #4f46e5 !important;
    border: none !important;
    border-radius: 10px !important;
    color: #fff !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    padding: 14px 28px !important;
    cursor: pointer !important;
    transition: background 0.2s, transform 0.1s !important;
    letter-spacing: 0.2px !important;
}

.gradio-container button.primary:hover {
    background: #4338ca !important;
    transform: translateY(-1px) !important;
}

.gradio-container button.secondary {
    background: #ffffff !important;
    border: 1.5px solid #e2e8f0 !important;
    border-radius: 10px !important;
    color: #64748b !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 500 !important;
    font-size: 1rem !important;
    padding: 14px 28px !important;
    cursor: pointer !important;
}

.gradio-container button.secondary:hover {
    border-color: #cbd5e1 !important;
    color: #374151 !important;
}

/* ── Output boxes ── */
.gradio-container .gr-markdown,
.gradio-container .prose {
    background: #f8f9fb !important;
    border: 1.5px solid #e2e8f0 !important;
    border-radius: 10px !important;
    padding: 16px 20px !important;
    color: #0f172a !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 1rem !important;
    line-height: 1.75 !important;
    min-height: 72px !important;
    overflow: visible !important;
}

/* ── Divider ── */
.section-divider {
    border: none;
    border-top: 1px solid #f1f5f9;
    margin: 8px 0 20px;
}

/* ── Footer ── */
.footer {
    text-align: center;
    padding: 32px 0 8px;
    color: #94a3b8;
    font-size: 0.85rem;
    border-top: 1px solid #e5e7eb;
    margin-top: 16px;
}
"""

# ── UI ────────────────────────────────────────────────────────────────────────
with gr.Blocks(css=css, title="AI Assistant") as demo:

    # ── Hero Header ──
    gr.HTML("""
    <div class="hero">
        <div class="hero-badge">✦ Powered by Hugging Face</div>
        <div class="hero-title">AI <span>Assistant</span></div>
        <div class="hero-subtitle">
            5 professional AI tools in one place —<br>
            analyze, summarize, answer, translate, and detect emotions.
        </div>
    </div>
    """)

    # ── 1. Sentiment ──────────────────────────────────────────────────────────
    gr.HTML("""
    <div class="tool-section">
        <div class="tool-header">
            <div class="tool-icon icon-sentiment">😊</div>
            <div>
                <div class="tool-title">Sentiment Analysis</div>
                <div class="tool-desc">Detect whether your text is positive or negative</div>
            </div>
        </div>
    """)
    s_in  = gr.Textbox(lines=3, placeholder="Type any sentence, review, or feedback…", label="Your Text")
    s_out = gr.Markdown(label="Result")
    with gr.Row():
        gr.Button("Clear", variant="secondary").click(lambda: ("", ""), outputs=[s_in, s_out])
        gr.Button("Analyze →", variant="primary").click(analyze_sentiment, s_in, s_out)
    gr.HTML("</div>")

    # ── 2. Summarize ──────────────────────────────────────────────────────────
    gr.HTML("""
    <div class="tool-section">
        <div class="tool-header">
            <div class="tool-icon icon-summarize">📝</div>
            <div>
                <div class="tool-title">Text Summarization</div>
                <div class="tool-desc">Compress long paragraphs into a concise summary</div>
            </div>
        </div>
    """)
    sm_in  = gr.Textbox(lines=5, placeholder="Paste a long paragraph or article (30+ words)…", label="Long Text")
    sm_out = gr.Markdown(label="Summary")
    with gr.Row():
        gr.Button("Clear", variant="secondary").click(lambda: ("", ""), outputs=[sm_in, sm_out])
        gr.Button("Summarize →", variant="primary").click(summarize_text, sm_in, sm_out)
    gr.HTML("</div>")

    # ── 3. Q&A ────────────────────────────────────────────────────────────────
    gr.HTML("""
    <div class="tool-section">
        <div class="tool-header">
            <div class="tool-icon icon-qa">💡</div>
            <div>
                <div class="tool-title">Question Answering</div>
                <div class="tool-desc">Ask any question based on a paragraph you provide</div>
            </div>
        </div>
    """)
    qa_ctx = gr.Textbox(lines=4, placeholder="Paste a paragraph that contains the answer…", label="Context Paragraph")
    qa_q   = gr.Textbox(lines=2, placeholder="What do you want to know from the paragraph?", label="Your Question")
    qa_out = gr.Markdown(label="Answer")
    with gr.Row():
        gr.Button("Clear", variant="secondary").click(lambda: ("", "", ""), outputs=[qa_ctx, qa_q, qa_out])
        gr.Button("Find Answer →", variant="primary").click(answer_question, [qa_ctx, qa_q], qa_out)
    gr.HTML("</div>")

    # ── 4. Translate ──────────────────────────────────────────────────────────
    gr.HTML("""
    <div class="tool-section">
        <div class="tool-header">
            <div class="tool-icon icon-translate">🌐</div>
            <div>
                <div class="tool-title">English → French Translation</div>
                <div class="tool-desc">Instantly translate any English text to French</div>
            </div>
        </div>
    """)
    t_in  = gr.Textbox(lines=3, placeholder="Type your English text here…", label="English Text")
    t_out = gr.Markdown(label="French Translation")
    with gr.Row():
        gr.Button("Clear", variant="secondary").click(lambda: ("", ""), outputs=[t_in, t_out])
        gr.Button("Translate →", variant="primary").click(translate_text, t_in, t_out)
    gr.HTML("</div>")

    # ── 5. Emotions ───────────────────────────────────────────────────────────
    gr.HTML("""
    <div class="tool-section">
        <div class="tool-header">
            <div class="tool-icon icon-emotion">🎭</div>
            <div>
                <div class="tool-title">Emotion Detection</div>
                <div class="tool-desc">Detect 7 emotions — joy, sadness, anger, fear, surprise, disgust, neutral</div>
            </div>
        </div>
    """)
    e_in  = gr.Textbox(lines=3, placeholder="Describe how you feel or write any expressive text…", label="Your Text")
    e_out = gr.Markdown(label="Emotion Breakdown")
    with gr.Row():
        gr.Button("Clear", variant="secondary").click(lambda: ("", ""), outputs=[e_in, e_out])
        gr.Button("Detect Emotion →", variant="primary").click(detect_emotion, e_in, e_out)
    gr.HTML("</div>")

    # ── Footer ────────────────────────────────────────────────────────────────
    gr.HTML("""
    <div class="footer">
        Built with 🤗 Hugging Face Inference API · Gradio · by Deekshav543
    </div>
    """)

demo.launch()
import os, requests, gradio as gr

HF_TOKEN = os.environ.get("HF_TOKEN", "")
HEADERS  = {"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"}
BASE     = "https://router.huggingface.co/hf-inference/models"
MODELS   = {
    "sentiment": f"{BASE}/distilbert-base-uncased-finetuned-sst-2-english",
    "summarize": f"{BASE}/facebook/bart-large-cnn",
    "qa":        f"{BASE}/deepset/roberta-base-squad2",
    "translate": f"{BASE}/Helsinki-NLP/opus-mt-en-fr",
    "emotion":   f"{BASE}/j-hartmann/emotion-english-distilroberta-base",
}

def api(key, payload):
    try:
        r = requests.post(MODELS[key], headers=HEADERS, json=payload, timeout=30)
        if r.status_code == 503: return None, "⏳ Model warming up — wait 20s and retry."
        if r.status_code == 401: return None, "❌ Invalid HF_TOKEN secret."
        if not r.ok: return None, f"❌ Error {r.status_code}: {r.text}"
        return r.json(), None
    except requests.exceptions.Timeout: return None, "⏱️ Timed out. Try again."
    except Exception as e: return None, f"❌ {e}"

def sentiment(text):
    if not text.strip(): return "⚠️ Enter some text."
    d, e = api("sentiment", {"inputs": text})
    if e: return e
    r = d[0][0] if isinstance(d[0], list) else d[0]
    return ("🟢 **POSITIVE**" if r["label"]=="POSITIVE" else "🔴 **NEGATIVE**") + f"\n\nConfidence: {round(r['score']*100,1)}%"

def summarize(text):
    if not text.strip(): return "⚠️ Enter some text."
    if len(text.split()) < 30: return "⚠️ Need at least 30 words."
    d, e = api("summarize", {"inputs": text, "parameters": {"max_length": 120, "min_length": 30, "do_sample": False}})
    if e: return e
    return f"📝 **Summary:**\n\n{d[0]['summary_text']}"

def qa(context, question):
    if not context.strip() or not question.strip(): return "⚠️ Provide both context and question."
    d, e = api("qa", {"inputs": {"question": question, "context": context}})
    if e: return e
    ans = d.get("answer","")
    if not ans.strip(): return "❓ No answer found. Try rephrasing."
    return f"💡 **Answer:** {ans}\n\nConfidence: {round(d.get('score',0)*100,1)}%"

def translate(text):
    if not text.strip(): return "⚠️ Enter some text."
    d, e = api("translate", {"inputs": text})
    if e: return e
    return f"🇫🇷 **Translation:**\n\n{d[0]['translation_text']}"

def emotion(text):
    if not text.strip(): return "⚠️ Enter some text."
    d, e = api("emotion", {"inputs": text})
    if e: return e
    results  = d[0] if isinstance(d[0], list) else d
    sorted_e = sorted(results, key=lambda x: x["score"], reverse=True)
    emap = {"joy":"😄","sadness":"😢","anger":"😠","fear":"😨","surprise":"😲","disgust":"🤢","neutral":"😐"}
    top = sorted_e[0]
    out = f"{emap.get(top['label'].lower(),'🎭')} **{top['label'].upper()}**\n\n"
    for em in sorted_e:
        bar = "█"*int(em["score"]*20) + "░"*(20-int(em["score"]*20))
        out += f"\n{emap.get(em['label'].lower(),'🎭')} `{em['label']:<9}` {bar} {round(em['score']*100,1)}%"
    return out

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body {
    height: 100%;
    font-family: 'Inter', sans-serif !important;
    background: #080810 !important;
}

.gradio-container {
    background: transparent !important;
    min-height: 100vh !important;
    font-family: 'Inter', sans-serif !important;
    padding: 0 !important;
    max-width: 100% !important;
}

/* Gradient background */
.main-wrap {
    min-height: 100vh;
    background: linear-gradient(135deg, #080810 0%, #0f0f2e 40%, #12082a 70%, #080810 100%);
    padding: 32px 16px 24px;
    display: flex;
    flex-direction: column;
    align-items: center;
}

/* Header */
.top-header {
    text-align: center;
    margin-bottom: 32px;
}

.logo-ring {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 60px; height: 60px;
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    border-radius: 18px;
    font-size: 1.8rem;
    margin-bottom: 16px;
    box-shadow: 0 8px 32px rgba(99,102,241,0.35);
}

.main-title {
    font-size: 2.5rem;
    font-weight: 700;
    letter-spacing: -1px;
    color: #ffffff;
    margin-bottom: 8px;
}

.main-title span {
    background: linear-gradient(90deg, #818cf8, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.main-sub {
    font-size: 0.95rem;
    color: #6b7280;
    font-weight: 400;
}

/* Center container */
.center-box {
    width: 100%;
    max-width: 780px;
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 24px;
    padding: 28px;
    backdrop-filter: blur(20px);
    box-shadow: 0 24px 80px rgba(0,0,0,0.5);
}

/* Tab nav */
.tab-nav {
    display: flex !important;
    gap: 6px !important;
    background: rgba(0,0,0,0.3) !important;
    border: 1px solid rgba(255,255,255,0.06) !important;
    border-radius: 14px !important;
    padding: 6px !important;
    margin-bottom: 24px !important;
    overflow-x: auto !important;
}

.tab-nav button {
    flex: 1 !important;
    border-radius: 10px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 500 !important;
    font-size: 0.82rem !important;
    color: #6b7280 !important;
    padding: 9px 12px !important;
    border: none !important;
    background: transparent !important;
    transition: all 0.2s ease !important;
    white-space: nowrap !important;
    cursor: pointer !important;
}

.tab-nav button:hover {
    color: #d1d5db !important;
    background: rgba(255,255,255,0.05) !important;
}

.tab-nav button.selected {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    color: #ffffff !important;
    box-shadow: 0 4px 14px rgba(99,102,241,0.4) !important;
}

/* Inputs */
.gradio-container textarea,
.gradio-container input[type="text"] {
    background: rgba(0,0,0,0.35) !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 12px !important;
    color: #f1f5f9 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.95rem !important;
    padding: 14px 16px !important;
    line-height: 1.6 !important;
    transition: border-color 0.2s, box-shadow 0.2s !important;
    width: 100% !important;
    resize: vertical !important;
}

.gradio-container textarea:focus,
.gradio-container input[type="text"]:focus {
    border-color: #6366f1 !important;
    outline: none !important;
    box-shadow: 0 0 0 3px rgba(99,102,241,0.15) !important;
    background: rgba(0,0,0,0.5) !important;
}

.gradio-container textarea::placeholder,
.gradio-container input[type="text"]::placeholder {
    color: #4b5563 !important;
}

/* Labels */
.gradio-container label span {
    color: #9ca3af !important;
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    letter-spacing: 1px !important;
    text-transform: uppercase !important;
}

/* Buttons */
.gradio-container button.primary {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    border: none !important;
    border-radius: 12px !important;
    color: #fff !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    padding: 13px 28px !important;
    cursor: pointer !important;
    transition: opacity 0.2s, transform 0.15s, box-shadow 0.2s !important;
    box-shadow: 0 4px 14px rgba(99,102,241,0.35) !important;
    letter-spacing: 0.2px !important;
}

.gradio-container button.primary:hover {
    opacity: 0.9 !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(99,102,241,0.45) !important;
}

.gradio-container button.primary:active {
    transform: translateY(0) !important;
}

.gradio-container button.secondary {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 12px !important;
    color: #9ca3af !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 500 !important;
    font-size: 0.95rem !important;
    padding: 13px 22px !important;
    cursor: pointer !important;
    transition: all 0.2s !important;
}

.gradio-container button.secondary:hover {
    border-color: rgba(255,255,255,0.2) !important;
    color: #d1d5db !important;
    background: rgba(255,255,255,0.08) !important;
}

/* Output */
.gradio-container .gr-markdown,
.gradio-container .prose {
    background: rgba(0,0,0,0.3) !important;
    border: 1px solid rgba(255,255,255,0.06) !important;
    border-radius: 12px !important;
    padding: 16px 20px !important;
    color: #e2e8f0 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.95rem !important;
    line-height: 1.75 !important;
    min-height: 80px !important;
    overflow: visible !important;
    white-space: pre-wrap !important;
    word-break: break-word !important;
}

/* Tool description */
.tool-info {
    display: flex;
    align-items: center;
    gap: 12px;
    background: rgba(99,102,241,0.07);
    border: 1px solid rgba(99,102,241,0.15);
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 20px;
}

.tool-info-icon { font-size: 1.5rem; }

.tool-info-text { font-size: 0.85rem; color: #9ca3af; line-height: 1.5; }
.tool-info-text strong { color: #c7d2fe; font-weight: 600; display: block; margin-bottom: 2px; }

/* Footer */
.footer {
    text-align: center;
    margin-top: 20px;
    color: #374151;
    font-size: 0.78rem;
    letter-spacing: 0.3px;
}

/* Loading spinner override */
.generating { border-color: #6366f1 !important; }
"""

with gr.Blocks(css=CSS, title="AI Assistant", theme=gr.themes.Base()) as demo:

    gr.HTML("""
    <div class="main-wrap">
    <div class="top-header">
        <div class="logo-ring">🤖</div>
        <div class="main-title">AI <span>Assistant</span></div>
        <div class="main-sub">All-in-one AI tools — powered by Hugging Face</div>
    </div>
    <div class="center-box">
    """)

    with gr.Tabs():

        with gr.Tab("😊 Sentiment"):
            gr.HTML("""<div class="tool-info">
                <div class="tool-info-icon">😊</div>
                <div class="tool-info-text">
                    <strong>Sentiment Analysis</strong>
                    Detect whether your text is positive or negative with confidence score.
                </div>
            </div>""")
            s_in  = gr.Textbox(lines=4, placeholder="Type any sentence, review, or feedback…", label="Your Text")
            s_out = gr.Markdown(label="Result")
            with gr.Row():
                gr.Button("🗑 Clear", variant="secondary").click(lambda: ("", ""), outputs=[s_in, s_out])
                gr.Button("Analyze →", variant="primary").click(sentiment, s_in, s_out)

        with gr.Tab("📝 Summarize"):
            gr.HTML("""<div class="tool-info">
                <div class="tool-info-icon">📝</div>
                <div class="tool-info-text">
                    <strong>Text Summarization</strong>
                    Compress long paragraphs or articles into a concise, readable summary.
                </div>
            </div>""")
            sm_in  = gr.Textbox(lines=5, placeholder="Paste a long paragraph or article (minimum 30 words)…", label="Long Text")
            sm_out = gr.Markdown(label="Summary")
            with gr.Row():
                gr.Button("🗑 Clear", variant="secondary").click(lambda: ("", ""), outputs=[sm_in, sm_out])
                gr.Button("Summarize →", variant="primary").click(summarize, sm_in, sm_out)

        with gr.Tab("💡 Q&A"):
            gr.HTML("""<div class="tool-info">
                <div class="tool-info-icon">💡</div>
                <div class="tool-info-text">
                    <strong>Question Answering</strong>
                    Paste any paragraph and ask a question — AI extracts the answer from it.
                </div>
            </div>""")
            qa_ctx = gr.Textbox(lines=4, placeholder="Paste a paragraph that contains the answer…", label="Context Paragraph")
            qa_q   = gr.Textbox(lines=2, placeholder="What do you want to know?", label="Your Question")
            qa_out = gr.Markdown(label="Answer")
            with gr.Row():
                gr.Button("🗑 Clear", variant="secondary").click(lambda: ("", "", ""), outputs=[qa_ctx, qa_q, qa_out])
                gr.Button("Find Answer →", variant="primary").click(qa, [qa_ctx, qa_q], qa_out)

        with gr.Tab("🌐 Translate"):
            gr.HTML("""<div class="tool-info">
                <div class="tool-info-icon">🌐</div>
                <div class="tool-info-text">
                    <strong>English → French Translation</strong>
                    Instantly translate any English text to French using a neural MT model.
                </div>
            </div>""")
            t_in  = gr.Textbox(lines=4, placeholder="Type your English text here…", label="English Text")
            t_out = gr.Markdown(label="French Translation")
            with gr.Row():
                gr.Button("🗑 Clear", variant="secondary").click(lambda: ("", ""), outputs=[t_in, t_out])
                gr.Button("Translate →", variant="primary").click(translate, t_in, t_out)

        with gr.Tab("🎭 Emotions"):
            gr.HTML("""<div class="tool-info">
                <div class="tool-info-icon">🎭</div>
                <div class="tool-info-text">
                    <strong>Emotion Detection</strong>
                    Identify 7 emotions: joy, sadness, anger, fear, surprise, disgust, neutral.
                </div>
            </div>""")
            e_in  = gr.Textbox(lines=4, placeholder="Write how you feel or any expressive sentence…", label="Your Text")
            e_out = gr.Markdown(label="Emotion Breakdown")
            with gr.Row():
                gr.Button("🗑 Clear", variant="secondary").click(lambda: ("", ""), outputs=[e_in, e_out])
                gr.Button("Detect Emotion →", variant="primary").click(emotion, e_in, e_out)

    gr.HTML("""
    </div>
    <div class="footer">Built with 🤗 Hugging Face + Gradio &nbsp;·&nbsp; by Deekshav543</div>
    </div>
    """)

demo.launch()
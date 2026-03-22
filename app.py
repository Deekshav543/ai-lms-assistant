import os, requests, gradio as gr

HF_TOKEN = os.environ.get("HF_TOKEN", "")
H = {"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"}
B = "https://router.huggingface.co/hf-inference/models"
M = {
    "s": f"{B}/distilbert-base-uncased-finetuned-sst-2-english",
    "z": f"{B}/facebook/bart-large-cnn",
    "q": f"{B}/deepset/roberta-base-squad2",
    "t": f"{B}/Helsinki-NLP/opus-mt-en-fr",
    "e": f"{B}/j-hartmann/emotion-english-distilroberta-base",
}

def call(k, p):
    try:
        r = requests.post(M[k], headers=H, json=p, timeout=40)
        if r.status_code == 503: return None, "⏳ Model warming up — retry in 20s."
        if r.status_code == 401: return None, "❌ Invalid HF_TOKEN."
        if not r.ok: return None, f"❌ {r.status_code}: {r.text[:120]}"
        return r.json(), None
    except Exception as ex: return None, f"❌ {ex}"

def sentiment(t):
    if not t.strip(): return "⚠️ Enter text."
    d, e = call("s", {"inputs": t[:512]})
    if e: return e
    r = d[0][0] if isinstance(d[0], list) else d[0]
    icon = "🟢" if r["label"] == "POSITIVE" else "🔴"
    return f"{icon} **{r['label']}**\n\nConfidence: **{round(r['score']*100,2)}%**"

def summarize(t):
    if not t.strip(): return "⚠️ Enter text."
    if len(t.split()) < 30: return "⚠️ Need 30+ words."
    d, e = call("z", {"inputs": t, "parameters": {"max_length": 100, "min_length": 25, "do_sample": False}})
    if e: return e
    return d[0]["summary_text"]

def answer_q(ctx, q):
    if not ctx.strip() or not q.strip(): return "⚠️ Provide context and question."
    d, e = call("q", {"inputs": {"question": q, "context": ctx}})
    if e: return e
    ans = d.get("answer","").strip()
    return f"**Answer:** {ans}\n\nConfidence: {round(d.get('score',0)*100,2)}%" if ans else "❓ No answer found."

def translate(t):
    if not t.strip(): return "⚠️ Enter text."
    d, e = call("t", {"inputs": t[:512]})
    if e: return e
    return d[0]["translation_text"]

def emotion(t):
    if not t.strip(): return "⚠️ Enter text."
    d, e = call("e", {"inputs": t[:512]})
    if e: return e
    rows = sorted(d[0] if isinstance(d[0], list) else d, key=lambda x: x["score"], reverse=True)
    em = {"joy":"😄","sadness":"😢","anger":"😠","fear":"😨","surprise":"😲","disgust":"🤢","neutral":"😐"}
    top = rows[0]
    out = f"{em.get(top['label'].lower(),'🎭')} **{top['label'].upper()}**\n\n"
    for r in rows:
        pct = round(r["score"]*100,1)
        bar = "█"*int(pct/5) + "░"*(20-int(pct/5))
        out += f"{em.get(r['label'].lower(),'🎭')} `{r['label']:<9}` {bar} {pct}%\n"
    return out.strip()

CSS = """
/* ═════════════════════════════════════════════════════════════ */
/* ROOT & GLOBAL STYLES */
/* ═════════════════════════════════════════════════════════════ */
:root {
    --bg-main: #0a0e1e;
    --bg-surface: #0f1321;
    --bg-input: #13192b;
    --primary: #4facfe;
    --secondary: #00f2fe;
    --accent: rgba(79, 172, 254, 0.12);
    --text-main: #e2e8f0;
    --text-muted: #6b7280;
    --text-bright: #ffffff;
    --radius: 12px;
}

body {
    background: var(--bg-main) !important;
    font-family: 'Inter', -apple-system, sans-serif !important;
    margin: 0 !important;
    padding: 0 !important;
}

.gradio-container {
    max-width: 1200px !important;
    margin: 0 auto !important;
    background: var(--bg-main) !important;
    border: none !important;
    box-shadow: none !important;
    padding: 20px !important;
    min-height: 100vh;
}

/* Hide Footer */
footer { display: none !important; }

/* ═════════════════════════════════════════════════════════════ */
/* HEADER AREA */
/* ═════════════════════════════════════════════════════════════ */
#app-header {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 16px 24px;
    background: var(--bg-surface);
    border: 1px solid var(--accent);
    border-radius: var(--radius);
    margin-bottom: 24px;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
}

#hdr-icon {
    width: 36px;
    height: 36px;
    background: linear-gradient(135deg, var(--primary) 0%, var(--secondary) 100%);
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.2rem;
    box-shadow: 0 0 15px rgba(79, 172, 254, 0.3);
}

#hdr-title {
    font-size: 1.25rem;
    font-weight: 800;
    color: var(--text-bright);
    letter-spacing: -0.5px;
}

#hdr-title span {
    background: linear-gradient(90deg, var(--primary) 0%, var(--secondary) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* ═════════════════════════════════════════════════════════════ */
/* TABS STYLING */
/* ═════════════════════════════════════════════════════════════ */
.tabs {
    border: 1px solid var(--accent) !important;
    border-radius: var(--radius) !important;
    background: var(--bg-surface) !important;
    overflow: hidden !important;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
}

.tab-nav {
    background: var(--bg-surface) !important;
    border-bottom: 1px solid var(--accent) !important;
    padding: 10px 20px !important;
    gap: 8px !important;
}

.tab-nav button {
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    color: var(--text-muted) !important;
    padding: 8px 16px !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    border: 1px solid transparent !important;
}

.tab-nav button:hover {
    color: var(--text-bright) !important;
    background: rgba(79, 172, 254, 0.05) !important;
}

.tab-nav button.selected {
    color: var(--text-bright) !important;
    background: rgba(79, 172, 254, 0.1) !important;
    border: 1px solid var(--primary) !important;
}

/* ═════════════════════════════════════════════════════════════ */
/* CONTENT LAYOUT */
/* ═════════════════════════════════════════════════════════════ */
.tabitem {
    padding: 24px !important;
    background: transparent !important;
}

.tool-label {
    margin-bottom: 20px;
}

.tool-label-name {
    font-size: 1.1rem;
    font-weight: 700;
    color: var(--primary);
}

.tool-label-desc {
    font-size: 0.85rem;
    color: var(--text-muted);
    margin-left: 8px;
}

/* Grid layout for Input/Output */
.content-row {
    display: grid !important;
    grid-template-columns: 1.5fr 1fr !important;
    gap: 24px !important;
    align-items: start !important;
}

@media (max-width: 768px) {
    .content-row {
        grid-template-columns: 1fr !important;
    }
}

/* ═════════════════════════════════════════════════════════════ */
/* COMPONENTS */
/* ═════════════════════════════════════════════════════════════ */
.gradio-container textarea {
    background: var(--bg-input) !important;
    border: 1px solid var(--accent) !important;
    border-radius: 8px !important;
    color: var(--text-main) !important;
    padding: 14px !important;
    font-size: 0.95rem !important;
    transition: all 0.2s !important;
}

.gradio-container textarea:focus {
    border-color: var(--primary) !important;
    box-shadow: 0 0 0 2px rgba(79, 172, 254, 0.2) !important;
}

/* Results Area */
.output-box {
    background: var(--bg-input) !important;
    border: 1px solid var(--accent) !important;
    border-radius: 8px !important;
    padding: 20px !important;
    min-height: 200px;
    height: 100%;
}

/* Buttons */
.button-row {
    display: flex !important;
    gap: 12px !important;
    margin-top: 16px;
}

.primary-btn {
    background: linear-gradient(135deg, var(--primary) 0%, var(--secondary) 100%) !important;
    color: white !important;
    border: none !important;
    padding: 12px 24px !important;
    font-weight: 700 !important;
    border-radius: 8px !important;
    cursor: pointer !important;
    flex: 2 !important;
    transition: all 0.2s !important;
}

.primary-btn:hover {
    transform: translateY(-2px);
    box-shadow: 0 4px 15px rgba(79, 172, 254, 0.4);
}

.secondary-btn {
    background: rgba(255, 255, 255, 0.05) !important;
    color: var(--text-muted) !important;
    border: 1px solid var(--accent) !important;
    padding: 12px 24px !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
    cursor: pointer !important;
    flex: 1 !important;
    transition: all 0.2s !important;
}

.secondary-btn:hover {
    background: rgba(255, 255, 255, 0.1) !important;
    color: var(--text-bright) !important;
}
"""

with gr.Blocks(css=CSS, title="AI Assistant", theme=gr.themes.Base()) as demo:
    
    with gr.Column(elem_id="main-container"):
        gr.HTML("""<div id="app-header">
            <div id="hdr-icon">🤖</div>
            <div id="hdr-title">AI <span>Assistant</span></div>
        </div>""")

        with gr.Tabs(elem_classes="tabs"):
            
            # ──── SENTIMENT ────
            with gr.Tab("😊 Sentiment"):
                with gr.Column(elem_classes="tabitem"):
                    gr.HTML("""<div class="tool-label">
                        <span class="tool-label-icon">😊</span>
                        <span class="tool-label-name">Sentiment Analysis</span>
                        <span class="tool-label-desc">Identify the emotional tone of your text</span>
                    </div>""")
                    
                    with gr.Row(elem_classes="content-row"):
                        with gr.Column():
                            s_in = gr.Textbox(lines=8, placeholder="Type or paste text to analyze...", label="Input Text", show_label=False)
                            with gr.Row(elem_classes="button-row"):
                                s_clr = gr.Button("Clear", elem_classes="secondary-btn")
                                s_btn = gr.Button("Analyze Tone", elem_classes="primary-btn")
                        with gr.Column(elem_classes="output-box"):
                            s_out = gr.Markdown(value="*Results will be displayed here*", label="Analysis Result")
                    
                    s_btn.click(sentiment, s_in, s_out)
                    s_clr.click(lambda: ("", "*Results will be displayed here*"), outputs=[s_in, s_out])

            # ──── SUMMARIZE ────
            with gr.Tab("📝 Summarize"):
                with gr.Column(elem_classes="tabitem"):
                    gr.HTML("""<div class="tool-label">
                        <span class="tool-label-icon">📝</span>
                        <span class="tool-label-name">Text Summarization</span>
                        <span class="tool-label-desc">Get the key points from long articles</span>
                    </div>""")
                    
                    with gr.Row(elem_classes="content-row"):
                        with gr.Column():
                            sm_in = gr.Textbox(lines=8, placeholder="Paste text here (30+ words)...", label="Input Text", show_label=False)
                            with gr.Row(elem_classes="button-row"):
                                sm_clr = gr.Button("Clear", elem_classes="secondary-btn")
                                sm_btn = gr.Button("Generate Summary", elem_classes="primary-btn")
                        with gr.Column(elem_classes="output-box"):
                            sm_out = gr.Markdown(value="*Summary will appear here*", label="Summary Result")
                    
                    sm_btn.click(summarize, sm_in, sm_out)
                    sm_clr.click(lambda: ("", "*Summary will appear here*"), outputs=[sm_in, sm_out])

            # ──── Q&A ────
            with gr.Tab("💡 Q&A"):
                with gr.Column(elem_classes="tabitem"):
                    gr.HTML("""<div class="tool-label">
                        <span class="tool-label-icon">💡</span>
                        <span class="tool-label-name">Question Answering</span>
                        <span class="tool-label-desc">Provide context and ask a question</span>
                    </div>""")
                    
                    with gr.Row(elem_classes="content-row"):
                        with gr.Column():
                            qa_ctx = gr.Textbox(lines=4, placeholder="Context (e.g., a paragraph from a book)...", label="Context")
                            qa_q = gr.Textbox(lines=2, placeholder="What would you like to know?", label="Your Question")
                            with gr.Row(elem_classes="button-row"):
                                qa_clr = gr.Button("Clear", elem_classes="secondary-btn")
                                qa_btn = gr.Button("Find Answer", elem_classes="primary-btn")
                        with gr.Column(elem_classes="output-box"):
                            qa_out = gr.Markdown(value="*Extracted answer will appear here*", label="Answer Result")
                    
                    qa_btn.click(answer_q, [qa_ctx, qa_q], qa_out)
                    qa_clr.click(lambda: ("", "", "*Extracted answer will appear here*"), outputs=[qa_ctx, qa_q, qa_out])

            # ──── TRANSLATE ────
            with gr.Tab("🌐 Translate"):
                with gr.Column(elem_classes="tabitem"):
                    gr.HTML("""<div class="tool-label">
                        <span class="tool-label-icon">🌐</span>
                        <span class="tool-label-name">Translation</span>
                        <span class="tool-label-desc">Instant English to French translation</span>
                    </div>""")
                    
                    with gr.Row(elem_classes="content-row"):
                        with gr.Column():
                            t_in = gr.Textbox(lines=8, placeholder="Enter English text...", label="English Input", show_label=False)
                            with gr.Row(elem_classes="button-row"):
                                t_clr = gr.Button("Clear", elem_classes="secondary-btn")
                                t_btn = gr.Button("Translate", elem_classes="primary-btn")
                        with gr.Column(elem_classes="output-box"):
                            t_out = gr.Markdown(value="*Translation will appear here*", label="French Output")
                    
                    t_btn.click(translate, t_in, t_out)
                    t_clr.click(lambda: ("", "*Translation will appear here*"), outputs=[t_in, t_out])

            # ──── EMOTION ────
            with gr.Tab("🎭 Emotion"):
                with gr.Column(elem_classes="tabitem"):
                    gr.HTML("""<div class="tool-label">
                        <span class="tool-label-icon">🎭</span>
                        <span class="tool-label-name">Emotion Detection</span>
                        <span class="tool-label-desc">Detect specific emotions like joy, anger, or fear</span>
                    </div>""")
                    
                    with gr.Row(elem_classes="content-row"):
                        with gr.Column():
                            e_in = gr.Textbox(lines=8, placeholder="Express your feelings...", label="Input Text", show_label=False)
                            with gr.Row(elem_classes="button-row"):
                                e_clr = gr.Button("Clear", elem_classes="secondary-btn")
                                e_btn = gr.Button("Analyze Emotions", elem_classes="primary-btn")
                        with gr.Column(elem_classes="output-box"):
                            e_out = gr.Markdown(value="*Emotion breakdown will appear here*", label="Emotion Analysis")
                    
                    e_btn.click(emotion, e_in, e_out)
                    e_clr.click(lambda: ("", "*Emotion breakdown will appear here*"), outputs=[e_in, e_out])

if __name__ == "__main__":
    demo.launch()

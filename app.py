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
/* VIEWPORT & CONTAINER LOCK */
/* ═════════════════════════════════════════════════════════════ */

* { box-sizing: border-box; }

html, body {
    height: 100vh !important;
    max-height: 100vh !important;
    width: 100vw !important;
    margin: 0 !important;
    padding: 0 !important;
    overflow: hidden !important;
    background: #0a0e1e !important;
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Inter', sans-serif !important;
}

.gradio-container {
    height: 100vh !important;
    max-height: 100vh !important;
    width: 100% !important;
    max-width: 100% !important;
    padding: 0 !important;
    margin: 0 !important;
    gap: 0 !important;
    border-radius: 0 !important;
    background: #0a0e1e !important;
    display: flex !important;
    flex-direction: column !important;
    overflow: hidden !important;
}

.gradio-container > .main,
.gradio-container > .main > .wrap {
    height: 100% !important;
    max-height: 100% !important;
    padding: 0 !important;
    margin: 0 !important;
    gap: 0 !important;
    overflow: hidden !important;
}

footer, .footer, .footer-wrap, .gradio-footer,
footer.svelte-1ax1toq, .svelte-1ax1toq.footer { 
    display: none !important; 
}

/* ═════════════════════════════════════════════════════════════ */
/* HEADER - COMPACT & ALIGNED */
/* ═════════════════════════════════════════════════════════════ */

#app-header {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 10px 20px;
    background: #0f1321;
    border-bottom: 1px solid rgba(79, 172, 254, 0.12);
    flex-shrink: 0;
    height: 48px;
    width: 100%;
}

#hdr-icon {
    width: 24px;
    height: 24px;
    background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
    border-radius: 4px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.9rem;
    box-shadow: 0 2px 8px rgba(79, 172, 254, 0.2);
    flex-shrink: 0;
}

#hdr-title {
    font-size: 0.95rem;
    font-weight: 700;
    color: #fff;
    letter-spacing: -0.3px;
}

#hdr-title span {
    background: linear-gradient(90deg, #4facfe 0%, #00f2fe 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

/* ═════════════════════════════════════════════════════════════ */
/* TABS - CLEAN & ALIGNED LEFT */
/* ═════════════════════════════════════════════════════════════ */

.tabs {
    display: flex !important;
    flex-direction: column !important;
    height: 100% !important;
    max-height: 100% !important;
    overflow: hidden !important;
    gap: 0 !important;
    border-radius: 0 !important;
    background: transparent !important;
}

.tab-nav {
    display: flex !important;
    gap: 4px !important;
    padding: 8px 20px !important;
    background: #0f1321 !important;
    border-bottom: 1px solid rgba(255, 255, 255, 0.05) !important;
    border-radius: 0 !important;
    margin: 0 !important;
    flex-shrink: 0 !important;
    height: auto !important;
    align-items: center !important;
    flex-wrap: nowrap !important;
    overflow-x: auto !important;
    overflow-y: hidden !important;
    scrollbar-width: none !important;
}

.tab-nav::-webkit-scrollbar { display: none !important; }

.tab-nav button {
    border-radius: 5px !important;
    font-family: inherit !important;
    font-weight: 500 !important;
    font-size: 0.8rem !important;
    color: #6b7280 !important;
    padding: 6px 14px !important;
    border: none !important;
    background: transparent !important;
    transition: all 0.2s !important;
    cursor: pointer !important;
    white-space: nowrap !important;
    height: 32px !important;
    flex-shrink: 0 !important;
    position: relative !important;
}

.tab-nav button:hover {
    color: #d1d5db !important;
    background: rgba(79, 172, 254, 0.08) !important;
}

.tab-nav button.selected {
    color: #fff !important;
    background: rgba(79, 172, 254, 0.15) !important;
    border-bottom: 2px solid #4facfe !important;
}

/* ═════════════════════════════════════════════════════════════ */
/* TAB CONTENT - CENTER WRAPPER */
/* ═════════════════════════════════════════════════════════════ */

.tabitem {
    flex: 1 !important;
    display: flex !important;
    flex-direction: column !important;
    padding: 16px 0 !important;
    gap: 12px !important;
    overflow: hidden !important;
    min-height: 0 !important;
    height: 100% !important;
    align-items: center !important;
    width: 100% !important;
}

.tab-content, .tabpanel {
    flex: 1 !important;
    display: flex !important;
    flex-direction: column !important;
    overflow: hidden !important;
    gap: 12px !important;
    min-height: 0 !important;
    width: 100% !important;
    max-width: 1200px !important;
    padding: 0 20px !important;
}

/* ═════════════════════════════════════════════════════════════ */
/* TOOL LABEL */
/* ═════════════════════════════════════════════════════════════ */

.tool-label {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-shrink: 0;
    padding: 0 0 4px 0;
    margin-bottom: 4px;
}

.tool-label-icon { font-size: 1.1rem; }
.tool-label-name { font-size: 0.85rem; font-weight: 600; color: #4facfe; }
.tool-label-desc { font-size: 0.7rem; color: #4b5563; }

/* ═════════════════════════════════════════════════════════════ */
/* MAIN CONTENT ROW - 70/30 SPLIT */
/* ═════════════════════════════════════════════════════════════ */

.content-row {
    display: flex !important;
    flex-direction: row !important;
    gap: 16px !important;
    flex: 1 !important;
    min-height: 0 !important;
    overflow: hidden !important;
    width: 100% !important;
    align-items: stretch !important;
}

.input-col {
    display: flex !important;
    flex-direction: column !important;
    flex: 0 0 68% !important;
    gap: 10px !important;
    min-height: 0 !important;
    min-width: 0 !important;
    overflow: hidden !important;
}

.output-col {
    display: flex !important;
    flex-direction: column !important;
    flex: 0 0 32% !important;
    gap: 10px !important;
    min-height: 0 !important;
    min-width: 0 !important;
    overflow: hidden !important;
}

/* ═════════════════════════════════════════════════════════════ */
/* FORM ELEMENTS */
/* ═════════════════════════════════════════════════════════════ */

.gradio-container textarea,
.gradio-container input[type=text] {
    background: #13192b !important;
    border: 1px solid rgba(79, 172, 254, 0.12) !important;
    border-radius: 6px !important;
    color: #e2e8f0 !important;
    font-family: inherit !important;
    font-size: 0.83rem !important;
    padding: 10px 12px !important;
    line-height: 1.5 !important;
    resize: none !important;
    width: 100% !important;
    transition: border-color 0.2s, box-shadow 0.2s !important;
    flex: 1 !important;
    min-height: 0 !important;
}

.gradio-container textarea:focus,
.gradio-container input[type=text]:focus {
    border-color: #4facfe !important;
    outline: none !important;
    box-shadow: 0 0 0 3px rgba(79, 172, 254, 0.1) !important;
}

.gradio-container textarea::placeholder,
.gradio-container input[type=text]::placeholder {
    color: #374151 !important;
    font-size: 0.8rem !important;
}

/* ═════════════════════════════════════════════════════════════ */
/* LABELS */
/* ═════════════════════════════════════════════════════════════ */

.gradio-container label {
    display: flex !important;
    flex-direction: column !important;
    flex: 1 !important;
    min-height: 0 !important;
    gap: 6px !important;
    margin: 0 !important;
    padding: 0 !important;
}

.gradio-container label span {
    color: #6b7280 !important;
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.5px !important;
    text-transform: uppercase !important;
}

/* ═════════════════════════════════════════════════════════════ */
/* BUTTONS - ROW LAYOUT */
/* ═════════════════════════════════════════════════════════════ */

.button-row {
    display: flex !important;
    flex-direction: row !important;
    gap: 8px !important;
    flex-shrink: 0 !important;
    width: 100% !important;
    align-items: center !important;
}

.gradio-container button.primary,
.gradio-container button.primary-btn {
    background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%) !important;
    border: none !important;
    border-radius: 6px !important;
    color: #fff !important;
    font-family: inherit !important;
    font-weight: 600 !important;
    font-size: 0.78rem !important;
    padding: 8px 16px !important;
    cursor: pointer !important;
    transition: opacity 0.2s, transform 0.15s !important;
    box-shadow: 0 2px 8px rgba(79, 172, 254, 0.25) !important;
    white-space: nowrap !important;
    flex: 1 !important;
    height: 36px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
}

.gradio-container button.primary:hover,
.gradio-container button.primary-btn:hover {
    opacity: 0.9 !important;
    transform: translateY(-1px) !important;
}

.gradio-container button.secondary {
    background: #13192b !important;
    border: 1px solid rgba(79, 172, 254, 0.15) !important;
    border-radius: 6px !important;
    color: #9ca3af !important;
    font-family: inherit !important;
    font-weight: 500 !important;
    font-size: 0.78rem !important;
    padding: 8px 14px !important;
    cursor: pointer !important;
    transition: all 0.2s !important;
    white-space: nowrap !important;
    flex: 1 !important;
    height: 36px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
}

.gradio-container button.secondary:hover {
    border-color: rgba(79, 172, 254, 0.3) !important;
    color: #e5e7eb !important;
    background: rgba(79, 172, 254, 0.05) !important;
}

/* ═════════════════════════════════════════════════════════════ */
/* OUTPUT / MARKDOWN */
/* ═════════════════════════════════════════════════════════════ */

.gradio-container .gr-markdown,
.gradio-container .prose {
    background: #13192b !important;
    border: 1px solid rgba(79, 172, 254, 0.12) !important;
    border-radius: 6px !important;
    padding: 12px 14px !important;
    color: #cbd5e1 !important;
    font-family: inherit !important;
    font-size: 0.83rem !important;
    line-height: 1.6 !important;
    flex: 1 !important;
    overflow-y: auto !important;
    overflow-x: hidden !important;
    white-space: pre-wrap !important;
    word-break: break-word !important;
    min-height: 0 !important;
    width: 100% !important;
}

.gradio-container .gr-markdown::-webkit-scrollbar {
    width: 4px;
}

.gradio-container .gr-markdown::-webkit-scrollbar-track {
    background: transparent;
}

.gradio-container .gr-markdown::-webkit-scrollbar-thumb {
    background: rgba(79, 172, 254, 0.2);
    border-radius: 3px;
}

.gradio-container .gr-markdown::-webkit-scrollbar-thumb:hover {
    background: rgba(79, 172, 254, 0.35);
}

/* ═════════════════════════════════════════════════════════════ */
/* BLOCK & FORM CLEANUP */
/* ═════════════════════════════════════════════════════════════ */

.gradio-container .block {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 !important;
}

.gradio-container .column {
    gap: 10px !important;
    margin: 0 !important;
    padding: 0 !important;
}

.gradio-container .form {
    gap: 10px !important;
    flex: 1 !important;
    display: flex !important;
    flex-direction: column !important;
    min-height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
}

.gradio-container .row {
    gap: 8px !important;
    margin: 0 !important;
    padding: 0 !important;
    align-items: stretch !important;
    width: 100% !important;
}

.gradio-container .form > .row {
    flex-shrink: 0 !important;
    height: auto !important;
}

.gradio-container .textbox {
    display: flex !important;
    flex-direction: column !important;
    flex: 1 !important;
    min-height: 0 !important;
    gap: 6px !important;
    margin: 0 !important;
    padding: 0 !important;
}
"""

with gr.Blocks(css=CSS, title="AI Assistant", theme=gr.themes.Base()) as demo:
    
    gr.HTML("""<div id="app-header">
        <div id="hdr-icon">🤖</div>
        <div id="hdr-title">AI <span>Assistant</span></div>
    </div>""")

    with gr.Tabs():
        
        # ──── SENTIMENT ────
        with gr.Tab("😊 Sentiment"):
            with gr.Column(elem_classes="tabitem"):
                gr.HTML("""<div class="tool-label">
                    <span class="tool-label-icon">😊</span>
                    <span class="tool-label-name">Sentiment Analysis</span>
                    <span class="tool-label-desc">— detect positive/negative tone</span>
                </div>""")
                
                with gr.Group(elem_classes="tab-content"):
                    with gr.Row(elem_classes="content-row"):
                        with gr.Column(elem_classes="input-col"):
                            s_in = gr.Textbox(lines=8, placeholder="Type any text to analyze...", label="Input Text", show_label=True)
                            with gr.Row(elem_classes="button-row"):
                                s_clr = gr.Button("Clear", variant="secondary")
                                s_btn = gr.Button("Analyze", variant="primary")
                        with gr.Column(elem_classes="output-col"):
                            s_out = gr.Markdown(value="_Results appear here_", label="Result")
                
                s_btn.click(sentiment, s_in, s_out)
                s_clr.click(lambda: ("", "_Results appear here_"), outputs=[s_in, s_out])

        # ──── SUMMARIZE ────
        with gr.Tab("📝 Summarize"):
            with gr.Column(elem_classes="tabitem"):
                gr.HTML("""<div class="tool-label">
                    <span class="tool-label-icon">📝</span>
                    <span class="tool-label-name">Text Summarization</span>
                    <span class="tool-label-desc">— compress long content into key points</span>
                </div>""")
                
                with gr.Group(elem_classes="tab-content"):
                    with gr.Row(elem_classes="content-row"):
                        with gr.Column(elem_classes="input-col"):
                            sm_in = gr.Textbox(lines=8, placeholder="Paste text (30+ words)...", label="Long Text", show_label=True)
                            with gr.Row(elem_classes="button-row"):
                                sm_clr = gr.Button("Clear", variant="secondary")
                                sm_btn = gr.Button("Summarize", variant="primary")
                        with gr.Column(elem_classes="output-col"):
                            sm_out = gr.Markdown(value="_Results appear here_", label="Summary")
                
                sm_btn.click(summarize, sm_in, sm_out)
                sm_clr.click(lambda: ("", "_Results appear here_"), outputs=[sm_in, sm_out])

        # ──── Q&A ────
        with gr.Tab("💡 Q&A"):
            with gr.Column(elem_classes="tabitem"):
                gr.HTML("""<div class="tool-label">
                    <span class="tool-label-icon">💡</span>
                    <span class="tool-label-name">Question Answering</span>
                    <span class="tool-label-desc">— extract answers from context</span>
                </div>""")
                
                with gr.Group(elem_classes="tab-content"):
                    with gr.Row(elem_classes="content-row"):
                        with gr.Column(elem_classes="input-col"):
                            qa_ctx = gr.Textbox(lines=4, placeholder="Context paragraph...", label="Context", show_label=True)
                            qa_q = gr.Textbox(lines=2, placeholder="Your question...", label="Question", show_label=True)
                            with gr.Row(elem_classes="button-row"):
                                qa_clr = gr.Button("Clear", variant="secondary")
                                qa_btn = gr.Button("Find Answer", variant="primary")
                        with gr.Column(elem_classes="output-col"):
                            qa_out = gr.Markdown(value="_Results appear here_", label="Answer")
                
                qa_btn.click(answer_q, [qa_ctx, qa_q], qa_out)
                qa_clr.click(lambda: ("", "", "_Results appear here_"), outputs=[qa_ctx, qa_q, qa_out])

        # ──── TRANSLATE ────
        with gr.Tab("🌐 Translate"):
            with gr.Column(elem_classes="tabitem"):
                gr.HTML("""<div class="tool-label">
                    <span class="tool-label-icon">🌐</span>
                    <span class="tool-label-name">Translation</span>
                    <span class="tool-label-desc">— English to French</span>
                </div>""")
                
                with gr.Group(elem_classes="tab-content"):
                    with gr.Row(elem_classes="content-row"):
                        with gr.Column(elem_classes="input-col"):
                            t_in = gr.Textbox(lines=8, placeholder="English text...", label="English", show_label=True)
                            with gr.Row(elem_classes="button-row"):
                                t_clr = gr.Button("Clear", variant="secondary")
                                t_btn = gr.Button("Translate", variant="primary")
                        with gr.Column(elem_classes="output-col"):
                            t_out = gr.Markdown(value="_Results appear here_", label="French")
                
                t_btn.click(translate, t_in, t_out)
                t_clr.click(lambda: ("", "_Results appear here_"), outputs=[t_in, t_out])

        # ──── EMOTION ────
        with gr.Tab("🎭 Emotion"):
            with gr.Column(elem_classes="tabitem"):
                gr.HTML("""<div class="tool-label">
                    <span class="tool-label-icon">🎭</span>
                    <span class="tool-label-name">Emotion Detection</span>
                    <span class="tool-label-desc">— 7 emotion classes with confidence</span>
                </div>""")
                
                with gr.Group(elem_classes="tab-content"):
                    with gr.Row(elem_classes="content-row"):
                        with gr.Column(elem_classes="input-col"):
                            e_in = gr.Textbox(lines=8, placeholder="Emotional text...", label="Your Text", show_label=True)
                            with gr.Row(elem_classes="button-row"):
                                e_clr = gr.Button("Clear", variant="secondary")
                                e_btn = gr.Button("Detect", variant="primary")
                        with gr.Column(elem_classes="output-col"):
                            e_out = gr.Markdown(value="_Results appear here_", label="Breakdown")
                
                e_btn.click(emotion, e_in, e_out)
                e_clr.click(lambda: ("", "_Results appear here_"), outputs=[e_in, e_out])

demo.launch()
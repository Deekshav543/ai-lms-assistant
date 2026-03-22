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
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

/* ── RESET & LOCK VIEWPORT ─────────────────────── */
html, body {
    height: 100vh !important;
    max-height: 100vh !important;
    overflow: hidden !important;
    margin: 0 !important;
    padding: 0 !important;
    font-family: 'Inter', sans-serif !important;
    background: #0b0b12 !important;
}

/* ── GRADIO ROOT ────────────────────────────────── */
.gradio-container {
    height: 100vh !important;
    max-height: 100vh !important;
    overflow: hidden !important;
    padding: 0 !important;
    margin: 0 !important;
    max-width: 100% !important;
    background: #0b0b12 !important;
    font-family: 'Inter', sans-serif !important;
    display: flex !important;
    flex-direction: column !important;
}

/* Kill every Gradio default decoration */
.gradio-container > .main,
.gradio-container > .main > .wrap {
    padding: 0 !important;
    gap: 0 !important;
    height: 100% !important;
}

/* Hide Gradio footer */
footer, .footer, .footer-wrap,
footer.svelte-1ax1toq,
.svelte-1ax1toq.footer { display: none !important; }

/* ── OUTER WRAPPER ──────────────────────────────── */
#app-root {
    display: flex;
    flex-direction: column;
    height: 100vh;
    width: 100%;
    overflow: hidden;
    background: #0b0b12;
}

/* ── HEADER ─────────────────────────────────────── */
#app-header {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 8px 20px;
    background: #0f0f1a;
    border-bottom: 1px solid rgba(99,102,241,.15);
    flex-shrink: 0;
    height: 48px;
}
#hdr-icon {
    width: 28px; height: 28px;
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    border-radius: 7px;
    display: flex; align-items: center; justify-content: center;
    font-size: .9rem;
    box-shadow: 0 2px 10px rgba(99,102,241,.4);
    flex-shrink: 0;
}
#hdr-title {
    font-size: .95rem;
    font-weight: 700;
    color: #fff;
    letter-spacing: -.3px;
}
#hdr-title span {
    background: linear-gradient(90deg,#818cf8,#c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
#hdr-dot { color: #374151; font-size: .75rem; }
#hdr-sub { font-size: .72rem; color: #4b5563; font-weight: 400; }

/* ── TAB NAV ─────────────────────────────────────── */
.tab-nav {
    display: flex !important;
    gap: 2px !important;
    padding: 5px 20px !important;
    background: #0f0f1a !important;
    border-bottom: 1px solid rgba(255,255,255,.05) !important;
    border-radius: 0 !important;
    border-top: none !important;
    margin: 0 !important;
    flex-shrink: 0 !important;
    height: 40px !important;
    align-items: center !important;
}
.tab-nav button {
    border-radius: 6px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 500 !important;
    font-size: .75rem !important;
    color: #6b7280 !important;
    padding: 5px 13px !important;
    border: none !important;
    background: transparent !important;
    transition: all .15s !important;
    cursor: pointer !important;
    white-space: nowrap !important;
    height: 28px !important;
}
.tab-nav button:hover {
    color: #d1d5db !important;
    background: rgba(255,255,255,.05) !important;
}
.tab-nav button.selected {
    background: linear-gradient(135deg,#6366f1,#8b5cf6) !important;
    color: #fff !important;
    box-shadow: 0 2px 8px rgba(99,102,241,.3) !important;
}

/* ── TAB CONTENT ─────────────────────────────────── */
.tabs, .tabitem, .tab-content {
    flex: 1 !important;
    overflow: hidden !important;
    display: flex !important;
    flex-direction: column !important;
    min-height: 0 !important;
}
.tabitem {
    padding: 14px 20px 10px !important;
    gap: 10px !important;
}

/* ── TOOL LABEL BAR ──────────────────────────────── */
.tlabel {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-shrink: 0;
    margin-bottom: 2px;
}
.tlabel-icon { font-size: 1rem; }
.tlabel-name { font-size: .85rem; font-weight: 600; color: #a5b4fc; }
.tlabel-desc { font-size: .72rem; color: #4b5563; margin-left: 2px; }

/* ── SIDE-BY-SIDE ROW ────────────────────────────── */
.split-row {
    display: flex !important;
    gap: 14px !important;
    flex: 1 !important;
    min-height: 0 !important;
    overflow: hidden !important;
}
.split-col {
    display: flex !important;
    flex-direction: column !important;
    flex: 1 !important;
    gap: 6px !important;
    min-height: 0 !important;
    min-width: 0 !important;
}

/* ── INPUTS ──────────────────────────────────────── */
.gradio-container textarea,
.gradio-container input[type=text] {
    background: #13131f !important;
    border: 1px solid rgba(255,255,255,.07) !important;
    border-radius: 8px !important;
    color: #e2e8f0 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: .84rem !important;
    padding: 10px 12px !important;
    line-height: 1.55 !important;
    resize: none !important;
    width: 100% !important;
    flex: 1 !important;
    min-height: 0 !important;
    transition: border-color .15s, box-shadow .15s !important;
}
.gradio-container textarea:focus,
.gradio-container input[type=text]:focus {
    border-color: #6366f1 !important;
    outline: none !important;
    box-shadow: 0 0 0 2px rgba(99,102,241,.12) !important;
}
.gradio-container textarea::placeholder,
.gradio-container input[type=text]::placeholder {
    color: #2d3748 !important;
    font-size: .81rem !important;
}

/* ── LABELS ──────────────────────────────────────── */
.gradio-container label span {
    color: #4b5563 !important;
    font-size: .63rem !important;
    font-weight: 600 !important;
    letter-spacing: .8px !important;
    text-transform: uppercase !important;
}

/* ── BUTTONS ─────────────────────────────────────── */
.gradio-container button.primary {
    background: linear-gradient(135deg,#6366f1,#8b5cf6) !important;
    border: none !important;
    border-radius: 7px !important;
    color: #fff !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: .79rem !important;
    padding: 7px 18px !important;
    cursor: pointer !important;
    transition: opacity .15s, transform .1s !important;
    box-shadow: 0 2px 10px rgba(99,102,241,.25) !important;
    white-space: nowrap !important;
    flex-shrink: 0 !important;
}
.gradio-container button.primary:hover {
    opacity: .88 !important;
    transform: translateY(-1px) !important;
}
.gradio-container button.secondary {
    background: #13131f !important;
    border: 1px solid rgba(255,255,255,.08) !important;
    border-radius: 7px !important;
    color: #6b7280 !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 500 !important;
    font-size: .79rem !important;
    padding: 7px 14px !important;
    cursor: pointer !important;
    transition: all .15s !important;
    white-space: nowrap !important;
    flex-shrink: 0 !important;
}
.gradio-container button.secondary:hover {
    border-color: rgba(255,255,255,.16) !important;
    color: #d1d5db !important;
}

/* ── OUTPUT ──────────────────────────────────────── */
.gradio-container .gr-markdown,
.gradio-container .prose {
    background: #13131f !important;
    border: 1px solid rgba(255,255,255,.06) !important;
    border-radius: 8px !important;
    padding: 10px 14px !important;
    color: #cbd5e1 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: .84rem !important;
    line-height: 1.65 !important;
    flex: 1 !important;
    overflow-y: auto !important;
    white-space: pre-wrap !important;
    word-break: break-word !important;
    min-height: 0 !important;
}
.gradio-container .gr-markdown::-webkit-scrollbar { width: 3px; }
.gradio-container .gr-markdown::-webkit-scrollbar-thumb { background: rgba(99,102,241,.3); border-radius: 3px; }

/* ── NUKE EXTRA BLOCKS ───────────────────────────── */
.gradio-container .block {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 !important;
}
.gradio-container .form { gap: 6px !important; }
.gradio-container .row { gap: 14px !important; align-items: stretch !important; }
"""

def tab_content(icon, name, desc):
    return f"""<div class="tlabel">
        <span class="tlabel-icon">{icon}</span>
        <span class="tlabel-name">{name}</span>
        <span class="tlabel-desc">— {desc}</span>
    </div>"""

EMPTY = "_Result will appear here…_"

with gr.Blocks(css=CSS, title="AI Assistant", theme=gr.themes.Base()) as demo:

    gr.HTML("""<div id="app-root">
    <div id="app-header">
        <div id="hdr-icon">🤖</div>
        <div id="hdr-title">AI <span>Assistant</span></div>
        <span id="hdr-dot">•</span>
        <span id="hdr-sub">All-in-one AI tools</span>
    </div>""")

    with gr.Tabs():

        # ── Sentiment ──────────────────────────────────────────────────────
        with gr.Tab("😊 Sentiment"):
            with gr.Column(elem_classes="tabitem"):
                gr.HTML(tab_content("😊","Sentiment Analysis","positive or negative tone detection"))
                with gr.Row(elem_classes="split-row"):
                    with gr.Column(elem_classes="split-col"):
                        s_in = gr.Textbox(lines=6, placeholder="Type any sentence, review, or feedback…", label="Input Text", show_label=True)
                        with gr.Row():
                            s_clr = gr.Button("✕ Clear", variant="secondary", size="sm")
                            s_btn = gr.Button("Analyze →", variant="primary", size="sm")
                    with gr.Column(elem_classes="split-col"):
                        s_out = gr.Markdown(value=EMPTY, label="Result")
                s_btn.click(sentiment, s_in, s_out)
                s_clr.click(lambda: ("", EMPTY), outputs=[s_in, s_out])

        # ── Summarize ──────────────────────────────────────────────────────
        with gr.Tab("📝 Summarize"):
            with gr.Column(elem_classes="tabitem"):
                gr.HTML(tab_content("📝","Text Summarization","compress long text into key points"))
                with gr.Row(elem_classes="split-row"):
                    with gr.Column(elem_classes="split-col"):
                        sm_in = gr.Textbox(lines=6, placeholder="Paste a long article or paragraph (30+ words)…", label="Long Text", show_label=True)
                        with gr.Row():
                            sm_clr = gr.Button("✕ Clear", variant="secondary", size="sm")
                            sm_btn = gr.Button("Summarize →", variant="primary", size="sm")
                    with gr.Column(elem_classes="split-col"):
                        sm_out = gr.Markdown(value=EMPTY, label="Summary")
                sm_btn.click(summarize, sm_in, sm_out)
                sm_clr.click(lambda: ("", EMPTY), outputs=[sm_in, sm_out])

        # ── Q&A ────────────────────────────────────────────────────────────
        with gr.Tab("💡 Q&A"):
            with gr.Column(elem_classes="tabitem"):
                gr.HTML(tab_content("💡","Question Answering","extract answers from a paragraph"))
                with gr.Row(elem_classes="split-row"):
                    with gr.Column(elem_classes="split-col"):
                        qa_ctx = gr.Textbox(lines=4, placeholder="Paste the context paragraph here…", label="Context", show_label=True)
                        qa_q   = gr.Textbox(lines=2, placeholder="Ask your question about the text above…", label="Question", show_label=True)
                        with gr.Row():
                            qa_clr = gr.Button("✕ Clear", variant="secondary", size="sm")
                            qa_btn = gr.Button("Find Answer →", variant="primary", size="sm")
                    with gr.Column(elem_classes="split-col"):
                        qa_out = gr.Markdown(value=EMPTY, label="Answer")
                qa_btn.click(answer_q, [qa_ctx, qa_q], qa_out)
                qa_clr.click(lambda: ("","",EMPTY), outputs=[qa_ctx, qa_q, qa_out])

        # ── Translate ──────────────────────────────────────────────────────
        with gr.Tab("🌐 Translate"):
            with gr.Column(elem_classes="tabitem"):
                gr.HTML(tab_content("🌐","English → French","neural machine translation"))
                with gr.Row(elem_classes="split-row"):
                    with gr.Column(elem_classes="split-col"):
                        t_in = gr.Textbox(lines=6, placeholder="Type your English text here…", label="English Text", show_label=True)
                        with gr.Row():
                            t_clr = gr.Button("✕ Clear", variant="secondary", size="sm")
                            t_btn = gr.Button("Translate →", variant="primary", size="sm")
                    with gr.Column(elem_classes="split-col"):
                        t_out = gr.Markdown(value=EMPTY, label="French Translation")
                t_btn.click(translate, t_in, t_out)
                t_clr.click(lambda: ("", EMPTY), outputs=[t_in, t_out])

        # ── Emotions ───────────────────────────────────────────────────────
        with gr.Tab("🎭 Emotions"):
            with gr.Column(elem_classes="tabitem"):
                gr.HTML(tab_content("🎭","Emotion Detection","joy · sadness · anger · fear · surprise · disgust · neutral"))
                with gr.Row(elem_classes="split-row"):
                    with gr.Column(elem_classes="split-col"):
                        e_in = gr.Textbox(lines=6, placeholder="Write any expressive or emotional sentence…", label="Your Text", show_label=True)
                        with gr.Row():
                            e_clr = gr.Button("✕ Clear", variant="secondary", size="sm")
                            e_btn = gr.Button("Detect →", variant="primary", size="sm")
                    with gr.Column(elem_classes="split-col"):
                        e_out = gr.Markdown(value=EMPTY, label="Emotion Breakdown")
                e_btn.click(emotion, e_in, e_out)
                e_clr.click(lambda: ("", EMPTY), outputs=[e_in, e_out])

    gr.HTML("</div>")  # close app-root

demo.launch()
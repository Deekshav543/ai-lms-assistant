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
    return f"{icon} **{r['label']}**  —  Confidence: **{round(r['score']*100,2)}%**"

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
    return ans if ans else "❓ No answer found."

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
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
html{overflow:hidden!important;height:100%!important}
body{
    overflow:hidden!important;height:100%!important;
    font-family:'Inter',sans-serif!important;
    background:#08080f!important;
}
.gradio-container{
    background:#08080f!important;min-height:0!important;
    height:100vh!important;overflow:hidden!important;
    max-width:100%!important;padding:0!important;
    font-family:'Inter',sans-serif!important;
    display:flex!important;flex-direction:column!important;
}
footer,.footer-wrap,footer.svelte-1ax1toq{display:none!important}
.contain{display:flex!important;flex-direction:column!important;height:100vh!important;overflow:hidden!important}

/* ── HEADER ── */
.hdr{
    display:flex;align-items:center;gap:10px;
    padding:10px 24px;
    background:rgba(99,102,241,.07);
    border-bottom:1px solid rgba(255,255,255,.06);
    flex-shrink:0;
}
.hdr-icon{
    width:32px;height:32px;border-radius:8px;
    background:linear-gradient(135deg,#6366f1,#8b5cf6);
    display:flex;align-items:center;justify-content:center;
    font-size:1rem;flex-shrink:0;
    box-shadow:0 4px 12px rgba(99,102,241,.4);
}
.hdr-text{display:flex;flex-direction:column;gap:1px}
.hdr-title{font-size:1.05rem;font-weight:700;color:#fff;letter-spacing:-.3px;line-height:1}
.hdr-title span{background:linear-gradient(90deg,#818cf8,#c084fc);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text}
.hdr-sub{font-size:.68rem;color:#4b5563;font-weight:400}

/* ── TABS ── */
.tab-nav{
    display:flex!important;gap:3px!important;
    background:rgba(0,0,0,.35)!important;
    border:none!important;border-radius:0!important;
    border-bottom:1px solid rgba(255,255,255,.05)!important;
    padding:6px 20px!important;margin:0!important;
    flex-shrink:0!important;
}
.tab-nav button{
    border-radius:8px!important;font-family:'Inter',sans-serif!important;
    font-weight:500!important;font-size:.76rem!important;
    color:#6b7280!important;padding:6px 14px!important;
    border:none!important;background:transparent!important;
    transition:all .18s!important;cursor:pointer!important;
    white-space:nowrap!important;
}
.tab-nav button:hover{color:#d1d5db!important;background:rgba(255,255,255,.05)!important}
.tab-nav button.selected{
    background:linear-gradient(135deg,#6366f1,#8b5cf6)!important;
    color:#fff!important;box-shadow:0 3px 10px rgba(99,102,241,.35)!important;
}

/* ── TAB PANELS ── */
.tabitem{
    padding:16px 20px 12px!important;
    flex:1!important;overflow:hidden!important;
    display:flex!important;flex-direction:column!important;
}
.tabs{flex:1!important;overflow:hidden!important;display:flex!important;flex-direction:column!important}
.tab-content{flex:1!important;overflow:hidden!important;display:flex!important;flex-direction:column!important}

/* ── TOOL BANNER ── */
.tbanner{
    display:flex;align-items:center;gap:10px;
    background:rgba(99,102,241,.07);border:1px solid rgba(99,102,241,.14);
    border-radius:10px;padding:10px 14px;margin-bottom:12px;flex-shrink:0;
}
.tb-icon{font-size:1.1rem;line-height:1}
.tb-name{font-size:.85rem;font-weight:600;color:#c7d2fe}
.tb-desc{font-size:.72rem;color:#6b7280}

/* ── INPUTS ── */
.gradio-container textarea,
.gradio-container input[type=text]{
    background:rgba(255,255,255,.04)!important;
    border:1px solid rgba(255,255,255,.08)!important;
    border-radius:8px!important;color:#f1f5f9!important;
    font-family:'Inter',sans-serif!important;font-size:.85rem!important;
    padding:10px 12px!important;line-height:1.5!important;
    transition:border-color .18s,box-shadow .18s!important;
    resize:none!important;width:100%!important;
}
.gradio-container textarea:focus,
.gradio-container input[type=text]:focus{
    border-color:#6366f1!important;outline:none!important;
    box-shadow:0 0 0 2px rgba(99,102,241,.12)!important;
    background:rgba(255,255,255,.06)!important;
}
.gradio-container textarea::placeholder,
.gradio-container input[type=text]::placeholder{color:#374151!important;font-size:.82rem!important}

/* ── LABELS ── */
.gradio-container label span{
    color:#6b7280!important;font-size:.65rem!important;
    font-weight:600!important;letter-spacing:.8px!important;
    text-transform:uppercase!important;margin-bottom:4px!important;
}

/* ── BUTTONS ── */
.gradio-container button.primary{
    background:linear-gradient(135deg,#6366f1,#8b5cf6)!important;
    border:none!important;border-radius:8px!important;color:#fff!important;
    font-family:'Inter',sans-serif!important;font-weight:600!important;
    font-size:.82rem!important;padding:9px 20px!important;cursor:pointer!important;
    transition:opacity .18s,transform .12s,box-shadow .18s!important;
    box-shadow:0 3px 12px rgba(99,102,241,.3)!important;
    white-space:nowrap!important;
}
.gradio-container button.primary:hover{
    opacity:.88!important;transform:translateY(-1px)!important;
    box-shadow:0 5px 16px rgba(99,102,241,.42)!important;
}
.gradio-container button.secondary{
    background:rgba(255,255,255,.04)!important;
    border:1px solid rgba(255,255,255,.09)!important;
    border-radius:8px!important;color:#6b7280!important;
    font-family:'Inter',sans-serif!important;font-weight:500!important;
    font-size:.82rem!important;padding:9px 16px!important;
    cursor:pointer!important;transition:all .18s!important;white-space:nowrap!important;
}
.gradio-container button.secondary:hover{
    border-color:rgba(255,255,255,.18)!important;color:#d1d5db!important;
}

/* ── OUTPUT ── */
.gradio-container .gr-markdown,
.gradio-container .prose{
    background:rgba(0,0,0,.25)!important;
    border:1px solid rgba(255,255,255,.06)!important;
    border-radius:8px!important;padding:12px 14px!important;
    color:#e2e8f0!important;font-family:'Inter',sans-serif!important;
    font-size:.85rem!important;line-height:1.65!important;
    overflow-y:auto!important;white-space:pre-wrap!important;
    word-break:break-word!important;
}
.gradio-container .gr-markdown::-webkit-scrollbar{width:3px}
.gradio-container .gr-markdown::-webkit-scrollbar-thumb{background:rgba(99,102,241,.3);border-radius:3px}

/* ── LAYOUT HELPERS ── */
.gradio-container .gap-1{gap:8px!important}
.gradio-container .block{padding:0!important;margin:0!important;border:none!important;background:transparent!important;box-shadow:none!important}
.gradio-container .form{gap:8px!important}
.gradio-container .row{gap:12px!important;align-items:flex-start!important}
.side-col{display:flex!important;flex-direction:column!important;gap:8px!important;min-width:0!important}
.btn-row{display:flex!important;gap:6px!important;margin-top:6px!important}
"""

with gr.Blocks(css=CSS, title="AI Assistant", theme=gr.themes.Base()) as demo:
    with gr.Column(elem_classes="contain"):

        # ── Compact Header
        gr.HTML("""
        <div class="hdr">
            <div class="hdr-icon">🤖</div>
            <div class="hdr-text">
                <div class="hdr-title">AI <span>Assistant</span></div>
                <div class="hdr-sub">All-in-one AI tools — powered by Hugging Face</div>
            </div>
        </div>
        """)

        with gr.Tabs(elem_classes="tabs"):

            # ── 1. Sentiment ───────────────────────────────────────────────
            with gr.Tab("😊 Sentiment"):
                with gr.Column(elem_classes="tabitem"):
                    gr.HTML("""<div class="tbanner">
                        <span class="tb-icon">😊</span>
                        <div><div class="tb-name">Sentiment Analysis</div>
                        <div class="tb-desc">Detect positive or negative tone with confidence score</div></div>
                    </div>""")
                    with gr.Row(elem_classes="row"):
                        with gr.Column(elem_classes="side-col"):
                            s_in = gr.Textbox(lines=5, placeholder="Type any sentence, review, or comment…", label="Input Text", show_label=True)
                            with gr.Row(elem_classes="btn-row"):
                                s_clr = gr.Button("✕ Clear", variant="secondary", size="sm")
                                s_btn = gr.Button("Analyze →", variant="primary", size="sm")
                        with gr.Column(elem_classes="side-col"):
                            s_out = gr.Markdown(label="Result", value="*Result will appear here…*")
                    s_btn.click(sentiment, s_in, s_out)
                    s_clr.click(lambda: ("", "*Result will appear here…*"), outputs=[s_in, s_out])

            # ── 2. Summarize ───────────────────────────────────────────────
            with gr.Tab("📝 Summarize"):
                with gr.Column(elem_classes="tabitem"):
                    gr.HTML("""<div class="tbanner">
                        <span class="tb-icon">📝</span>
                        <div><div class="tb-name">Text Summarization</div>
                        <div class="tb-desc">Compress long text into a concise summary (30+ words needed)</div></div>
                    </div>""")
                    with gr.Row(elem_classes="row"):
                        with gr.Column(elem_classes="side-col"):
                            sm_in = gr.Textbox(lines=5, placeholder="Paste a long article or paragraph here…", label="Long Text", show_label=True)
                            with gr.Row(elem_classes="btn-row"):
                                sm_clr = gr.Button("✕ Clear", variant="secondary", size="sm")
                                sm_btn = gr.Button("Summarize →", variant="primary", size="sm")
                        with gr.Column(elem_classes="side-col"):
                            sm_out = gr.Markdown(label="Summary", value="*Summary will appear here…*")
                    sm_btn.click(summarize, sm_in, sm_out)
                    sm_clr.click(lambda: ("", "*Summary will appear here…*"), outputs=[sm_in, sm_out])

            # ── 3. Q&A ─────────────────────────────────────────────────────
            with gr.Tab("💡 Q&A"):
                with gr.Column(elem_classes="tabitem"):
                    gr.HTML("""<div class="tbanner">
                        <span class="tb-icon">💡</span>
                        <div><div class="tb-name">Question Answering</div>
                        <div class="tb-desc">Paste a paragraph as context, then ask a question about it</div></div>
                    </div>""")
                    with gr.Row(elem_classes="row"):
                        with gr.Column(elem_classes="side-col"):
                            qa_ctx = gr.Textbox(lines=3, placeholder="Paste context paragraph here…", label="Context", show_label=True)
                            qa_q   = gr.Textbox(lines=2, placeholder="Ask your question…", label="Question", show_label=True)
                            with gr.Row(elem_classes="btn-row"):
                                qa_clr = gr.Button("✕ Clear", variant="secondary", size="sm")
                                qa_btn = gr.Button("Find Answer →", variant="primary", size="sm")
                        with gr.Column(elem_classes="side-col"):
                            qa_out = gr.Markdown(label="Answer", value="*Answer will appear here…*")
                    qa_btn.click(answer_q, [qa_ctx, qa_q], qa_out)
                    qa_clr.click(lambda: ("","","*Answer will appear here…*"), outputs=[qa_ctx, qa_q, qa_out])

            # ── 4. Translate ────────────────────────────────────────────────
            with gr.Tab("🌐 Translate"):
                with gr.Column(elem_classes="tabitem"):
                    gr.HTML("""<div class="tbanner">
                        <span class="tb-icon">🌐</span>
                        <div><div class="tb-name">English → French Translation</div>
                        <div class="tb-desc">Neural machine translation using Helsinki-NLP MarianMT</div></div>
                    </div>""")
                    with gr.Row(elem_classes="row"):
                        with gr.Column(elem_classes="side-col"):
                            t_in = gr.Textbox(lines=5, placeholder="Type your English text here…", label="English Text", show_label=True)
                            with gr.Row(elem_classes="btn-row"):
                                t_clr = gr.Button("✕ Clear", variant="secondary", size="sm")
                                t_btn = gr.Button("Translate →", variant="primary", size="sm")
                        with gr.Column(elem_classes="side-col"):
                            t_out = gr.Markdown(label="French Translation", value="*Translation will appear here…*")
                    t_btn.click(translate, t_in, t_out)
                    t_clr.click(lambda: ("","*Translation will appear here…*"), outputs=[t_in, t_out])

            # ── 5. Emotion ──────────────────────────────────────────────────
            with gr.Tab("🎭 Emotions"):
                with gr.Column(elem_classes="tabitem"):
                    gr.HTML("""<div class="tbanner">
                        <span class="tb-icon">🎭</span>
                        <div><div class="tb-name">Emotion Detection</div>
                        <div class="tb-desc">Identify 7 emotions: joy, sadness, anger, fear, surprise, disgust, neutral</div></div>
                    </div>""")
                    with gr.Row(elem_classes="row"):
                        with gr.Column(elem_classes="side-col"):
                            e_in = gr.Textbox(lines=5, placeholder="Write any expressive sentence…", label="Your Text", show_label=True)
                            with gr.Row(elem_classes="btn-row"):
                                e_clr = gr.Button("✕ Clear", variant="secondary", size="sm")
                                e_btn = gr.Button("Detect →", variant="primary", size="sm")
                        with gr.Column(elem_classes="side-col"):
                            e_out = gr.Markdown(label="Emotions", value="*Emotion breakdown will appear here…*")
                    e_btn.click(emotion, e_in, e_out)
                    e_clr.click(lambda: ("","*Emotion breakdown will appear here…*"), outputs=[e_in, e_out])

demo.launch()
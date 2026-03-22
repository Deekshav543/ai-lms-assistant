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
        if r.status_code == 503: return None, "⏳ Model warming up — wait 20s and retry."
        if r.status_code == 401: return None, "❌ Invalid HF_TOKEN."
        if not r.ok: return None, f"❌ Error {r.status_code}: {r.text[:200]}"
        return r.json(), None
    except Exception as ex: return None, f"❌ {ex}"

def sentiment(text):
    if not text.strip(): return "⚠️ Please enter some text."
    d, e = call("s", {"inputs": text[:512]})
    if e: return e
    r = d[0][0] if isinstance(d[0], list) else d[0]
    icon = "🟢" if r["label"] == "POSITIVE" else "🔴"
    return f"{icon}  **{r['label']}**\n\n📊 Confidence: **{round(r['score']*100, 2)}%**"

def summarize(text):
    if not text.strip(): return "⚠️ Please enter some text."
    if len(text.split()) < 30: return "⚠️ Enter at least 30 words for summarization."
    d, e = call("z", {"inputs": text, "parameters": {"max_length": 130, "min_length": 30, "do_sample": False}})
    if e: return e
    return f"📝  **Summary**\n\n{d[0]['summary_text']}"

def answer_q(ctx, q):
    if not ctx.strip() or not q.strip(): return "⚠️ Provide both context paragraph and question."
    d, e = call("q", {"inputs": {"question": q, "context": ctx}})
    if e: return e
    ans = d.get("answer", "").strip()
    if not ans: return "❓ No answer found — try rephrasing."
    return f"💡  **Answer**\n\n{ans}\n\n📊 Confidence: **{round(d.get('score',0)*100,2)}%**"

def translate(text):
    if not text.strip(): return "⚠️ Please enter some text."
    d, e = call("t", {"inputs": text[:512]})
    if e: return e
    return f"🇫🇷  **French Translation**\n\n{d[0]['translation_text']}"

def emotion(text):
    if not text.strip(): return "⚠️ Please enter some text."
    d, e = call("e", {"inputs": text[:512]})
    if e: return e
    rows = sorted(d[0] if isinstance(d[0], list) else d, key=lambda x: x["score"], reverse=True)
    em = {"joy":"😄","sadness":"😢","anger":"😠","fear":"😨","surprise":"😲","disgust":"🤢","neutral":"😐"}
    top = rows[0]
    out = f"{em.get(top['label'].lower(),'🎭')}  **{top['label'].upper()}** detected\n\n---\n"
    for r in rows:
        pct = round(r["score"]*100, 1)
        bar = "█" * int(pct/5) + "░" * (20 - int(pct/5))
        out += f"\n{em.get(r['label'].lower(),'🎭')} `{r['label']:<9}` {bar} {pct}%"
    return out

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
html,body{height:100%;font-family:'Inter',sans-serif!important}
body,.gradio-container{
    background:linear-gradient(135deg,#05050f 0%,#0a0a1f 35%,#0d0820 65%,#05050f 100%)!important;
    min-height:100vh!important;font-family:'Inter',sans-serif!important;
}
.gradio-container{max-width:100%!important;padding:0!important}
footer{display:none!important}

/* ─── HEADER ─────────────────────────────── */
.hdr{
    text-align:center;padding:36px 20px 28px;
    background:linear-gradient(180deg,rgba(99,102,241,.08) 0%,transparent 100%);
    border-bottom:1px solid rgba(255,255,255,.05);margin-bottom:0;
}
.hdr-icon{
    display:inline-flex;align-items:center;justify-content:center;
    width:56px;height:56px;border-radius:16px;font-size:1.7rem;margin-bottom:14px;
    background:linear-gradient(135deg,#6366f1,#8b5cf6);
    box-shadow:0 8px 28px rgba(99,102,241,.45);
}
.hdr-title{
    font-size:2.4rem;font-weight:700;letter-spacing:-1px;color:#fff;margin-bottom:6px;
    text-shadow:0 0 40px rgba(129,140,248,.3);
}
.hdr-title span{
    background:linear-gradient(90deg,#818cf8,#c084fc);
    -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;
}
.hdr-sub{font-size:.9rem;color:#6b7280;font-weight:400;letter-spacing:.2px}

/* ─── TAB NAV ─────────────────────────────── */
.tab-nav{
    display:flex!important;gap:4px!important;
    background:rgba(0,0,0,.4)!important;
    border:1px solid rgba(255,255,255,.06)!important;
    border-radius:0!important;padding:8px 24px!important;
    margin:0!important;position:sticky;top:0;z-index:10;
    backdrop-filter:blur(12px);
}
.tab-nav button{
    border-radius:10px!important;font-family:'Inter',sans-serif!important;
    font-weight:500!important;font-size:.82rem!important;
    color:#6b7280!important;padding:9px 16px!important;
    border:none!important;background:transparent!important;
    transition:all .2s ease!important;cursor:pointer!important;
    white-space:nowrap!important;letter-spacing:.1px!important;
}
.tab-nav button:hover{color:#d1d5db!important;background:rgba(255,255,255,.06)!important}
.tab-nav button.selected{
    background:linear-gradient(135deg,#6366f1,#8b5cf6)!important;
    color:#fff!important;box-shadow:0 4px 14px rgba(99,102,241,.4)!important;
}

/* ─── TAB CONTENT ─────────────────────────── */
.tabitem{padding:28px 28px 20px!important;max-height:calc(100vh - 240px)!important;overflow-y:auto!important}
.tabitem::-webkit-scrollbar{width:4px}
.tabitem::-webkit-scrollbar-track{background:transparent}
.tabitem::-webkit-scrollbar-thumb{background:rgba(99,102,241,.4);border-radius:4px}

/* ─── TOOL BANNER ─────────────────────────── */
.tool-banner{
    display:flex;align-items:center;gap:14px;
    background:rgba(99,102,241,.08);border:1px solid rgba(99,102,241,.18);
    border-radius:14px;padding:16px 20px;margin-bottom:22px;
}
.t-icon{font-size:1.6rem;line-height:1}
.t-name{font-size:1rem;font-weight:600;color:#c7d2fe;margin-bottom:3px}
.t-desc{font-size:.8rem;color:#6b7280;line-height:1.5}

/* ─── INPUTS ──────────────────────────────── */
.gradio-container textarea,
.gradio-container input[type=text]{
    background:rgba(255,255,255,.04)!important;
    border:1px solid rgba(255,255,255,.09)!important;
    border-radius:12px!important;color:#f1f5f9!important;
    font-family:'Inter',sans-serif!important;font-size:.93rem!important;
    padding:13px 16px!important;line-height:1.65!important;
    transition:border-color .2s,box-shadow .2s!important;
    resize:vertical!important;width:100%!important;
}
.gradio-container textarea:focus,
.gradio-container input[type=text]:focus{
    border-color:#6366f1!important;outline:none!important;
    box-shadow:0 0 0 3px rgba(99,102,241,.14)!important;
    background:rgba(255,255,255,.06)!important;
}
.gradio-container textarea::placeholder,
.gradio-container input[type=text]::placeholder{color:#374151!important}

/* ─── LABELS ──────────────────────────────── */
.gradio-container label span{
    color:#9ca3af!important;font-size:.7rem!important;
    font-weight:600!important;letter-spacing:1px!important;
    text-transform:uppercase!important;
}

/* ─── BUTTONS ─────────────────────────────── */
.gradio-container button.primary{
    background:linear-gradient(135deg,#6366f1,#8b5cf6)!important;
    border:none!important;border-radius:12px!important;color:#fff!important;
    font-family:'Inter',sans-serif!important;font-weight:600!important;
    font-size:.93rem!important;padding:13px 26px!important;cursor:pointer!important;
    transition:opacity .2s,transform .15s,box-shadow .2s!important;
    box-shadow:0 4px 16px rgba(99,102,241,.35)!important;letter-spacing:.2px!important;
}
.gradio-container button.primary:hover{
    opacity:.9!important;transform:translateY(-1px)!important;
    box-shadow:0 6px 22px rgba(99,102,241,.48)!important;
}
.gradio-container button.primary:active{transform:translateY(0)!important}
.gradio-container button.secondary{
    background:rgba(255,255,255,.05)!important;
    border:1px solid rgba(255,255,255,.1)!important;
    border-radius:12px!important;color:#9ca3af!important;
    font-family:'Inter',sans-serif!important;font-weight:500!important;
    font-size:.93rem!important;padding:13px 20px!important;cursor:pointer!important;
    transition:all .2s!important;
}
.gradio-container button.secondary:hover{
    border-color:rgba(255,255,255,.2)!important;color:#d1d5db!important;
    background:rgba(255,255,255,.08)!important;
}

/* ─── OUTPUT ──────────────────────────────── */
.gradio-container .gr-markdown,
.gradio-container .prose{
    background:rgba(0,0,0,.3)!important;
    border:1px solid rgba(255,255,255,.07)!important;
    border-radius:12px!important;padding:16px 20px!important;
    color:#e2e8f0!important;font-family:'Inter',sans-serif!important;
    font-size:.93rem!important;line-height:1.75!important;
    min-height:90px!important;overflow:visible!important;
    white-space:pre-wrap!important;word-break:break-word!important;
}

/* ─── FOOTER ──────────────────────────────── */
.ftr{
    text-align:center;padding:16px;
    color:#1f2937;font-size:.75rem;letter-spacing:.3px;
    border-top:1px solid rgba(255,255,255,.04);
}
"""

with gr.Blocks(css=CSS, title="AI Assistant", theme=gr.themes.Base()) as demo:

    gr.HTML("""
    <div class="hdr">
        <div class="hdr-icon">🤖</div>
        <div class="hdr-title">AI <span>Assistant</span></div>
        <div class="hdr-sub">All-in-one AI tools — powered by Hugging Face</div>
    </div>
    """)

    with gr.Tabs():

        # ── 1. Sentiment ──────────────────────────────────────────────────
        with gr.Tab("😊  Sentiment"):
            with gr.Column(elem_classes="tabitem"):
                gr.HTML("""<div class="tool-banner">
                    <div class="t-icon">😊</div>
                    <div><div class="t-name">Sentiment Analysis</div>
                    <div class="t-desc">Detect whether your text carries a positive or negative tone.</div></div>
                </div>""")
                s_in = gr.Textbox(lines=4, placeholder="e.g. I really loved this product, it exceeded my expectations!", label="Input Text")
                s_out = gr.Markdown(label="Result")
                with gr.Row():
                    gr.Button("🗑  Clear", variant="secondary").click(lambda: ("",""), outputs=[s_in, s_out])
                    gr.Button("Analyze Sentiment →", variant="primary").click(sentiment, s_in, s_out)

        # ── 2. Summarization ──────────────────────────────────────────────
        with gr.Tab("📝  Summarize"):
            with gr.Column(elem_classes="tabitem"):
                gr.HTML("""<div class="tool-banner">
                    <div class="t-icon">📝</div>
                    <div><div class="t-name">Text Summarization</div>
                    <div class="t-desc">Compress long text into a short, readable summary (min 30 words).</div></div>
                </div>""")
                sm_in = gr.Textbox(lines=6, placeholder="Paste a long article, paragraph, or document here…", label="Long Text")
                sm_out = gr.Markdown(label="Summary")
                with gr.Row():
                    gr.Button("🗑  Clear", variant="secondary").click(lambda: ("",""), outputs=[sm_in, sm_out])
                    gr.Button("Summarize Text →", variant="primary").click(summarize, sm_in, sm_out)

        # ── 3. Q&A ────────────────────────────────────────────────────────
        with gr.Tab("💡  Q&A"):
            with gr.Column(elem_classes="tabitem"):
                gr.HTML("""<div class="tool-banner">
                    <div class="t-icon">💡</div>
                    <div><div class="t-name">Question Answering</div>
                    <div class="t-desc">Paste a paragraph as context, then ask any question about it.</div></div>
                </div>""")
                qa_ctx = gr.Textbox(lines=4, placeholder="Paste the context paragraph here…", label="Context Paragraph")
                qa_q   = gr.Textbox(lines=2, placeholder="Type your question here…", label="Your Question")
                qa_out = gr.Markdown(label="Answer")
                with gr.Row():
                    gr.Button("🗑  Clear", variant="secondary").click(lambda: ("","",""), outputs=[qa_ctx, qa_q, qa_out])
                    gr.Button("Find Answer →", variant="primary").click(answer_q, [qa_ctx, qa_q], qa_out)

        # ── 4. Translate ──────────────────────────────────────────────────
        with gr.Tab("🌐  Translate"):
            with gr.Column(elem_classes="tabitem"):
                gr.HTML("""<div class="tool-banner">
                    <div class="t-icon">🌐</div>
                    <div><div class="t-name">English → French Translation</div>
                    <div class="t-desc">Neural machine translation using Helsinki-NLP MarianMT model.</div></div>
                </div>""")
                t_in = gr.Textbox(lines=4, placeholder="Type your English text here…", label="English Text")
                t_out = gr.Markdown(label="French Translation")
                with gr.Row():
                    gr.Button("🗑  Clear", variant="secondary").click(lambda: ("",""), outputs=[t_in, t_out])
                    gr.Button("Translate →", variant="primary").click(translate, t_in, t_out)

        # ── 5. Emotion ────────────────────────────────────────────────────
        with gr.Tab("🎭  Emotions"):
            with gr.Column(elem_classes="tabitem"):
                gr.HTML("""<div class="tool-banner">
                    <div class="t-icon">🎭</div>
                    <div><div class="t-name">Emotion Detection</div>
                    <div class="t-desc">Identify 7 emotions: joy, sadness, anger, fear, surprise, disgust, neutral.</div></div>
                </div>""")
                e_in = gr.Textbox(lines=4, placeholder="e.g. I can't believe they cancelled the event, I'm so frustrated!", label="Your Text")
                e_out = gr.Markdown(label="Emotion Breakdown")
                with gr.Row():
                    gr.Button("🗑  Clear", variant="secondary").click(lambda: ("",""), outputs=[e_in, e_out])
                    gr.Button("Detect Emotions →", variant="primary").click(emotion, e_in, e_out)

    gr.HTML('<div class="ftr">Built with 🤗 Hugging Face + Gradio &nbsp;·&nbsp; by Deekshav543</div>')

demo.launch()
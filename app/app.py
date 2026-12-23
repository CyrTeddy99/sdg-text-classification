import json, os, re
import numpy as np
import pandas as pd
import joblib
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pypdf import PdfReader
import docx
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------- model
BASE = os.path.dirname(os.path.abspath(__file__))
config = json.load(open(os.path.join(BASE, "app_config.json")))
TEMPERATURE, THRESHOLD = config["temperature"], config["confidence_threshold"]
MAX_PASSAGES = 50

encoder = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cpu")
encoder.max_seq_length = 256
classifier = joblib.load(os.path.join(BASE, "emb_mpnet_lr.joblib"))

SDG_NAMES = {1: "No poverty", 2: "Zero hunger", 3: "Good health and well-being", 4: "Quality education",
             5: "Gender equality", 6: "Clean water and sanitation", 7: "Affordable and clean energy",
             8: "Decent work and economic growth", 9: "Industry, innovation and infrastructure",
             10: "Reduced inequalities", 11: "Sustainable cities and communities",
             12: "Responsible consumption and production", 13: "Climate action", 14: "Life below water",
             15: "Life on land", 16: "Peace, justice and strong institutions"}
SDG_EMOJI = {1: "🏚️", 2: "🌾", 3: "🩺", 4: "🎓", 5: "♀️", 6: "💧", 7: "⚡", 8: "💼",
             9: "🏗️", 10: "⚖️", 11: "🏙️", 12: "♻️", 13: "🌡️", 14: "🐟", 15: "🌳", 16: "🕊️"}
LABELS = {s: f"{SDG_EMOJI[s]} SDG {s} · {n}" for s, n in SDG_NAMES.items()}
CHART_LABELS = {s: f"SDG {s} · {n}" for s, n in SDG_NAMES.items()}

def predict_proba(texts):
    emb = encoder.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    logp = np.log(np.clip(classifier.predict_proba(emb), 1e-12, None)) / TEMPERATURE
    logp -= logp.max(axis=1, keepdims=True)
    p = np.exp(logp)
    return p / p.sum(axis=1, keepdims=True)

# ---------------------------------------------------------------- documents
def extract_text(path):
    ext = path.lower().rsplit(".", 1)[-1]
    if ext == "pdf":
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    if ext == "docx":
        return "\n".join(p.text for p in docx.Document(path).paragraphs)
    if ext in ("txt", "md"):
        return open(path, encoding="utf-8", errors="ignore").read()
    raise ValueError(f"Unsupported file type: .{ext}")

def looks_like_prose(passage):
    letters = sum(c.isalpha() for c in passage)
    digits = sum(c.isdigit() for c in passage)
    return letters / max(len(passage), 1) > 0.7 and digits / max(len(passage), 1) < 0.08 \
        and "http" not in passage and ". . ." not in passage

def split_passages(text, target_words=90, min_words=40, max_words=150):
    text = re.sub(r"-\n(\w)", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
    passages, current, n_current = [], [], 0
    for s in sentences:
        words = s.split()
        if len(words) > max_words:
            if current:
                passages.append(" ".join(current)); current, n_current = [], 0
            passages += [" ".join(words[i:i + target_words]) for i in range(0, len(words), target_words)]
            continue
        current.append(s); n_current += len(words)
        if n_current >= target_words:
            passages.append(" ".join(current)); current, n_current = [], 0
    if current:
        passages.append(" ".join(current))
    return [p for p in passages if len(p.split()) >= min_words and looks_like_prose(p)]

def select_passages(passages, max_n=MAX_PASSAGES):
    if len(passages) <= max_n:
        return passages
    idx = np.linspace(0, len(passages) - 1, max_n).round().astype(int)
    return [passages[i] for i in idx]

# ---------------------------------------------------------------- interface
EXAMPLES = [
    "Girls in rural areas are far less likely to complete secondary school, and early marriage remains one of the main reasons they drop out. Scholarships and free school meals have been shown to keep them enrolled longer.",
    "Coral reefs are bleaching at an unprecedented rate as ocean temperatures rise, threatening the fish stocks that coastal communities depend on for food and income.",
    "The new metro line connects informal settlements on the city's outskirts to the main employment areas, cutting average commuting time by forty minutes and reducing air pollution in the centre.",
]

BANNER = r""" ____  ____   ____
/ ___||  _ \ / ___|
\___ \| | | | |  _     text ──► [ mpnet + LR ] ──► SDG 1..16
 ___) | |_| | |_| |
|____/|____/ \____|    classifier · v1.0"""

HEADER = f"""
<pre class='ascii'>{BANNER}</pre>
<div class='tagline'>&gt; which UN Sustainable Development Goal is this text about?<span class='cursor'>█</span></div>
<div class='statusbar'>[ model: mpnet + LR ] [ calibration: T={TEMPERATURE} ] [ threshold: {THRESHOLD:.2f} ] [ SDGs: 1–16 ] [ lang: EN ]</div>
"""

CSS = """
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&display=swap');
pre.ascii {font-family: 'JetBrains Mono', ui-monospace, Menlo, Consolas, monospace !important;
           font-size: 13px !important; line-height: 1.2 !important; letter-spacing: 0 !important;
           white-space: pre !important; color: #3987e5 !important; background: none !important;
           border: none !important; padding: 0 !important; margin: 0 !important;}
.tagline, .statusbar {font-family: 'JetBrains Mono', ui-monospace, monospace !important;}
.tagline {font-size: 15px; margin-top: 8px;}
.statusbar {font-size: 12px; opacity: 0.7; margin-top: 6px;}
.cursor {display: inline-block; margin-left: 2px; animation: blink 1s step-end infinite;}
@keyframes blink {50% {opacity: 0;}}
.verdict {padding: 12px 14px; border-radius: 10px; font-size: 15px; margin-top: 8px;}
.verdict, .verdict * {color: #1a1a19 !important;}
.verdict .mono {font-family: 'JetBrains Mono', ui-monospace, monospace !important; font-weight: 700;}
.verdict.ok {background: #e9f5ee; border: 1px solid #8cc5a3;}
.verdict.warn {background: #fff3e0; border: 1px solid #efbd73;}
"""

def verdict_html(conf):
    if conf >= THRESHOLD:
        return (f"<div class='verdict ok'><span class='mono'>(•̀ᴗ•́)و  CONFIDENT · {conf:.0%}</span><br>"
                f"The model's confidence is above the {THRESHOLD:.0%} threshold.</div>")
    return (f"<div class='verdict warn'><span class='mono'>(・_・;)  LOW CONFIDENCE · {conf:.0%}</span><br>"
            "This text may relate to several SDGs → human review recommended.</div>")

def classify_text(text):
    text = (text or "").strip()
    if len(text.split()) < 10:
        return {}, ("<div class='verdict warn'><span class='mono'>(¬_¬)  NEED MORE TEXT</span><br>"
                    "Please enter one or two full sentences (the model was trained on ~90-word passages).</div>")
    p = predict_proba([text])[0]
    return {LABELS[int(c)]: float(v) for c, v in zip(classifier.classes_, p)}, verdict_html(p.max())

def profile_figure(sdgs):
    shares = pd.Series(sdgs).value_counts(normalize=True).sort_values() * 100
    ink = "#8f96a3"
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(shares) + 1.2))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    ax.barh([CHART_LABELS[s] for s in shares.index], shares.values, color="#3987e5", height=0.6)
    for y, v in enumerate(shares.values):
        ax.text(v + 0.6, y, f"{v:.0f}%", va="center", fontsize=9, color=ink)
    ax.set_xlim(0, shares.max() * 1.18)
    ax.set_xlabel("% of confidently classified passages", color=ink)
    ax.tick_params(colors=ink)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(ink)
    ax.grid(axis="x", color=ink, alpha=0.25, linewidth=0.8)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.close(fig)
    return fig

def document_outputs(name, n_total, passages, probs):
    conf = probs.max(1)
    sdg = classifier.classes_[probs.argmax(1)].astype(int)
    ok = conf >= THRESHOLD
    table = pd.DataFrame({
        "Passage": [p[:180] + ("…" if len(p) > 180 else "") for p in passages],
        "Predicted SDG": [LABELS[s] for s in sdg],
        "Confidence": [f"{c:.0%}" for c in conf],
        "Status": np.where(ok, "✅ confident", "🔍 review"),
    })
    sampled = (f"{len(passages)} analysed, evenly spaced across the document" if n_total > len(passages)
               else "all analysed")
    summary = f"### 📄 {name}\n`> {n_total} passages found → {sampled}`\n\n"
    if ok.sum() == 0:
        return summary + "(・_・;) No passage was classified with enough confidence.", None, table
    top = pd.Series(sdg[ok]).value_counts(normalize=True).head(3)
    summary += (f"✅ **{ok.sum()} confident** ({ok.mean():.0%}) · 🔍 **{(~ok).sum()} to review** "
                "(cross-cutting or ambiguous passages)\n\n**🏆 Main SDGs**\n\n"
                + "\n".join(f"{i}. {LABELS[s]} — **{v:.0%}**" for i, (s, v) in enumerate(top.items(), 1)))
    return summary, profile_figure(sdg[ok]), table

def analyze_document(file, progress=gr.Progress()):
    if file is None:
        return "(¬_¬) Please upload a file first.", None, None
    path = file if isinstance(file, str) else file.name
    progress(0, desc="> reading document…")
    try:
        all_passages = split_passages(extract_text(path))
    except ValueError as e:
        return f"(×_×) {e}", None, None
    if not all_passages:
        return "(×_×) No readable English prose found (scanned PDF or tables only?).", None, None
    passages = select_passages(all_passages)
    probs = []
    for i in range(0, len(passages), 10):
        progress(i / len(passages), desc=f"> classifying passages [{i}/{len(passages)}]")
        probs.append(predict_proba(passages[i:i + 10]))
    return document_outputs(os.path.basename(path), len(all_passages), passages, np.vstack(probs))

ex = json.load(open(os.path.join(BASE, "example_un_report.json")))
EXAMPLE_OUTPUTS = document_outputs(ex["name"], ex["n_total"], ex["passages"], np.array(ex["probs"]))

ABOUT = f"""
**🧠 Model.** Sentence embeddings from `all-mpnet-base-v2` + logistic regression, trained on the
[OSDG Community Dataset](https://zenodo.org/records/11441197) (~25,000 expert-labelled passages).
Confidence is calibrated with temperature scaling (T = {TEMPERATURE}).

**📊 Performance on held-out documents.** Macro-F1 0.87, accuracy 0.89. With the {THRESHOLD:.2f}
confidence threshold, the model answers about 81% of texts with 96% accuracy and defers the rest.

**⚠️ Limits.** English only · SDG 17 (Partnerships) is not covered by the training data ·
one SDG per text, although many texts relate to several · trained mostly on institutional reports
(UN, OECD), so other genres may behave differently · long documents are analysed on up to
{MAX_PASSAGES} evenly spaced passages.
"""

with gr.Blocks(title="SDG Text Classifier") as demo:
    gr.HTML(HEADER)
    with gr.Tabs():
        with gr.Tab("⌨️ Analyze a text"):
            with gr.Row():
                with gr.Column(scale=3):
                    text_in = gr.Textbox(label="Text (English, ideally a full paragraph)", lines=7,
                                         placeholder="> paste a paragraph from a report, an article, a project description…")
                    text_btn = gr.Button("▶ Classify", variant="primary")
                    gr.Examples(examples=[[e] for e in EXAMPLES], inputs=text_in, label="💡 Try an example")
                with gr.Column(scale=2):
                    label_out = gr.Label(label="🎯 Most likely SDGs", num_top_classes=3)
                    verdict_out = gr.HTML()
            text_btn.click(classify_text, text_in, [label_out, verdict_out])
        with gr.Tab("📄 Analyze a document"):
            with gr.Row():
                with gr.Column(scale=2):
                    file_in = gr.File(label="Upload a PDF, Word (.docx) or text file",
                                      file_types=[".pdf", ".docx", ".txt"])
                    doc_btn = gr.Button("▶ Analyze document", variant="primary")
                    example_btn = gr.Button("⚡ Load example: UN SDG Report 2025")
                    summary_out = gr.Markdown()
                with gr.Column(scale=3):
                    plot_out = gr.Plot(label="📊 SDG profile of the document")
            table_out = gr.Dataframe(label="🔎 Analysed passages", wrap=True,
                                     headers=["Passage", "Predicted SDG", "Confidence", "Status"],
                                     column_widths=["58%", "22%", "9%", "11%"])
            doc_btn.click(analyze_document, file_in, [summary_out, plot_out, table_out])
            example_btn.click(lambda: EXAMPLE_OUTPUTS, None, [summary_out, plot_out, table_out])
    with gr.Accordion("ℹ️ About this model and its limits", open=False):
        gr.Markdown(ABOUT)

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="blue", font_mono=gr.themes.GoogleFont("JetBrains Mono")),
                css=CSS)

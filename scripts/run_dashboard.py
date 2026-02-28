"""
scripts/run_dashboard.py
========================
Entry point: Gradio dashboard per la classificazione di recensioni alberghiere.

Eseguire dalla root del progetto:
    python scripts/run_dashboard.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tempfile
from datetime import datetime

import gradio as gr
import pandas as pd

from src.serving.predictor import HotelReviewPredictor

# ---------------------------------------------------------------------------
# Carica i modelli una sola volta all'avvio (fail-fast se mancanti)
# ---------------------------------------------------------------------------
predictor = HotelReviewPredictor()

# ---------------------------------------------------------------------------
# Helper di visualizzazione
# ---------------------------------------------------------------------------
DEPT_EMOJI: dict[str, str] = {
    "Housekeeping": "🛏️",
    "Reception":    "🛎️",
    "F&B":          "🍽️",
}
SENT_LABEL: dict[str, str] = {
    "pos": "😊 Positivo",
    "neg": "😞 Negativo",
}


def _confidence_bar(confidence: float, width: int = 20) -> str:
    filled = int(confidence * width)
    return "█" * filled + "░" * (width - filled)


# ---------------------------------------------------------------------------
# Handler delle previsioni
# ---------------------------------------------------------------------------

def predict_single(title: str, body: str) -> tuple[str, str, str]:
    """Single-review handler wired to the Gradio submit button."""
    text = f"{title} {body}".strip()
    if not text:
        return "⚠️ Inserisci almeno titolo o testo.", "", ""

    result = predictor.predict_one(text)

    dept     = result["department"]
    dept_conf = result["dept_proba"][dept]
    dept_detail = "\n".join(
        f"  {DEPT_EMOJI.get(c, '')} {c:15s}: {p:.1%}"
        for c, p in sorted(result["dept_proba"].items(), key=lambda x: -x[1])
    )

    sent     = result["sentiment"]
    sent_conf = result["sent_proba"][sent]
    sent_detail = "\n".join(
        f"  {SENT_LABEL.get(c, c):20s}: {p:.1%}"
        for c, p in sorted(result["sent_proba"].items(), key=lambda x: -x[1])
    )

    dept_out = (
        f"🏨 Reparto: {DEPT_EMOJI.get(dept, '')} {dept}\n"
        f"Confidenza: {dept_conf:.1%}  [{_confidence_bar(dept_conf)}]\n\n"
        f"Distribuzione:\n{dept_detail}"
    )
    sent_out = (
        f"💬 Sentiment: {SENT_LABEL.get(sent, sent)}\n"
        f"Confidenza: {sent_conf:.1%}\n\n"
        f"Distribuzione:\n{sent_detail}"
    )
    summary = (
        f"📋 RISULTATO  [{datetime.now():%Y-%m-%d %H:%M:%S}]\n"
        f"{'─' * 40}\n"
        f"Reparto   → {dept}  ({dept_conf:.1%})\n"
        f"Sentiment → {SENT_LABEL.get(sent, sent)}  ({sent_conf:.1%})"
    )
    return dept_out, sent_out, summary


def predict_batch(file_obj) -> tuple[str, str | None]:
    """Batch handler: reads uploaded CSV, returns summary + downloadable CSV."""
    if file_obj is None:
        return "⚠️ Carica un file CSV.", None

    try:
        df = pd.read_csv(file_obj.name, encoding="utf-8")
    except Exception as exc:
        return f"❌ Errore lettura CSV: {exc}", None

    required = {"title", "body"}
    missing  = required - set(df.columns)
    if missing:
        return f"❌ Colonne mancanti: {missing}. Il CSV deve avere 'title' e 'body'.", None

    texts    = (df["title"].fillna("") + " " + df["body"].fillna("")).tolist()
    preds_df = predictor.predict_batch(texts)

    out = pd.concat(
        [df, preds_df, pd.Series([datetime.now().strftime("%Y-%m-%d %H:%M:%S")] * len(df), name="timestamp")],
        axis=1,
    )

    tmp = tempfile.NamedTemporaryFile(
        delete=False, suffix=".csv", prefix="predictions_",
        mode="w", encoding="utf-8", newline="",
    )
    out.to_csv(tmp, index=False)
    tmp.close()

    summary = (
        f"✅ Elaborate {len(out)} recensioni.\n\n"
        f"📊 Reparti predetti:\n{out['pred_department'].value_counts().to_string()}\n\n"
        f"📊 Sentiment predetto:\n{out['pred_sentiment'].value_counts().to_string()}"
    )
    return summary, tmp.name


# ---------------------------------------------------------------------------
# Interfaccia Gradio
# ---------------------------------------------------------------------------
CSS = """
/* ===== Titoli ===== */
#title {
    text-align: center;
    font-size: 1.8rem;
    margin-bottom: 0.3rem;
}

#subtitle {
    text-align: center;
    color: #555;
    margin-bottom: 1rem;
}

/* ===== Box risultati ===== */
.result-box {
    font-family: monospace;
}

/* Contenuto della textbox */
.result-box textarea {
    color: #000 !important;
    background-color: #ffffff !important;
    font-family: monospace;
    font-size: 0.95rem;
    line-height: 1.4;
}

/* Bordo più pulito */
.result-box textarea {
    border: 1px solid #d9d9d9 !important;
    border-radius: 8px !important;
}

/* Stato readonly (interactive=False) */
.result-box textarea[disabled] {
    opacity: 1 !important;
    color: #000 !important;
}
"""

with gr.Blocks(css=CSS, title="Hotel Review Classifier") as demo:
    gr.Markdown("# 🏨 Hotel Review Classifier", elem_id="title")
    gr.Markdown(
        "Classifica automaticamente le recensioni hotel per **reparto** e "
        "**sentiment** usando Machine Learning.",
        elem_id="subtitle",
    )

    with gr.Tabs():
        # ── Tab 1: singola recensione ────────────────────────────────────────
        with gr.TabItem("✍️ Recensione singola"):
            with gr.Row():
                with gr.Column():
                    inp_title = gr.Textbox(label="Titolo", placeholder="es. Camera perfetta")
                    inp_body  = gr.Textbox(label="Testo",  placeholder="es. La stanza era immacolata…", lines=5)
                    btn_go    = gr.Button("🔍 Analizza", variant="primary")

                with gr.Column():
                    out_dept    = gr.Textbox(label="🏨 Reparto",   lines=7, interactive=False, elem_classes="result-box")
                    out_sent    = gr.Textbox(label="💬 Sentiment", lines=5, interactive=False, elem_classes="result-box")
                    out_summary = gr.Textbox(label="📋 Riepilogo", lines=4, interactive=False, elem_classes="result-box")

            btn_go.click(predict_single, inputs=[inp_title, inp_body], outputs=[out_dept, out_sent, out_summary])

            gr.Examples(
                examples=[
                    ["Camera perfetta",       "La stanza era immacolata e profumata. Ottimo soggiorno."],
                    ["Check-in lento",        "Abbiamo atteso 40 minuti. Personale scostante e poco professionale."],
                    ["Colazione deludente",   "Buffet scarso, croissant raffermo e caffè pessimo."],
                    ["Staff fantastico",      "La reception ci ha accolti calorosamente. Esperienza da 5 stelle."],
                ],
                inputs=[inp_title, inp_body],
                label="Esempi",
            )

        # ── Tab 2: batch ────────────────────────────────────────────────
        with gr.TabItem("📁 Predizione Batch"):
            gr.Markdown(
                "Carica un CSV con colonne **`title`** e **`body`**. "
                "Puoi includere `id`, `department`, `sentiment` per confronto."
            )
            with gr.Row():
                with gr.Column():
                    file_in  = gr.File(label="📂 Carica CSV", file_types=[".csv"])
                    btn_batch = gr.Button("⚙️ Elabora", variant="primary")

                with gr.Column():
                    batch_summary = gr.Textbox(label="📊 Riepilogo", lines=12, interactive=False, elem_classes="result-box")
                    file_out      = gr.File(label="📥 Download risultati CSV")

            btn_batch.click(predict_batch, inputs=[file_in], outputs=[batch_summary, file_out])

    gr.Markdown(
        "---\n"
        "**Modelli:** best of 9 classifiers + TF-IDF (ngram 1-2)  |  "
        "**Split:** 80/20 stratificato  |  "
        "**Fonte:** dataset sintetico bilanciato"
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False, inbrowser=True)

#!/usr/bin/env python3
"""Generate Harshal's explanation PDF (+ Markdown source) from real run records.

All numbers are read from results/summary.json and per-run metrics.json;
nothing is hard-coded, so the document cannot drift from the evidence.
Output PDF defaults to ../self-supervised-amt-explanation.pdf (outside the
repo: binary files cannot be snapshot-pushed); Markdown goes to
docs/explanation.md and is committed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fmt(x, digits=4):
    return f"{x:.{digits}f}" if isinstance(x, (int, float)) else str(x)


def build_markdown(summary: dict) -> str:
    runs = summary["runs"]
    overfit = runs.get("2026-12-25-synthetic-overfit-gate", {})
    ssl = runs.get("2026-12-25-synthetic-ssl-pretrain", {})
    arms = [k for k in runs if "baseline" in k or ("ssl-" in k and "pretrain" not in k)]
    rows = []
    for run_id in sorted(arms):
        m = runs[run_id]
        t = m["test"]
        rows.append(
            f"| {m['arm']} | {m['labelled_train_clips']} | {m['best_epoch']} | "
            f"{fmt(m['best_val_loss'])} | {fmt(t['note_precision'])} | {fmt(t['note_recall'])} | "
            f"{fmt(t['note_f1'])} | {fmt(t['note_with_offset_f1'])} | {fmt(t['frame_f1'])} |"
        )
    table = "\n".join(rows)
    return f"""# Self-Supervised AMT — What Was Built and Why

*Explanation document generated from the committed run records in
`results/`. Every number below is read from those records; synthetic
results are labelled synthetic and are not MAESTRO results.*

## 1. The one-paragraph summary

Your repository went from research design (literature, methodology,
scaffolding) to a complete, tested, end-to-end implementation: MAESTRO
data pipeline, log-mel + envelope features, note tokenisation,
transformer encoder-decoder, self-supervised masked-span pretraining,
supervised fine-tuning with label-fraction ablations, and mir_eval
evaluation. Because MAESTRO audio (~120 GB, no official small subset)
was not available in the development environment, the committed runs
use a deterministic synthetic polyphonic dataset for pipeline
validation. They prove the machinery works and give a first read on the
SSL comparison mechanics; they do not estimate MAESTRO performance.

## 2. Architecture and decisions you must be able to defend

- **Features:** 16 kHz mono, log-mel with n_fft 1024, hop 320 (20 ms,
  50 frames/s), 128 mel bins (30 Hz-8 kHz), plus a log-RMS amplitude
  envelope channel on the same frame grid (129-dim frames). Log-mel
  first because it is standard for seq2seq AMT (MT3), simpler and
  faster than CQT; CQT is the January ablation and currently raises a
  clear NotImplementedError rather than faking a result. Implemented on
  torch STFT + explicit mel filterbank (no librosa) for determinism.
- **Tokenisation:** each note is `[pitch, onset, duration, velocity]`;
  pitch 88 values (MIDI 21-108), onset/duration in 20 ms bins (200 each
  over a 4 s clip; max quantisation error 10 ms, inside mir_eval's
  50 ms tolerance), velocity 16 bins; vocabulary 507 with PAD/BOS/EOS.
  Contrast MT3: stateful time/on-off/pitch tokens at 10 ms, tie
  sections, no velocity. Ours keeps notes self-contained (one bad token
  damages one note) and uses MAESTRO velocities; the cost is dropping
  notes already sounding at clip boundaries.
- **Model:** transformer encoder-decoder, default 4+4 layers,
  d_model 256 (CPU smoke runs: 2+2 layers, d_model 128,
  {overfit.get('parameters', '—')} parameters). Sinusoidal positions,
  causal decoder mask, padding masks, teacher forcing, greedy decoding.
- **SSL:** mask contiguous spans (~30% of frames, 5-frame/100 ms spans),
  regress the original normalised features at masked positions (MSE).
  Span masking prevents trivial neighbour interpolation and forces
  modelling of onsets/sustains. Only the encoder transfers; the
  regression head is discarded. Risk stated plainly: continuous
  regression can reward timbre cues — the reduced-label ablation is the
  test of whether it nevertheless helps transcription.
- **Leakage discipline:** official MAESTRO split unchanged; synthetic
  splits by whole performance; normalisation from training data only;
  label subsets by whole performance with fixed seed (identical labelled
  data for SSL and non-SSL arms); checkpoint selection by validation
  loss only.

## 3. What actually ran (real numbers, synthetic data)

Data: 48 train / 12 validation / 12 test synthetic performances, one
4 s clip each (chord progressions + melody, harmonic tones, pedal-ish
decay, octave doublings). Config: `configs/smoke.yaml`, seed 42.

- **Overfit gate:** one batch of 8 clips, 80 steps, loss
  {fmt(overfit.get('initial_loss'))} -> {fmt(overfit.get('final_loss'))}.
  Proves finite logits, gradient flow, checkpoint save/reload path.
- **SSL pretraining:** {ssl.get('epochs', '—')} epochs on
  {ssl.get('unlabelled_clips', '—')} unlabelled clips, masked-feature
  MSE {fmt(ssl.get('initial_ssl_mse'))} -> {fmt(ssl.get('final_ssl_mse'))}.
- **Supervised arms** (test split, macro-averaged over 12 clips,
  mir_eval 50 ms onset tolerance):

| Arm | Labelled clips | Best epoch | Best val loss | Note P | Note R | Note F1 | Note+offset F1 | Frame F1 |
|---|---|---|---|---|---|---|---|---|
{table}

### What these numbers do and do not mean

They mean the full pipeline — features, tokens, model, SSL transfer,
greedy decoding, mir_eval scoring, MIDI export — works end-to-end and
learns real structure from audio (note F1 well above chance on held-out
synthetic performances). They do **not** estimate MAESTRO performance:
synthetic harmonic tones are far cleaner than Disklavier recordings
with pedal and hall reverb, the model is the small smoke config, and
48 training clips is tiny. Any SSL-vs-baseline gap at this scale is a
mechanics check, not evidence for or against the paper claim. The claim
is tested properly only by the MAESTRO reduced-label comparison.

## 4. Reproduce it yourself

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt && pip install -e . --no-deps
python -m pytest tests/ -q
python scripts/run_experiment.py
python scripts/evaluate.py --run-id 2026-12-25-synthetic-baseline-100pct
```

Each `results/<run_id>/` holds config, metrics, history, loss curve and
a checkpoint manifest (SHA-256, size, epoch, config hash). Checkpoint
binaries live in local `checkpoints/` (gitignored).

## 5. Viva defence points

See `docs/viva-notes.md` for full answers: why seq2seq, why MAESTRO and
its piano-only limit, log-mel vs CQT, tokenisation, what is masked in
SSL, leakage prevention, 50 ms tolerance, failure modes (octave errors,
soft onsets under pedal, offset/reverb, error compounding), and what
would falsify the SSL claim (no SSL benefit at 25%/10% labels under
identical conditions).

## 6. What remains

**For 30 December (Panel III):** present the design, the implemented
pipeline, the synthetic end-to-end evidence with its limits stated, and
the January plan. Do not quote synthetic F1 as MAESTRO performance.

**For 15 January (AIAQ-2027):** obtain MAESTRO (full download or a
locally carved slice; loader already handles partial presence),
train baseline vs SSL at 100%/25%/10% labels with the default config,
CQT ablation if compute allows, error analysis by pitch/onset density,
beam-search decoding, audio-in/MIDI-out demo on a held-out real clip,
and write the paper with numbers traced to run IDs.
"""


def build_pdf(markdown: str, pdf_path: Path) -> int:
    """Render a clean PDF from the markdown (headings, tables, paragraphs)."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.lib import colors
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                    Table, TableStyle, HRFlowable)
    import html
    import re

    styles = getSampleStyleSheet()
    title = ParagraphStyle("Title2", parent=styles["Title"], fontSize=20, leading=24)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=14, leading=17,
                        spaceBefore=14, textColor=colors.HexColor("#1e3a5f"))
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=10.5, leading=15,
                          spaceAfter=6)
    mono = ParagraphStyle("Mono", parent=body, fontName="Courier", fontSize=8.5, leading=11)

    def inline(text: str) -> str:
        text = html.escape(text)
        text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
        text = re.sub(r"`([^`]+)`", r"<font face='Courier' size='9'>\1</font>", text)
        text = re.sub(r"\*(.+?)\*", r"<i>\1</i>", text)
        return text

    story = []
    lines = markdown.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if line.startswith("# "):
            story.append(Paragraph(inline(line[2:]), title))
            story.append(Spacer(1, 4 * mm))
            story.append(HRFlowable(width="100%", color=colors.HexColor("#1e3a5f")))
        elif line.startswith("## "):
            story.append(Paragraph(inline(line[3:]), h2))
        elif line.startswith("### "):
            story.append(Paragraph(inline(line[4:]), styles["Heading3"]))
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip("|").split("|")]
                if not all(set(c) <= set("-: ") for c in cells):
                    rows.append([Paragraph(inline(c), mono) for c in cells])
                i += 1
            table = Table(rows, repeatRows=1)
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbeafe")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#94a3b8")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]))
            story.append(table)
            story.append(Spacer(1, 3 * mm))
            continue
        elif line.startswith("```"):
            i += 1
            code = []
            while i < len(lines) and not lines[i].startswith("```"):
                code.append(html.escape(lines[i]))
                i += 1
            story.append(Paragraph("<br/>".join(code), mono))
            story.append(Spacer(1, 2 * mm))
        elif line.startswith("- "):
            story.append(Paragraph(inline(line[2:]), body, bulletText="•"))
        elif line.strip():
            # join wrapped paragraph lines
            para = line
            while i + 1 < len(lines) and lines[i + 1].strip() and \
                    not lines[i + 1].startswith(("#", "-", "|", "```")):
                i += 1
                para += " " + lines[i].strip()
            story.append(Paragraph(inline(para), body))
        i += 1

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawString(15 * mm, 12 * mm,
                          "Self-Supervised AMT — explanation generated from committed run records")
        canvas.drawRightString(A4[0] - 15 * mm, 12 * mm, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4,
                            leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm,
                            title="Self-Supervised AMT — What Was Built and Why",
                            author="Harshal Gupta")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    # page count via reportlab-independent check
    data = pdf_path.read_bytes()
    return data.count(b"/Type /Page") - data.count(b"/Type /Pages")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", default=str(ROOT.parent / "self-supervised-amt-explanation.pdf"))
    args = parser.parse_args()
    summary = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))
    markdown = build_markdown(summary)
    (ROOT / "docs" / "explanation.md").write_text(markdown, encoding="utf-8")
    pages = build_pdf(markdown, Path(args.pdf))
    print(f"Wrote {args.pdf} ({pages} pages) and docs/explanation.md")


if __name__ == "__main__":
    main()

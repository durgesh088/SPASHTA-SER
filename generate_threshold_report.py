"""Build a standalone threshold report from the corrected experiment outputs.

Run after: python spashta_threshold_analysis.py
This does not rewrite the submission or the historical combined results report.
"""
import csv
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak,
)


def build_report():
    root = Path(__file__).resolve().parent
    results = root / "results"
    metadata = json.loads((results / "threshold_run_metadata.json").read_text())
    with (results / "threshold_results.csv").open(newline="") as stream:
        summary = list(csv.DictReader(stream))
    with (results / "threshold_per_sample.csv").open(newline="") as stream:
        samples = list(csv.DictReader(stream))
    no_positive = len({r["sample_id"] for r in samples if r["no_positive_importance"] == "True"})
    output = root / "output" / "pdf" / "SPASHTA_Threshold_Report.pdf"
    output.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("Note", parent=styles["BodyText"], fontSize=9, leading=13))
    styles["BodyText"].leading = 14
    styles["Title"].textColor = colors.HexColor("#153b50")
    story = []

    def paragraph(text, style="BodyText"):
        story.append(Paragraph(text, styles[style]))
        story.append(Spacer(1, 7))

    def heading(text):
        paragraph(text, "Heading2")

    paragraph("SPASHTA: Threshold Sensitivity", "Title")
    paragraph("Corrected experiment with a fixed perturbation window", "Heading2")
    paragraph(f"Run: {metadata['created_at']} | {metadata['recordings']} recordings | "
              f"{metadata['model']} | Device: {metadata['device']}", "Note")
    heading("What was corrected")
    paragraph("The earlier sweep used the threshold ratio as the perturbation window duration too. "
              "It therefore changed both the attribution map and the selection cutoff. This run "
              "computes one importance map per recording using a fixed 0.5-second window and "
              "0.1-second stride, then applies every threshold to that same map. The classifier, "
              "feature-zero perturbation, confidence-drop attribution, relative threshold rule, "
              "waveform reconstruction and smoothing are preserved.")
    heading("Selection rule and results")
    paragraph("Keep temporal bin i when I(i) &gt;= tau x max(I). Increasing tau can only retain "
              "the same bins or fewer bins on a fixed importance map. All 16 recordings passed "
              "this nested-selection check at every threshold.")
    data = [["Threshold", "Gain", "Drop", "Selected bins", "Retained bins %"]]
    for row in summary:
        data.append([f"{float(row['Threshold']):.1f}",
                     f"{float(row['Average Gain']):.4f}",
                     f"{float(row['Average Drop']):.4f}",
                     f"{float(row['Selected Frames']):.2f}",
                     f"{float(row['Audio Retained (%)']):.2f}"])
    table = Table(data, colWidths=[65, 72, 72, 100, 110], hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#153b50")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ALIGN", (0, 1), (-1, -1), "RIGHT"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#eef4f6"), colors.white]),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.extend([table, Spacer(1, 10)])
    runtime = float(summary[0]["Average Runtime (s)"])
    paragraph(f"Mean shared attribution runtime: <b>{runtime:.4f} s per recording</b>. "
              "The map is computed once and reused, so this value is identical across threshold "
              "rows; it is not a measured threshold-dependent speed improvement.", "Note")
    story.append(Image(str(root / "plots" / "threshold_vs_retention.png"), width=3.3*inch, height=2.2*inch))
    story.append(PageBreak())
    heading("Protocol and interpretation")
    paragraph("<b>Sampling:</b> The existing seed-42 class-balanced selection is retained: two "
              "recordings per emotion from the complete local dataset. Each waveform is resampled "
              "to 16 kHz, cropped/padded to four seconds and peak-normalized. The existing "
              "SE-ResNet checkpoint and scaler are reused. There are 40 perturbation windows "
              "per recording, including shortened windows at the end.")
    paragraph("<b>Metrics:</b> Gain = P(retained audio) - P(empty audio); "
              "Drop = P(original audio) - P(audio with selected bins deleted). "
              "Probabilities refer to the fixed original predicted class. These preserve the "
              "existing implementation definitions. Gain here is not the paper's "
              "P(retained) - P(original) equation.")
    paragraph("<b>Retention:</b> Percentage of selected 0.1-second temporal bins before "
              "1,000-sample smoothing, including padded silence. It is not a measurement of "
              "retained voiced speech or audible duration. The legacy CSV column names "
              "'Selected Frames' and 'Audio Retained (%)' are retained for compatibility.")
    paragraph(f"<b>Nonpositive-map fallback:</b> {no_positive} of 16 recordings had no positive "
              "importance score. The original reconstruction fallback is preserved: retain the "
              "whole waveform and return silence for the inverse reconstruction. Such cases "
              "are counted as 100% retained bins and flagged in the per-recording CSV.")
    paragraph("<b>Runtime scope:</b> Feature masking, scaling, transfer and batched model "
              "inference; excludes initial feature extraction, baseline prediction, reconstruction "
              "and fidelity evaluation. Hardware/runtime changes make direct comparison with "
              "historical timings inappropriate.")
    heading("Limits and next steps")
    paragraph("This correction isolates threshold sensitivity. The 16-recording full-dataset "
              "sample is not a speaker-independent holdout, and these descriptive means do "
              "not settle the separate leakage, baseline-fairness or human-evaluation concerns. "
              "No optimal threshold is claimed: choose it on a valid development split using "
              "an explicit fidelity-versus-retention objective. Classifier files, the application "
              "and the CODS submission have not been edited.")
    heading("Traceable outputs")
    paragraph("results/threshold_results.csv: aggregate results<br/>"
              "results/threshold_per_sample.csv: 80 recording-threshold rows and probabilities<br/>"
              "results/threshold_attributions.npz: the 16 fixed importance maps<br/>"
              "results/threshold_run_metadata.json: parameters, file list and SHA-256 hashes<br/>"
              "results/threshold_archive/before_fixed_window_2026-11-26/: previous outputs", "Note")

    def footer(canvas, doc):
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#526572"))
        canvas.drawString(44, 26, "SPASHTA | Controlled threshold experiment | 26 November 2026")
        canvas.drawRightString(568, 26, str(doc.page))

    SimpleDocTemplate(str(output), pagesize=(612, 792), rightMargin=44,
                      leftMargin=44, topMargin=36, bottomMargin=40,
                      title="SPASHTA Corrected Threshold Sensitivity Report",
                      author="SPASHTA Project").build(story, onFirstPage=footer, onLaterPages=footer)
    print(output)
    return output


if __name__ == "__main__":
    build_report()

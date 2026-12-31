"""Generate the combined post-CODS experimental results PDF for SPELLL 2027.

Combines all verified experiments from saved workspace artifacts:
  01. Dataset Audit, Classifier Validation & Pretrained Speech Models
  02. Matched 4-Explainer Benchmark (SPASHTA vs. RISE vs. LIME vs. KernelSHAP)
  03. Corrected Threshold Sensitivity (4-Model Fixed-Map Sweep & SE-ResNet Diagnostic)
  04. Input-Perturbation Robustness Analysis (Noise, Volume, Time Shift)
  05. Visual Plots & Figures
  06. CODS 2026 Review Traceability Summary

Outputs:
  - output/pdf/SPASHTA_Results_Report.pdf (+ .sources.json)
  - results/SPASHTA_Report.pdf
"""
import csv
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent
OUT_PRIMARY = ROOT / 'output/pdf/SPASHTA_Results_Report.pdf'
OUT_RESULTS = ROOT / 'results/SPASHTA_Report.pdf'

STYLE = getSampleStyleSheet()
STYLE.add(ParagraphStyle(
    'SmallNote', fontName='Helvetica', fontSize=8.3, leading=11.5,
    textColor=colors.HexColor('#526572')
))
STYLE.add(ParagraphStyle(
    'TableHeader', fontName='Helvetica-Bold', fontSize=8.5, leading=10.5,
    textColor=colors.HexColor('#123c50')
))
STYLE.add(ParagraphStyle(
    'CellText', fontName='Helvetica', fontSize=8.3, leading=10.5,
    textColor=colors.HexColor('#172b37')
))
STYLE['BodyText'].fontSize = 9.5
STYLE['BodyText'].leading = 13.5
STYLE['Title'].textColor = colors.HexColor('#123c50')
STYLE['Title'].fontSize = 18
STYLE['Title'].leading = 22
STYLE['Heading2'].textColor = colors.HexColor('#123c50')
STYLE['Heading2'].fontSize = 13
STYLE['Heading2'].leading = 16
STYLE['Heading3'].textColor = colors.HexColor('#1b4f68')
STYLE['Heading3'].fontSize = 10.5
STYLE['Heading3'].leading = 13

STORY = []
SOURCES = []


def track(path):
    if path not in SOURCES:
        SOURCES.append(path)
    return ROOT / path


def read_csv(path):
    return list(csv.DictReader(track(path).open(newline='', encoding='utf-8-sig')))


def read_json(path):
    return json.loads(track(path).read_text(encoding='utf-8'))


def text(value, style='BodyText'):
    gap = 3 if style == 'Heading3' else (5 if style == 'SmallNote' else 8)
    STORY.extend([Paragraph(value, STYLE[style]), Spacer(1, gap)])


def table(header, rows, widths, best=None, compact=False, align_left_cols=None):
    align_left_cols = set(align_left_cols or {0})
    data = [[Paragraph(str(x), STYLE['TableHeader']) for x in header]] + rows
    t = Table(data, colWidths=widths, repeatRows=1, hAlign='LEFT')
    rules = [
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e0edf2')),
        ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 1), (-1, -1), 8.5 if compact else 9),
        ('TEXTCOLOR', (0, 1), (-1, -1), colors.HexColor('#172b37')),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 3 if compact else 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3 if compact else 6),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.HexColor('#f4f8fa'), colors.white]),
        ('LINEBELOW', (0, 0), (-1, 0), 0.7, colors.HexColor('#81a7b8')),
        ('LINEBELOW', (0, -1), (-1, -1), 0.5, colors.HexColor('#b8cdd7')),
    ]
    for c in range(len(header)):
        rules.append(('ALIGN', (c, 1), (c, -1), 'LEFT' if c in align_left_cols else 'RIGHT'))
    for col, row in (best or []):
        rules.append(('FONTNAME', (col, row), (col, row), 'Helvetica-Bold'))
    t.setStyle(TableStyle(rules))
    STORY.extend([t, Spacer(1, 6 if compact else 11)])


def embed_image(path, max_width=515, max_height=360):
    from PIL import Image as PILImage
    p = Path(path)
    with PILImage.open(p) as im:
        w, h = im.size
    scale = min(max_width / w, max_height / h)
    STORY.append(Image(str(p), width=w * scale, height=h * scale))
    STORY.append(Spacer(1, 8))


def build():
    now = datetime.now(ZoneInfo('Asia/Kolkata'))

    # =========================================================================
    # COVER / SECTION 01: CORPUS AUDIT, CLASSIFIERS & PRETRAINED SPEECH MODELS
    # =========================================================================
    text('SPASHTA: Combined Experimental Results Report', 'Title')
    text('Post-CODS 2026 Revisions &amp; SPELLL 2027 Evidence Package', 'Heading2')
    text(
        now.strftime('Generated %d %B %Y, %H:%M IST')
        + ' | Corpus Audit | 4-Model Validation | XAI Benchmark (incl. 1D RISE) '
        + '| Corrected Threshold Sweep | Input Robustness',
        'SmallNote',
    )

    text('01  Dataset Audit, Classifier Validation &amp; Pretrained Speech Models', 'Heading2')
    audit = read_json('pretrained_experiments/dataset_audit.json')
    indic_best = read_json('models/indicwav2vec_weighted_control_seed42/best_epoch.json')
    assert audit['original_files'] == 3200 and audit['retained_files'] == 3199

    text(
        '<b>Hindi SER Corpus Audit.</b> The source Hindi SER dataset (Kaggle: '
        '<i>vishlb/speech-emotion-recognition-hindi</i>) contains 3,200 recordings across '
        '8 emotion classes (anger, disgust, fear, happy, neutral, sad, sarcastic, surprise), '
        '8 actors (4 female: actors 1-4; 4 male: actors 5-8), and 5 sessions per actor. '
        'Auditing removed 1 byte-identical duplicate neutral clip, leaving <b>3,199 unique '
        'recordings</b>, and documented 3 filename/session anomalies resolved via audited folder labels.'
    )

    split_rows = [
        ['Training', 'Actors 1-6 (4F, 2M)', '2,399', '299-300'],
        ['Validation', 'Actor 7 (1M)', '400', '50'],
        ['Test (Held-out)', 'Actor 8 (1M)', '400', '50'],
        ['Total Audited', 'Actors 1-8 (4F, 4M)', '3,199', '399-400'],
    ]
    table(
        ['Partition', 'Speakers', 'Clips', 'Clips / Class'],
        split_rows, [110, 155, 110, 125], compact=True, align_left_cols={0, 1}
    )

    text('Classifier Validation Summary (Historical Checkpoints &amp; Speaker-Disjoint Pretrained Runs)', 'Heading3')
    val_rows = [
        ['CNN-BiGRU-Attention (historical)', 'Historical val (not verified disjoint)', '941 / 1,280', '73.52%', '73.69%'],
        ['Hybrid 1D-CNN-BiLSTM (historical)', 'Historical val (not verified disjoint)', '444 / 640', '69.38%', '69.28%'],
        ['SE-ResNet-BiGRU-Attn (historical)', 'Historical val (not verified disjoint)', '436 / 640', '68.13%', '67.82%'],
        ['WavLM Base+ V1 (pretrained)', 'Speaker-disjoint Actor 7 val', '137 / 400', '34.25%', '31.05%'],
        ['WavLM Base+ V2 (pretrained)', 'Speaker-disjoint Actor 7 val', '190 / 400', '47.50%', '42.31%'],
        ['IndicWav2Vec-Hindi, final layer', 'Speaker-disjoint Actor 7 val', '113 / 400', '28.25%', '23.62%'],
        [
            'IndicWav2Vec-Hindi, learned layer mix',
            'Speaker-disjoint Actor 7 val',
            f"{int(round(indic_best['accuracy'] * 400))} / 400",
            f"{indic_best['accuracy'] * 100:.2f}%",
            f"{indic_best['macro_f1'] * 100:.2f}%",
        ],
    ]
    table(
        ['Classifier / Run', 'Validation Cohort', 'Correct / N', 'Accuracy', 'Macro F1'],
        val_rows, [165, 155, 68, 56, 56], best=[(3, 7), (4, 7)], compact=True, align_left_cols={0, 1}
    )
    text(
        '<b>Key Audit Findings.</b> Recomputing historical confusion matrices showed CNN-BiGRU '
        'validation accuracy is <b>73.52% (941/1,280)</b>, refuting the erroneous 96.25% figure in '
        'the CODS 2026 draft. Among speaker-disjoint pretrained runs on Actor 7, replacing the final '
        'layer with a <b>learned weighted layer-mix</b> in IndicWav2Vec-Hindi improved accuracy by '
        '+20.00 pp (28.25% to 48.25%) and Macro F1 by +22.38 pp (23.62% to 46.00%, selected at epoch 3). '
        '<i>Caveat:</i> Actor 7 and Actor 8 are both male; Actor 8 test evaluation and rotated '
        'female-speaker splits remain important next steps.',
        'SmallNote',
    )

    # =========================================================================
    # SECTION 02: MATCHED 4-EXPLAINER BENCHMARK (SPASHTA, RISE, LIME, SHAP)
    # =========================================================================
    STORY.append(PageBreak())
    text('02  Matched 4-Explainer Benchmark (SPASHTA vs. RISE vs. LIME vs. KernelSHAP)', 'Heading2')
    text(
        'Twenty identical recordings evaluated on the CNN-BiGRU-Attention backbone with a '
        '<b>strictly matched budget of 100 model queries per clip</b> and <b>exactly 20% retained audio</b> '
        'using disjoint 100 ms waveform bins without smoothing. Each method ran in a separate warmed '
        'process on CPU (4 threads). 1D Temporal RISE (Petsiuk et al., 2018) uses coarse Bernoulli(0.5) '
        'masks at SPASHTA\'s 0.5 s scale (5 bins/cell) with linear upsampling and random sub-cell shifts.'
    )

    method_specs = [
        ('SPASHTA', 'spashta'),
        ('RISE (1D Temporal)', 'rise'),
        ('KernelSHAP', 'shap'),
        ('LIME', 'lime'),
    ]
    runs = {}
    for _, key in method_specs:
        runs[key] = read_csv(f'results/xai_comparison/{key}_per_sample.csv')
    reference = [(r['file'], r['target']) for r in runs['spashta']]
    for key, rows in runs.items():
        assert len(rows) == 20, f'{key} expected 20 rows, got {len(rows)}'
        assert [(r['file'], r['target']) for r in rows] == reference, f'{key} cohort mismatch'
        assert all(
            int(r['model_evaluations']) == 100 and abs(float(r['retained_fraction']) - 0.2) < 1e-6
            for r in rows
        ), f'{key} budget/retention mismatch'

    cols = ['gain', 'drop', 'runtime_s', 'peak_rss_mb', 'rss_increase_mb']
    means = {m: [float(np.mean([float(r[k]) for r in rows])) for k in cols] for m, rows in runs.items()}
    stds = {m: [float(np.std([float(r[k]) for r in rows], ddof=1)) for k in cols] for m, rows in runs.items()}

    cells = []
    for label, key in method_specs:
        row_cells = [label]
        for i in range(5):
            if i < 3:
                row_cells.append(f'{means[key][i]:.4f} ({stds[key][i]:.3f})')
            else:
                row_cells.append(f'{means[key][i]:.2f} ({stds[key][i]:.2f})')
        cells.append(row_cells)

    order_keys = [k for _, k in method_specs]
    winners = [
        (i + 1, int(np.argmax([means[k][i] for k in order_keys]) if i < 2 else np.argmin([means[k][i] for k in order_keys])) + 1)
        for i in range(5)
    ]
    table(
        [
            'Method',
            'Gain ↑<br/>Mean (SD)',
            'Drop ↑<br/>Mean (SD)',
            'Runtime (s) ↓<br/>Mean (SD)',
            'Peak RSS (MiB) ↓<br/>Mean (SD)',
            'RSS Rise (MiB) ↓<br/>Mean (SD)',
        ],
        cells, [104, 82, 82, 84, 80, 78], winners
    )
    text(
        '<b>Interpretation.</b> Adding 1D Temporal RISE provides a strong, realistic randomized-masking '
        'baseline that substantially outperforms LIME on both Gain (0.2852 vs. 0.1371) and Drop '
        '(0.7396 vs. 0.1919), and beats KernelSHAP on Gain (0.2852 vs. 0.0150). Under the matched '
        '100-query budget, <b>SPASHTA achieves the highest mean Gain (0.3204), highest mean Drop '
        '(0.8074), and fastest mean Runtime (0.5638 s — 1.46x faster than RISE, 1.49x faster than '
        'KernelSHAP, and 2.04x faster than LIME)</b> while remaining deterministic. LIME uses the '
        'lowest peak process RSS (355.32 MiB).'
    )
    text(
        '<b>Definitions &amp; Limits.</b> Gain = P(retained) - P(silence); Drop = P(original) - P(deleted), '
        'evaluated on the original predicted class. Masking-based Gain/Drop share occlusion assumptions; '
        'per-clip variance is substantial; the 20-clip CNN-BiGRU cohort comes from the historical split. '
        'Sources: results/xai_comparison/{spashta,rise,shap,lime}_per_sample.csv.',
        'SmallNote',
    )

    # =========================================================================
    # SECTION 03: CORRECTED THRESHOLD SENSITIVITY (4-MODEL + SE-RESNET)
    # =========================================================================
    STORY.append(PageBreak())
    text('03  Corrected Threshold Sensitivity Analysis', 'Heading2')
    text(
        'In the CODS 2026 submission, retained audio erroneously increased with threshold ratio '
        'because the perturbation window duration varied alongside the threshold. The corrected '
        'protocol holds the window fixed at <b>0.5 s</b> and stride at <b>0.1 s</b>, computes '
        '<b>one attribution map per clip</b>, and reuses it across thresholds '
        '(keep bin i iff I(i) &gt;= tau * max(I)).'
    )

    text('Four-Model Fixed-Map Threshold Sweep (16 Actor 7 Recordings, 2 per Emotion)', 'Heading3')
    four_rows = read_csv('results/threshold_four_models/summary_requested_tau.csv')
    model_labels = {
        'bigru': 'CNN-BiGRU-Attention',
        'cnn_lstm': 'Hybrid 1D-CNN-BiLSTM',
        'se_resnet': 'SE-ResNet-BiGRU-Attn',
        'indic': 'IndicWav2Vec-Hindi (mix)',
    }
    by_model = {}
    for r in four_rows:
        by_model.setdefault(r['model'], []).append(r)

    ret_table_rows = []
    full_four_rows = []
    for key in ('bigru', 'cnn_lstm', 'se_resnet', 'indic'):
        mrows = sorted(by_model[key], key=lambda x: float(x['threshold']))
        rets = [float(x['retained_pct']) for x in mrows]
        assert all(a >= b - 1e-9 for a, b in zip(rets, rets[1:])), f'Non-monotonic retention for {key}'
        ret_table_rows.append([model_labels[key]] + [f'{v:.2f}%' for v in rets])
        for x in mrows:
            full_four_rows.append([
                model_labels[key],
                f"{float(x['threshold']):.1f}",
                f"{float(x['retained_pct']):.2f}%",
                f"{float(x['gain']):.4f}",
                f"{float(x['drop']):.4f}",
                f"{float(x['target_preserved']) * 100:.1f}%",
            ])

    table(
        ['Classifier', 'tau = 0.2', 'tau = 0.4', 'tau = 0.6', 'tau = 0.8'],
        ret_table_rows, [190, 77, 77, 77, 77], compact=True
    )
    text(
        'Retained audio decreases monotonically with tau across <b>all four architectures</b>, '
        'fully resolving the CODS threshold contradiction. Detailed 4-model metrics:',
        'SmallNote',
    )
    table(
        ['Classifier', 'tau', 'Retained (%)', 'Gain', 'Drop', 'Label Kept'],
        full_four_rows, [160, 45, 78, 74, 74, 69], compact=True
    )

    text('SE-ResNet-BiGRU-Attention 5-Threshold Diagnostic (results/threshold_results.csv)', 'Heading3')
    se_rows = read_csv('results/threshold_results.csv')
    se_meta = read_json('results/threshold_run_metadata.json')
    assert se_meta['window_sec'] == 0.5 and se_meta['stride_sec'] == 0.1 and se_meta['recordings'] == 16
    se_cells = [
        [
            f"{float(r['Threshold']):.1f}",
            f"{float(r['Average Gain']):.4f}",
            f"{float(r['Average Drop']):.4f}",
            f"{float(r['Average Runtime (s)']):.4f}",
            f"{float(r['Selected Frames']):.2f}",
            f"{float(r['Audio Retained (%)']):.2f}%",
        ]
        for r in se_rows
    ]
    table(
        ['tau', 'Gain', 'Drop', 'Shared Runtime (s)', 'Selected Bins', 'Retained (%)'],
        se_cells, [55, 78, 78, 105, 92, 92], compact=True
    )

    # =========================================================================
    # SECTION 04: INPUT-PERTURBATION ROBUSTNESS ANALYSIS
    # =========================================================================
    STORY.append(PageBreak())
    text('04  Input-Perturbation Robustness Analysis', 'Heading2')
    text(
        'Replaces the trivial CODS deterministic repeatability test with realistic acoustic '
        'perturbations on 20 matching recordings (CNN-BiGRU-Attention, 260 perturbed inputs per '
        'method): additive Gaussian noise at 30/20/10 dB SNR (3 draws each), volume changes '
        '(-3/+3 dB), and time shifts (-100/+100 ms, realigned at the 100 ms bin scale). '
        '<i>Note:</i> SHAP here is GradientSHAP with heuristic temporal projection (unlike '
        'black-box KernelSHAP in Section 02).'
    )

    robustness = {}
    for label, folder in [('SPASHTA', 'robustness'), ('LIME', 'robustness_lime'), ('GradientSHAP', 'robustness_shap')]:
        data = read_csv(f'results/{folder}/per_sample.csv')
        assert len(data) == 260
        robustness[label] = data

    conditions = [
        ('noise', 30, 'Noise: 30 dB SNR'),
        ('noise', 20, 'Noise: 20 dB SNR'),
        ('noise', 10, 'Noise: 10 dB SNR'),
        ('gain', -3, 'Volume: -3 dB'),
        ('gain', 3, 'Volume: +3 dB'),
        ('shift', -100, 'Time shift: -100 ms'),
        ('shift', 100, 'Time shift: +100 ms'),
    ]

    for metric, title in [
        ('cosine', 'Cosine Similarity (higher is better)'),
        ('pearson', 'Pearson Correlation (higher is better)'),
        ('top20_iou', 'Top-20% Region IoU &amp; Classifier Prediction Preservation'),
    ]:
        text(title, 'Heading3')
        cells = []
        for kind, level, cond_label in conditions:
            vals = []
            for data in robustness.values():
                subset = [r for r in data if r['condition'] == kind and float(r['level']) == level]
                files = sorted({r['file'] for r in subset})
                per_clip = [
                    np.mean([float(r[metric]) for r in subset if r['file'] == f])
                    for f in files
                ]
                vals.append(float(np.mean(per_clip)))
            if metric == 'top20_iou':
                sp_sub = [r for r in robustness['SPASHTA'] if r['condition'] == kind and float(r['level']) == level]
                kept = sum(1 for r in sp_sub if str(r['prediction_preserved']).lower() == 'true')
                cells.append([cond_label] + [f'{v:.3f}' for v in vals] + [f'{kept}/{len(sp_sub)}'])
            else:
                cells.append([cond_label] + [f'{v:.3f}' for v in vals])

        if metric == 'top20_iou':
            table(
                ['Perturbation', 'SPASHTA', 'LIME', 'GradientSHAP', 'Label Kept'],
                cells, [155, 85, 85, 95, 80], [(3, i + 1) for i in range(7)], compact=True
            )
        else:
            table(
                ['Perturbation', 'SPASHTA', 'LIME', 'GradientSHAP'],
                cells, [185, 105, 105, 105], [(3, i + 1) for i in range(7)], compact=True
            )

    text(
        '<b>Interpretation.</b> SPASHTA achieves higher Top-20% IoU than LIME under every noise '
        'level (0.314 vs. 0.232 at 30 dB; 0.315 vs. 0.171 at 20 dB; 0.199 vs. 0.119 at 10 dB) and '
        'under time shifts (0.564/0.536 vs. 0.182/0.169). At 10 dB SNR, the classifier itself keeps '
        'its clean label on only 4/60 inputs, so explanation drift partly reflects genuine classifier '
        'instability. GradientSHAP\'s high overlap reflects its pooled-feature projection rather than '
        'native temporal sensitivity.',
        'SmallNote',
    )

    # =========================================================================
    # SECTION 05: VISUAL PLOTS & FIGURES
    # =========================================================================
    add_graphs(runs, method_specs, robustness, conditions)

    # =========================================================================
    # SECTION 06: CODS 2026 REVIEW TRACEABILITY SUMMARY
    # =========================================================================
    STORY.append(PageBreak())
    text('06  CODS 2026 Rejection Review Traceability (SPELLL 2027 Readiness)', 'Heading2')
    trace_rows = [
        ['Threshold contradiction (Table 3)', 'Fixed', '4-model fixed-map sweep (Section 03); monotonic retention verified.'],
        ['Missing RISE baseline &amp; unfair budgets', 'Fixed', '1D RISE added &amp; benchmarked at matched 100 queries, 20% retention (Section 02).'],
        ['Trivial stability = 1.0 test', 'Fixed', 'Replaced with 260-input noise/gain/shift robustness benchmark (Section 04).'],
        ['No modern pretrained speech models', 'Fixed (Val)', 'WavLM Base+ V1/V2 &amp; IndicWav2Vec-Hindi trained on speaker-disjoint split (Section 01).'],
        ['96.25% accuracy / dataset audit', 'Audited', '3,199 clips verified; BiGRU recomputed as 73.52%; Actor 1-6/7/8 split created.'],
        ['Missing hyperparameters', 'Fixed', '0.5 s window, 0.1 s stride, 62.5 ms smoothing, exact Gain/Drop documented.'],
        ['Open items before submission', 'Pending', 'Actor 8 unseen test score; 4-model waveform XAI run; Deletion/Insertion AUC; double-blind anonymization.'],
    ]
    table(
        ['CODS 2026 Review Point', 'Status', 'Evidence / Next Action'],
        [
            [Paragraph(a, STYLE['CellText']), Paragraph(f'<b>{b}</b>', STYLE['CellText']), Paragraph(c, STYLE['CellText'])]
            for a, b, c in trace_rows
        ],
        [155, 65, 290],
        compact=False,
        align_left_cols={0, 1, 2},
    )

    OUT_PRIMARY.parent.mkdir(parents=True, exist_ok=True)
    OUT_RESULTS.parent.mkdir(parents=True, exist_ok=True)

    def footer(canvas, doc):
        canvas.setFont('Helvetica', 8)
        canvas.setFillColor(colors.HexColor('#526572'))
        canvas.drawString(42, 24, 'SPASHTA | Post-CODS Experimental Results (SPELLL 2027) | ' + now.strftime('%d %B %Y'))
        canvas.drawRightString(570, 24, f'Page {doc.page}')

    SimpleDocTemplate(
        str(OUT_PRIMARY),
        pagesize=(612, 792),
        leftMargin=42,
        rightMargin=42,
        topMargin=36,
        bottomMargin=40,
        title='SPASHTA Combined Experimental Results Report (SPELLL 2027)',
    ).build(STORY, onFirstPage=footer, onLaterPages=footer)

    shutil.copy2(OUT_PRIMARY, OUT_RESULTS)

    manifest = {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in SOURCES}
    OUT_PRIMARY.with_suffix('.sources.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

    print('Saved:', OUT_PRIMARY)
    print('Saved:', OUT_RESULTS)
    print('Sources manifest:', OUT_PRIMARY.with_suffix('.sources.json'))


def add_graphs(runs, method_specs, robustness, conditions):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.size': 9.5, 'axes.spines.top': False, 'axes.spines.right': False})
    folder = ROOT / 'plots/results_report'
    folder.mkdir(parents=True, exist_ok=True)
    palette4 = ['#1f778c', '#d97b29', '#6c5b9e', '#4c9a6a']
    palette3 = ['#1f778c', '#d97b29', '#6c5b9e']

    # --- Plot 1: 4-Method XAI Comparison (incl. RISE) ---
    STORY.append(PageBreak())
    text('05  Visual Results &amp; Diagnostic Plots', 'Heading2')
    text('A. Matched 4-Explainer Benchmark (SPASHTA, RISE, KernelSHAP, LIME)', 'Heading3')
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.6))
    labels = ['SPASHTA', 'RISE (1D)', 'KernelSHAP', 'LIME']
    keys = [k for _, k in method_specs]
    for ax, metric, title, ylabel in zip(
        axes.flat,
        ['gain', 'drop', 'runtime_s', 'peak_rss_mb'],
        [
            'Confidence Gain (higher better)',
            'Confidence Drop (higher better)',
            'Explanation Runtime (lower better)',
            'Peak Process Memory (lower better)',
        ],
        ['Gain', 'Drop', 'Seconds', 'MiB'],
    ):
        values = [float(np.mean([float(r[metric]) for r in runs[k]])) for k in keys]
        bars = ax.bar(labels, values, color=palette4, width=0.58)
        ax.bar_label(bars, fmt='%.3f' if metric != 'peak_rss_mb' else '%.1f', padding=3, fontsize=8.5)
        ax.set(title=title, ylabel=ylabel)
        ax.set_ylim(min(0, min(values) * 1.2), max(values) * 1.25)
        ax.grid(axis='y', alpha=0.18)
        ax.set_axisbelow(True)
    fig.tight_layout(pad=1.8)
    xai_plot = folder / 'xai_comparison_with_rise.png'
    fig.savefig(xai_plot, dpi=200, bbox_inches='tight')
    plt.close(fig)
    embed_image(xai_plot, max_width=520, max_height=390)
    text(
        'Figure 1: Mean fidelity, runtime, and peak memory on 20 matching recordings (CNN-BiGRU, '
        '100 queries, 20% retention). RISE provides a competitive black-box masking baseline; '
        'SPASHTA leads on Gain, Drop, and Runtime.',
        'SmallNote',
    )

    # --- Plot 2: 4-Model Threshold Sweep & IndicWav2Vec Learning Curve ---
    STORY.append(PageBreak())
    text('B. Four-Model Corrected Threshold Sweep &amp; IndicWav2Vec Training', 'Heading3')
    four_plot = ROOT / 'results/threshold_four_models/threshold_comparison_four_models.png'
    if four_plot.exists():
        track('results/threshold_four_models/threshold_comparison_four_models.png')
        embed_image(four_plot, max_width=520, max_height=310)
        text(
            'Figure 2: Four-model fixed-map threshold sweep on 16 Actor 7 recordings '
            '(window = 0.5 s, stride = 0.1 s). Retention decreases monotonically across all models.',
            'SmallNote',
        )

    indic_curve = ROOT / 'models/indicwav2vec_weighted_control_seed42/learning_curve.png'
    if indic_curve.exists():
        track('models/indicwav2vec_weighted_control_seed42/learning_curve.png')
        embed_image(indic_curve, max_width=460, max_height=250)
        text(
            'Figure 3: IndicWav2Vec-Hindi learned layer-mix Macro F1 curve on Actor 7 validation '
            '(best checkpoint selected at epoch 3: 48.25% accuracy, 46.00% Macro F1).',
            'SmallNote',
        )

    # --- Plot 3: Input Robustness ---
    STORY.append(PageBreak())
    text('C. Input-Perturbation Robustness (SPASHTA vs. LIME vs. GradientSHAP)', 'Heading3')
    fig, axes = plt.subplots(3, 1, figsize=(10.0, 9.6))
    x = np.arange(len(conditions))
    width = 0.25
    xlabels = [
        'Noise\n30 dB', 'Noise\n20 dB', 'Noise\n10 dB',
        'Volume\n-3 dB', 'Volume\n+3 dB', 'Shift\n-100 ms', 'Shift\n+100 ms',
    ]
    for ax, metric, title in zip(
        axes,
        ['cosine', 'pearson', 'top20_iou'],
        ['Cosine Similarity', 'Pearson Correlation', 'Top-20% Region IoU'],
    ):
        for j, (name, data) in enumerate(robustness.items()):
            vals = []
            for kind, level, _ in conditions:
                subset = [r for r in data if r['condition'] == kind and float(r['level']) == level]
                files = sorted({r['file'] for r in subset})
                vals.append(float(np.mean([
                    np.mean([float(r[metric]) for r in subset if r['file'] == f])
                    for f in files
                ])))
            ax.bar(x + (j - 1) * width, vals, width, label=name, color=palette3[j])
        ax.set(
            title=title + ' (higher better)',
            ylabel='Similarity',
            xticks=x,
            xticklabels=xlabels,
            ylim=(-0.15 if metric != 'top20_iou' else 0.0, 1.12),
        )
        ax.axhline(0, color='#657580', linewidth=0.6)
        ax.grid(axis='y', alpha=0.18)
        ax.set_axisbelow(True)
    axes[0].legend(ncol=3, fontsize=9, loc='upper left')
    fig.tight_layout(pad=1.6)
    rob_plot = folder / 'robustness.png'
    fig.savefig(rob_plot, dpi=200, bbox_inches='tight')
    plt.close(fig)
    embed_image(rob_plot, max_width=515, max_height=610)
    text(
        'Figure 4: Mean attribution similarity across 260 perturbed inputs per method on 20 '
        'matching CNN-BiGRU recordings.',
        'SmallNote',
    )


if __name__ == '__main__':
    build()

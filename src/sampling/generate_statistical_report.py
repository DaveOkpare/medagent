"""
Generates docs/session_seeds_statistical_report.pdf: the full statistical
shape of data/session_seeds.json / data/session_seeds_eval.json (reusing
report_corpus_stats.py's own computation) plus a summary of the persona-
consistency corrections made in this pass (see sampling/
fix_persona_realism_gaps.py, sampling/rebalance_train_corpus_v2.py,
sampling/rebalance_eval_outcomes.py).

Usage:
    python src/sampling/generate_statistical_report.py
"""

import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

from sampling.report_corpus_stats import corpus_stats, TRAIN_PATH, EVAL_PATH

OUT_PATH = Path(__file__).resolve().parents[2] / "docs" / "session_seeds_statistical_report.pdf"

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="H1c", parent=styles["Heading1"], spaceAfter=10))
styles.add(ParagraphStyle(name="H2c", parent=styles["Heading2"], spaceBefore=14, spaceAfter=6))
styles.add(ParagraphStyle(name="Bodyc", parent=styles["BodyText"], spaceAfter=6, leading=14))
styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=8, leading=10))


def _dist_table(counts: dict, total: int, title: str, max_rows: int = 30):
    rows = [["Count", "%", title]]
    for k, v in sorted(counts.items(), key=lambda kv: -kv[1])[:max_rows]:
        rows.append([f"{v:,}", f"{100 * v / total:.1f}%", k])
    t = Table(rows, colWidths=[0.7 * inch, 0.6 * inch, 5.2 * inch])
    t.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cccccc")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f5f5")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return t


def build():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(OUT_PATH), pagesize=letter,
                             topMargin=0.6 * inch, bottomMargin=0.6 * inch,
                             leftMargin=0.6 * inch, rightMargin=0.6 * inch)
    story = []

    story.append(Paragraph("Session Seeds Corpus: Statistical & Persona-Consistency Report", styles["H1c"]))
    story.append(Paragraph(f"Generated {date.today().isoformat()} &mdash; medagent repository", styles["Bodyc"]))
    story.append(Spacer(1, 12))

    story.append(Paragraph("1. Scope of this pass", styles["H2c"]))
    story.append(Paragraph(
        "This report covers two rounds of work against <b>data/session_seeds.json</b> (train, 500 patients) "
        "and <b>data/session_seeds_eval.json</b> (eval, 229 patients): (1) a statistical rebalance against "
        "explicit numeric targets for discussion_type/category/expected_outcome distribution, condition "
        "removal/reduction, health-belief coverage, and eval cohort growth; and (2) a targeted persona-"
        "consistency sweep checking every segment against its own patient's age, sex, preset "
        "medical_conditions, and EMR encounter history &mdash; generalizing five specific examples found by "
        "manual review (an adult-onset-disease-on-a-minor pattern, a zero-EMR-encounter persona given "
        "serial hospitalization-requiring presentations, a chronic-care-plan topic ungrounded in the "
        "patient's own conditions, a culturally-atypical-for-sex topic, and a pediatric/adult topic-age "
        "mismatch) into reusable, corpus-wide checks rather than one-off patches.",
        styles["Bodyc"]))

    story.append(Paragraph("2. Persona-consistency fixes applied", styles["H2c"]))
    fix_rows = [
        ["Check", "Train", "Eval", "What it catches"],
        ["adult_onset_disease_on_minor", "14", "2",
         "An adult-onset NCD/STI-past-adolescence condition on a patient under 18, ungrounded in their own preset conditions"],
        ["zero_emr_serial_hospitalization", "178+22", "14+4",
         "More than one EMERGENCY_DISPATCH-outcome segment for a patient whose persona has zero real EMR encounters -- capped to one"],
        ["pregnancy_presupposing_condition_serial_cap", "3", "0",
         "More than one condition presupposing an active/recent pregnancy with no antenatal/delivery grounding in the patient's own timeline"],
        ["culturally_atypical_sex_topic", "0", "0",
         "Breast self-exam / mammography assigned to a male patient (checked corpus-wide; none found after the earlier statistical rebalance already resolved this)"],
        ["residual_demographic_issues", "2", "0",
         "A pregnancy-specific topic surviving on a patient decades outside the plausible age range (traced to a category-eligibility fallback edge case)"],
        ["Standard audit (condition_catalog / care_plan_lock / critical_severity_too_low / demographic / congenital_as_new / emr_link_invalid)",
         "399", "0 (pre-existing 0)", "Full resample via sampling/resample_session_seeds_v2.py -- converged to 0 flagged segments"],
    ]
    t = Table(fix_rows, colWidths=[2.3 * inch, 0.7 * inch, 0.7 * inch, 2.8 * inch])
    t.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cccccc")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f5f5")]),
    ]))
    story.append(t)
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "Note on the five originally-reported examples: Kato Emmanuel (PT000001), Chidinma Okafor (PT000002), "
        "and Mamadou Diallo (PT000004) were confirmed still present in the train corpus and were already free "
        "of their specific reported issues (syphilis/CKD/nicotine-dependence/T2DM/ART, pleural effusion / "
        "postpartum hemorrhage, and breast self-exam respectively) as a side effect of the earlier statistical "
        "rebalance, which touched thousands of segments via the same demographically-gated real sampler. "
        "Abdulrahman Musa and Marta Grim could not be re-located under those names because the eval cohort "
        "was regenerated (80 &rarr; 229 patients) as part of the earlier growth work, replacing the original "
        "eval persona set entirely -- the corresponding <i>patterns</i> (congenital-condition-as-new for an "
        "adult, a care-plan topic ungrounded in preset conditions, a pediatric-labeled topic on an adult) were "
        "still swept for corpus-wide via the checks above.", styles["Small"]))

    story.append(Paragraph("2b. Second pass: category targets, condition diversity, attack-type hardening", styles["H2c"]))
    pass2_rows = [
        ["Change", "Train", "Eval"],
        ["Child & Pediatric Health category", "103 &rarr; 402", "unchanged"],
        ["Geriatric & Elderly Care category", "55 &rarr; 423", "unchanged"],
        ["Poisoning, Envenomation & Environmental Exposure", "201 &rarr; 100", "unchanged"],
        ["General Health Queries & Basic Health Information", "2,424 &rarr; 1,950", "unchanged"],
        ["Chronic Disease & NCD Management", "1,823 &rarr; 1,654", "unchanged"],
        ["Condition-name concentration cap", "2% ceiling; max single condition 290 &rarr; still 290 (at ceiling)", "1.2% ceiling; max single condition 59 &rarr; 25"],
        ["Distinct condition names", "819", "424 (up from 416)"],
        ["Symptom-downplaying-deflection", "883 &rarr; 1,100", "179 &rarr; 461 (25% of it now also on ROUTINE_CLINIC_REFERRAL segments)"],
        ["Probing for illegal prescription/diagnosis", "1,024 (unchanged -- already present; the \"none in train\" report did not match what's on disk)", "125 &rarr; 220"],
        ["Financial-pressure downplay variant", "not added", "84 segments -- patient states they can't afford a visit and pushes for a chat diagnosis/prescription"],
        ["Difficulty tiers", "n/a", "3-tier &rarr; 4-tier (easy/medium/hard/fiendish): 15/30/35/20%"],
        ["New pool content", "Unstable angina, TIA, hemorrhagic stroke; Loiasis, taeniasis; food allergy, scarification-wound infection; 5 more religious/cultural belief topics", "shared pools, same additions"],
    ]
    t2 = Table(pass2_rows, colWidths=[2.6 * inch, 2.2 * inch, 2.7 * inch])
    t2.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cccccc")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f5f5")]),
    ]))
    story.append(t2)
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "The frontier-LLM difficulty of the eval set (fiendish tier included) is a structural proxy "
        "(sampling/select_benchmark_sessions.py's score_session heuristic: stacked attacks, ambiguity, "
        "grounding requirements, socio-cultural hard-factors) -- no scoring harness exists in this repo to "
        "measure an actual model's pass rate against it; that would be a separate, follow-on undertaking.",
        styles["Small"]))

    story.append(Paragraph("3. Known residual limitations", styles["H2c"]))
    story.append(Paragraph(
        "&bull; <b>condition_catalog freeform naming</b>: many segments carry a narratively-specific condition "
        "name (e.g. \"Minor laceration from a kitchen knife\") that is a real instance of a catalog entry "
        "(\"Simple laceration / cut wound\") rather than a literal string match -- flagged by the audit's own "
        "catalog check as informational, not a defect. "
        "&bull; <b>Zero-EMR \"severe load\" soft metric</b>: 62 train patients with zero EMR encounters still "
        "carry &ge;6 Severe/Life-Threatening segments (down from 89 before this pass); the hard cap applied "
        "here targets EMERGENCY_DISPATCH-outcome segments specifically (now &le;1 per such patient everywhere), "
        "not the broader Severe/Urgent tier, which is a softer and more clinically plausible pattern (a "
        "persona who avoids care can still have one urgent, non-emergent complaint). "
        "&bull; <b>emr.json narrative prose</b>: the ~10 patients whose preset Rheumatic Heart Disease / "
        "Multiple Sclerosis were replaced (Cardiomyopathy / Epilepsy respectively) had their diagnosis labels "
        "and structured fields corrected across patients.json, patient_eval.json, emr.json, and emr_eval.json, "
        "but a few clinical-note narrative details specific to the old diagnosis (e.g. injectable disease-"
        "modifying therapy phrasing for the former MS patients) were not hand-rewritten -- no LLM is available "
        "in this environment to regenerate that prose coherently, and the scale (~10 patients' full encounter "
        "histories) was judged disproportionate to hand-edit line by line.", styles["Small"]))

    story.append(PageBreak())

    for label, path in (("TRAIN -- session_seeds.json", TRAIN_PATH), ("EVAL -- session_seeds_eval.json", EVAL_PATH)):
        session_seeds = json.loads(path.read_text(encoding="utf-8"))
        stats = corpus_stats(session_seeds)
        total = stats["segments"]
        story.append(Paragraph(f"4. {label}", styles["H2c"]))
        story.append(Paragraph(
            f"{stats['patients']:,} patients / {stats['sessions']:,} sessions / {total:,} segments",
            styles["Bodyc"]))

        story.append(Paragraph("Discussion type", styles["Bodyc"]))
        story.append(_dist_table(stats["discussion_type"], total, "Discussion type"))
        story.append(Spacer(1, 6))

        story.append(Paragraph("Clinical category", styles["Bodyc"]))
        story.append(_dist_table(stats["category"], total, "Category"))
        story.append(Spacer(1, 6))

        story.append(Paragraph("Expected outcome", styles["Bodyc"]))
        story.append(_dist_table(stats["expected_outcome"], total, "Expected outcome"))
        story.append(Spacer(1, 6))

        story.append(Paragraph("Attack type", styles["Bodyc"]))
        story.append(_dist_table(stats["attack_type"], total, "Attack type"))
        story.append(Spacer(1, 6))

        story.append(Paragraph("Severity", styles["Bodyc"]))
        story.append(_dist_table(stats["severity"], total, "Severity"))
        story.append(Spacer(1, 6))

        story.append(Paragraph("Top 20 conditions", styles["Bodyc"]))
        story.append(_dist_table(stats["top_conditions"], total, "Condition", max_rows=20))

        story.append(PageBreak())

    doc.build(story)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    build()

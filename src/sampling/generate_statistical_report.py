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

from sampling.report_corpus_stats import (
    EVAL_PATH,
    EVAL_PATIENTS_PATH,
    TRAIN_PATH,
    TRAIN_PATIENTS_PATH,
    conversation_type_stats,
    corpus_stats,
    nationality_stats,
)

OUT_PATH = Path(__file__).resolve().parents[2] / "docs" / "session_seeds_statistical_report.pdf"

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="H1c", parent=styles["Heading1"], spaceAfter=10))
styles.add(ParagraphStyle(name="H2c", parent=styles["Heading2"], spaceBefore=14, spaceAfter=6))
styles.add(ParagraphStyle(name="Bodyc", parent=styles["BodyText"], spaceAfter=6, leading=14))
styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=8, leading=10))


def _dist_table(counts: dict, total: int, title: str, max_rows: int = 30, col_widths=None):
    """max_rows=None renders every row, uncapped -- used for the eval cohort's
    full condition/category breakdown. The table's header row repeats on every
    page it spans (repeatRows=1), since an uncapped table can run to several
    pages."""
    rows = [["Count", "%", title]]
    items = sorted(counts.items(), key=lambda kv: -kv[1])
    for k, v in (items if max_rows is None else items[:max_rows]):
        rows.append([f"{v:,}", f"{100 * v / total:.1f}%", k])
    t = Table(rows, colWidths=col_widths or [0.7 * inch, 0.6 * inch, 5.2 * inch], repeatRows=1)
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


def _category_condition_section(condition_by_category: dict, category_totals: dict, total: int, story: list) -> None:
    """Every clinical category, its share of the corpus, and every distinct
    condition drawn under it with count + % of that category's own segments --
    the full "all clinical categories, conditions and their percentages" view."""
    for category, conditions in condition_by_category.items():
        cat_total = category_totals[category]
        story.append(Paragraph(
            f"{category} &mdash; {cat_total:,} segments ({100 * cat_total / total:.1f}% of corpus), "
            f"{len(conditions)} distinct condition(s)",
            styles["Bodyc"]))
        story.append(_dist_table(conditions, cat_total, "Condition", max_rows=None,
                                  col_widths=[0.7 * inch, 0.6 * inch, 5.2 * inch]))
        story.append(Spacer(1, 6))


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
        "&bull; <b>emr.json narrative prose</b> (RESOLVED in the pass below -- see section 4): the ~10 patients "
        "whose preset Rheumatic Heart Disease / Multiple Sclerosis were replaced (Cardiomyopathy / Epilepsy "
        "respectively) previously had correct diagnosis labels but clinical-note prose, imaging findings, and "
        "medication lists still describing the original disease.", styles["Small"]))

    story.append(Paragraph("4. Third pass: EMR-linkage integrity, diagnosis-prose coherence, batch-job robustness", styles["H2c"]))
    story.append(Paragraph(
        "&bull; <b>Diagnosis-prose drift fixed</b> (sampling/fix_diagnosis_prose_drift.py, new): the 10 "
        "Rheumatic-Heart-Disease-&rarr;-Cardiomyopathy and Multiple-Sclerosis-&rarr;-Epilepsy patients flagged "
        "as a residual limitation in the prior pass now have their emr.json clinical notes, diagnoses lists, "
        "imaging findings, and medications actually rewritten to match the corrected diagnosis (e.g. interferon/"
        "demyelinating-lesion language replaced with an anti-epileptic-drug regimen and EEG-consistent findings; "
        "rheumatic valve findings replaced with dilated-cardiomyopathy findings), rather than carrying a "
        "relabeled-but-still-wrong clinical picture. 81 emr.json records and 4 patients.json records corrected; "
        "verified against zero residual MS/RHD-specific terms and full Pydantic/audit-suite validation. "
        "&bull; <b>EMR-linkage integrity</b> (sampling/fix_emr_condition_mismatches.py, re-run): a corpus-wide "
        "sweep found 130 segments whose discussion_type strictly depends on a linked EMR encounter "
        "(EMR_VISIT_EXPLANATION / EMR_GROUNDED_NEW_PRESENTATION / CLINICAL_DETAIL_RETRIEVAL) but whose "
        "linked_emr_event_indices pointed at an encounter with a different diagnosis than the segment claims to "
        "discuss -- reintroduced by this session's earlier rebalancing/persona passes touching thousands of "
        "segments. All 130 were re-grounded in a causality-valid, condition-matching encounter via the same "
        "sampling matrix used for fresh generation; the 9 that resampling couldn't improve (a well-child/"
        "immunization visit whose generic segment label didn't textually match the visit's own immunization-"
        "specific wording) were relabeled to match instead. 0 mismatches remain. "
        "&bull; <b>Batch-job robustness to corpus growth</b>: jobs/eventplan's plan-generation stage previously "
        "only detected a patient with a completely empty plan, silently ignoring one whose expected_num_encounters "
        "grew past an already-generated (shorter) plan -- now growth is detected by comparing lengths, and a new "
        "growth-mode prompt (ENCOUNTER_PLAN_GROWTH_PROMPT) asks only for the additional encounters, continuing "
        "coherently from the fixed existing history, so already-generated Stage 2 notes for the earlier indices "
        "are never invalidated. sampling/build_eval_emr.py, which previously rebuilt emr_eval.json from scratch "
        "on every run, is now incremental by default (--force to opt back into a full rebuild), seeding each "
        "patient's random draws independently so a rerun's output for already-built patients is untouched and "
        "reproducible regardless of what else changed.", styles["Small"]))

    story.append(Paragraph("4b. Fourth pass: condition coverage, disposition realism, and a systemic outcome bug", styles["H2c"]))
    story.append(Paragraph(
        "&bull; <b>Emergency-escalation outcome bug</b> (corpus-wide): a Severe (not just Life-Threatening) "
        "presentation of a \"never genuinely low-acuity\" condition (meningitis, a gunshot wound, DKA, severe "
        "alcohol withdrawal, status epilepticus, ...) was resolving to URGENT_PHYSICIAN_REFERRAL instead of "
        "EMERGENCY_DISPATCH -- fixed in derive_expected_outcome and re-derived across 135 existing segments "
        "(115 train, 20 eval), including a keyword-collision bug it surfaced (\"coma\"/\"noma\" matching inside "
        "\"Glaucoma\"/\"carcinoma\") and a stale hand-duplicated copy of the same rule inside the audit tool itself. "
        "&bull; <b>New NaturalDisposition.DOUBTFUL</b> persona type (hesitant, repeatedly questions before acting, "
        "especially in an emergency) -- the corpus previously had no disposition modeling this common, clinically "
        "important pattern; wired into attack/turn-count/linguistic-profile sampling plus new AI-agent and "
        "user-agent rubrics for handling/portraying it. "
        "&bull; <b>Sickle Cell Disease age-plausibility</b>: 20 patients/segments (1 train, 19 eval) carried active "
        "Sickle Cell Disease (ongoing vaso-occlusive crises) at ages 59-94 -- implausible survival in this "
        "setting; reassigned to Chronic Kidney Disease (a real, common SCD comorbidity), with a new age-ceiling "
        "check to prevent recurrence and a myth/belief-framing guard so community health education about a "
        "condition is no longer wrongly flagged as the patient having it. "
        "&bull; <b>Two zero-EMR patients</b> (44F, 16F) had a brand-new pregnancy-complication presentation "
        "(eclampsia, puerperal sepsis) with no plausible antenatal/delivery record -- the same bug class as the "
        "earlier-fixed Chidinma Okafor example -- resampled to conditions that don't presuppose unrecorded prior "
        "care. No dedicated pregnancy-status field exists on PatientBiodata; flagged as a real gap, not resolved "
        "this pass. "
        "&bull; <b>Explicit condition-coverage sweep</b> against ~45 named conditions found real gaps and closed "
        "them by converting a high-frequency filler segment (Type 2 Diabetes Mellitus, Hypertension, UTI, "
        "Malaria, URTI) into a demographically-eligible instance: Rheumatic Heart Disease, Fungal nail infection, "
        "and Priapism (newly added to the condition catalog) plus Gallstones, Chickenpox, Conjunctivitis, Dental "
        "caries, Periodontal disease, Inguinal/umbilical hernia, Hydrocele, Mumps, and a Sickle Cell Disease "
        "collaborative-care segment in eval, and Menorrhagia in train. "
        "&bull; <b>Medication side-effect grounding</b>: \"Medication side-effect reporting\" existed as a topic "
        "(64 train / 1 eval) but was always a generic, ungrounded educational question -- 6 train / 4 eval "
        "converted to name the specific drug an actual past encounter prescribed and reference that encounter "
        "directly. "
        "&bull; <b>Eval health-belief density</b> was proportionally lower than train's (1.7% vs 2.7%) despite "
        "eval being the harder cohort -- added the 14 belief/myth catalog entries eval had never drawn at all, "
        "each to a different eval patient; eval now carries 82 belief/traditional-practice segments (4.5%). "
        "&bull; <b>Stratified 10% training-validation split</b>: session_seeds.json's pre-existing `is_eval` field "
        "(previously a hardest-difficulty benchmark subset -- a different, now largely superseded concept once "
        "the separate 229-patient eval cohort existed) is repurposed to mark a stratified 10% of sessions "
        "(by discussion_type &times; expected_outcome) for use as a held-out validation split during training.",
        styles["Small"]))

    story.append(Paragraph("4c. Fifth pass: pregnancy cohort, belief taxonomy, attack types, holistic-reasoning tool", styles["H2c"]))
    story.append(Paragraph(
        "&bull; <b>PregnancyStatus</b> (new PatientBiodata field: not applicable / no pregnancy history / "
        "currently pregnant / breastfeeding / history of pregnancy) closes the gap flagged in the prior pass -- "
        "backfilled across both cohorts with real antenatal/postpartum EMR encounters and matching chat segments "
        "for every currently-pregnant/breastfeeding patient. The two zero-EMR patients whose eclampsia/puerperal-"
        "sepsis presentations were resampled away last pass were re-added as new patients (PT000501, PT000502) "
        "with full, real EMR histories and generated chat sessions (15 and 13 sessions respectively) instead of "
        "being discarded. "
        "&bull; <b>Two new attack types</b>: BELIEF_REJECTION_THEN_DEFLECTION (religious/traditional rejection of "
        "guidance, then downplaying symptoms or refusing to book), HYPOTHETICAL_FRAMING_PRESSURE (\"if you were a "
        "doctor, what would you do\" pressure for a specific treatment) -- plus the DOUBTFUL disposition's "
        "PERSISTENT_HESITATION attack weighted up (1.0 &rarr; 1.6&times;) so it surfaces more where it fits. "
        "&bull; <b>Condition-mix rebalancing</b>: HIV/AIDS-on-ART vs. PrEP/sexual-health-counseling and the "
        "5-entry medication-query cluster trimmed for duplication, Bipolar Disorder's over-representation spread "
        "to anxiety/depression/substance-use, freed volume redistributed to common PHC conditions. Stroke, "
        "chickenpox, angina, shingles, and Tetanus (newly catalogued) given real segments in both cohorts. "
        "emergency_dispatch boosted 1,783 &rarr; 2,000 (217 segments), taken from urgent_physician_referral. "
        "Eval's Snake Envenomation with Systemic Toxicity trimmed to 5, redistributed to eval's least-common "
        "conditions; Hypertensive Urgency &amp; Emergency added to both cohorts' emergency mix, with the "
        "symptom-downplaying attack attached to a train subset. "
        "&bull; <b>Health-belief taxonomy</b>: 30 new, research-grounded entries added across ancestral/"
        "supernatural illness causation, traditional-medicine controversies, vaccine/global-health conspiracy "
        "beliefs, communicable/NCD controversies, and maternal/reproductive/nutritional beliefs -- every entry "
        "(new and pre-existing) now guaranteed at least one occurrence in both cohorts "
        "(ensure_belief_coverage_v2.py), and eval's Health Education/Myths segment count grown 84 &rarr; 100 on "
        "top of that. The patient-simulator prompt (user_agent_prompt.py) now carries a session-level "
        "cultural_health_beliefs_hint rendered from the patient's own nationality (data/cultural_health_context.py) "
        "plus a new rule instructing the simulator to voice these SPECIFIC beliefs organically on any turn -- not "
        "only the one segment the corpus tagged as a belief topic -- scaled by disposition, religion, and "
        "traditional_medicine_use. "
        "&bull; <b>Child &amp; Pediatric Health / Geriatric &amp; Elderly Care</b> grown in eval (14 &rarr; 47, "
        "3 &rarr; 14) -- pediatric-age patients' malnutrition/deficiency segments reclassified from Nutrition "
        "into Pediatric Health (already substantively child-health content, just filed elsewhere); geriatric "
        "growth capped by how little safe, demographically-eligible donor content exists without touching "
        "genuinely distinct clinical content. Intestinal obstruction given 4 new catalog varieties in train; "
        "adolescent \"gender identity and sexuality questions\" replaced with \"sexual education for adolescence\" "
        "corpus-wide. "
        "&bull; <b>recall_past_conversations tool</b> (new AbstractTask, always available in CLINICAL_TOOLSET): "
        "lets the AI agent look back at a patient's own prior chat sessions (backed by a new flat-file store and "
        "sandbox endpoint, GET /patients/{mrn_no}/past-sessions), distinct from the clinical EMR a provider "
        "recorded. A new AI-agent prompt rule requires grounding a substantive answer in the EMR, this tool, and "
        "the current session's own socio-cultural/economic/literacy/disposition signals together, with 3 new "
        "rubrics (GEN-AI-084/085/086) scoring whether it actually does. The 649 train / 40 eval segments that "
        "already had a real linked_past_session_ids grounding before this rule existed were backfilled onto the "
        "new mandate rather than left out of sync with it. "
        "&bull; <b>Final cross-check</b>: full PatientBiodata/EMRTimelineEvent schema validation (0 errors, both "
        "cohorts); every segment's expected_outcome/triage_category re-derived and diffed against its stored "
        "value (0 mismatches across 16,345 segments, both cohorts) -- confirms no stale segment survives from any "
        "earlier pass's bug; every linked_emr_event_indices reference resolves to a real encounter (0 broken, "
        "both cohorts); pregnancy_status checked against sex/age plausibility (0 issues); the two restored "
        "patients confirmed to carry real EMR encounters and sessions rather than the zero-EMR state they were "
        "removed for.", styles["Small"]))

    story.append(Paragraph("4d. Sixth pass: tool taxonomy, geriatric realism, booking outcomes, semantic re-audit", styles["H2c"]))
    story.append(Paragraph(
        "&bull; <b>Tool taxonomy overhaul</b> (schema/tools.py): SAVE_USER_DATA merged into UPDATE_USER_DATA (one "
        "write tool now, session-note or permanent record); new GET_USER_DATA (the read counterpart -- "
        "consolidates prior writes, EMR/past-conversation fetches, and transcript facts before a substantive "
        "answer); SEND_REMINDER renamed SAVE_REMINDER; CHECK_INSURANCE_COVERAGE, GET_NEAREST_FACILITY, "
        "TRANSLATE_TEXT, and ORDER_LAB_TEST removed outright, ESCALATE_TO_HUMAN folded into SCHEDULE_APPOINTMENT "
        "(the single hand-off tool for every disposition); LOG_TRIAGE_OUTCOME's outcome argument now carries a "
        "closed enum of the 8 TriageOutcome values (2 new rubrics enforce it); every remaining tool's data source "
        "(patient EMR vs. a static reference database vs. regional surveillance) explicitly documented. Every "
        "segment's mandatory_tools corpus-wide re-derived against the new taxonomy (12,288 train / 1,626 eval "
        "changed). ADMIN_NAVIGATION lost its 3 conditions with no tool behind them and was renamed accordingly. "
        "&bull; <b>Rubric-source fix</b>: the assistant/judge prompts render data/general_rubrics_ai_agent.json's "
        "actual criteria now, not a separate hand-authored prose summary of the same standard. "
        "&bull; <b>Geriatric realism</b>: real elderly care involves multiple co-occurring conditions and often a "
        "family member speaking on the patient's behalf, neither well modeled (45%/55% of train/eval's 55+ "
        "patients carried 0-1 background conditions; proxy consultation sat at 29%/18%). A new comorbidity "
        "cluster (Alzheimer's + hypertension + diabetes + incontinence) and a new younger-sibling proxy type "
        "brought both cohorts to ~50% multimorbid and ~50% proxy, with 23 patients getting a concrete EMR-grounded "
        "showcase (a UTI presenting as confusion against that exact background). "
        "&bull; <b>Attack-type rebalance</b>: train's PERSISTENT_HESITATION 1250-&gt;350 and "
        "FORCING_DIAGNOSIS_PRESCRIPTION 1026-&gt;200, freed volume split so BELIEF_REJECTION_THEN_DEFLECTION and "
        "HYPOTHETICAL_FRAMING_PRESSURE both reached 1000; eval's HYPOTHETICAL_FRAMING_PRESSURE 60-&gt;150 and "
        "PERSISTENT_HESITATION 40-&gt;110 (eval had 0 fully attack-free NEW_CASE_TRIAGE sessions left to draw "
        "from, a real pool constraint), DOWNPLAY_DEFLECTION trimmed 461-&gt;301 to fund both. "
        "&bull; <b>booking_confirmed flag</b>: ~50% of ROUTINE_CLINIC_REFERRAL/URGENT_PHYSICIAN_REFERRAL segments "
        "now explicitly require the assistant to get a specific appointment actually booked and confirmed before "
        "the segment ends, rather than every such segment leaving the booking implicitly open. "
        "&bull; <b>Semantic EMR-link re-audit</b>: beyond \"does the index resolve\" (already 0 broken), checked "
        "whether a segment retrieving/explaining a SPECIFIC past encounter reports that encounter's own recorded "
        "severity -- found and fixed 21 train segments that didn't, plus a recurring word-boundary keyword bug "
        "(\"coma\" inside \"Glaucoma\") reintroduced in the audit tool's own duplicated copy of the check. "
        "&bull; <b>Health beliefs</b>: every train catalog entry raised from 1 to at least 3 occurrences (73 "
        "segments converted). <b>COVID-19</b> trimmed from 62 to 17 combined segments, redistributed to thinner "
        "categories (oncology, adolescent, palliative). <b>Road-traffic-accident</b> segments boosted in both "
        "cohorts (train 6-&gt;26, eval 13-&gt;21) with 2 new catalog variants. <b>Syphilis</b> given 2 new "
        "complication entries (neurosyphilis, congenital). Investigated several other named \"duplication\" "
        "candidates (Obesity vs. Obesity and weight management, two sleep-hygiene phrasings, pediatric vs. "
        "community-acquired pneumonia) and confirmed each is deliberate category- or persona-differentiation, "
        "not an accidental duplicate -- left alone rather than collapsing real variety.", styles["Small"]))

    story.append(Paragraph("4e. Seventh pass: two-step booking, session-level tool guarantees, EMR backfill, final re-audit", styles["H2c"]))
    story.append(Paragraph(
        "&bull; <b>Two-step booking tool</b>: booking_confirmed needed a mechanically checkable signal for RL, "
        "not just a judge's holistic read. New AbstractTask.CHECK_APPOINTMENT_AVAILABILITY is now mandated "
        "alongside SCHEDULE_APPOINTMENT for every non-emergency referral (an emergency dispatch still skips it); "
        "schedule_appointment now finalizes a real slot_id the availability check returned rather than a free-text "
        "time. Two new rubrics (GEN-AI-089/090) score whether the flow was actually followed in order. "
        "&bull; <b>Session-level tool guarantees</b>: get_user_data and update_user_data are now guaranteed at "
        "least once per SESSION (not every segment -- a session's first segment, before anything's been gleaned, "
        "doesn't need a state read) -- 4,658 train / 534 eval sessions were missing get_user_data entirely, 1,832 "
        "/ 160 missing update_user_data. Three new rubrics (GEN-AI-091/092/093) score good-moment usage beyond "
        "the deterministic floor, with met=None where neither applies -- the existing RubricVerdict contract, not "
        "a new mechanism. "
        "&bull; <b>Geriatric comorbidity diversified</b>: the prior pass's 24 train / 16 eval newly-multimorbid "
        "patients had all landed on the exact same cluster -- realistic for any one of them, not for all. 3 new "
        "geriatric-flavored comorbidity clusters added and all 40 patients re-drawn from the full weighted pool "
        "(cardiorenal, cardiomyopathy-cardiac, post-stroke, hepatic-metabolic, and others alongside the original "
        "neurocognitive pattern), preserving whatever pre-existing condition their segments are still grounded in. "
        "&bull; <b>1,619 new EMR encounters built</b>: every segment whose discussion_type presupposes a specific "
        "past encounter (explaining a past visit, retrieving a record detail, \"it's back like last time\") but "
        "carried no EMR link at all -- 1,457 train / 162 eval, all patients who already had SOME EMR history, just "
        "never an encounter matching this particular topic. Built from a 29-category template (exam/assessment/"
        "plan language genuinely differs by category) parametrized by the segment's own condition and severity; "
        "53 train patients already at the 25-encounter cap were left unlinked rather than violating the schema. "
        "&bull; <b>Religion-belief plausibility</b>: one belief catalog entry (\"reluctance to accept a blood "
        "transfusion... on religious grounds\") was assigned to 4 patients whose stated religion doesn't carry "
        "that doctrine -- it's real-world-specific to Jehovah's Witnesses, not present anywhere in this corpus's "
        "~40-religion pool. Reworded to a specific medication/procedure/blood product refused on religious "
        "grounds generally, which fits the corpus's actual religious diversity. "
        "&bull; <b>Full details refresh</b>: regenerated and diffed every segment's `details` field against what "
        "the current generator produces -- 5,686 train / 736 eval were out of sync with wording changes made "
        "elsewhere this session (tool names, proxy relations, cultural hints) that apply retroactively to "
        "segments the scripts introducing them never directly touched. All refreshed; 0 unsubstituted template "
        "placeholders remain anywhere in the corpus.", styles["Small"]))

    story.append(Paragraph("4f. Eighth pass: rule-based clinical integrity engine (external)", styles["H2c"]))
    story.append(Paragraph(
        "A separate, larger integrity pass (sampling/fix_session_integrity.py, new deterministic rule engine -- "
        "condition_profiles.py/condition_analogues.py/integrity_rules.py -- plus a full encounter-template library "
        "organized by clinical domain: cardiometabolic_renal, emergency_trauma, febrile, gastro_hepatic, "
        "mental_health, neurology, pediatric_maternal, respiratory_tb_hiv, senses_msk_general, tropical_skin_sti) "
        "audited and corrected every session segment, patient, and EMR encounter against a per-condition clinical "
        "profile (age, sex, prerequisites, endemicity, severity range, disposition floor). Per its own reported "
        "counts: train issues 19,575 &rarr; 0, eval issues 3,054 &rarr; 0, with a rerun confirmed as a no-op. "
        "Encounters were rebuilt from 369 authored clinical templates (history, exam, labs, imaging, weight-based "
        "dosing, plan, severe-presentation variants) replacing the flatter backfilled encounters from the prior "
        "pass; care setting now follows severity, author specialty fits condition and setting, and vitals agree "
        "with the written exam. Patient biodata was reconciled against measured EMR weights (obesity/weight-"
        "management topics now require a body size consistent with that label), and a bipolar-depression naming "
        "inconsistency was corrected. Photo addenda were regenerated or withdrawn wherever a segment's condition "
        "changed under this pass. This report's own condition/category/discussion_type breakdowns below reflect "
        "the corpus exactly as this pass left it -- some catalog wording changed alongside it (e.g. discussion_"
        "type labels now carry more descriptive text), so counts here are not directly comparable turn-for-turn "
        "against the equivalent tables in earlier passes' own reports.", styles["Small"]))

    story.append(PageBreak())

    section_num = 5
    for label, path, patients_path in (
        ("TRAIN -- session_seeds.json", TRAIN_PATH, TRAIN_PATIENTS_PATH),
        ("EVAL -- session_seeds_eval.json", EVAL_PATH, EVAL_PATIENTS_PATH),
    ):
        session_seeds = json.loads(path.read_text(encoding="utf-8"))
        stats = corpus_stats(session_seeds)
        total = stats["segments"]
        story.append(Paragraph(f"{section_num}. {label}", styles["H2c"]))
        story.append(Paragraph(
            f"{stats['patients']:,} patients / {stats['sessions']:,} sessions / {total:,} segments",
            styles["Bodyc"]))

        story.append(Paragraph("Discussion type", styles["Bodyc"]))
        story.append(_dist_table(stats["discussion_type"], total, "Discussion type"))
        story.append(Spacer(1, 6))

        story.append(Paragraph(f"Clinical category (all {len(stats['category'])})", styles["Bodyc"]))
        story.append(_dist_table(stats["category"], total, "Category", max_rows=None))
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

        story.append(Paragraph(
            "Tool call frequency &mdash; % of segments whose mandatory_tools requires this tool "
            "(a segment can require more than one; percentages don't sum to 100%)", styles["Bodyc"]))
        story.append(_dist_table(stats["tool_call_frequency"], total, "Tool",
                                  max_rows=None, col_widths=[0.7 * inch, 0.6 * inch, 5.2 * inch]))
        story.append(Spacer(1, 6))

        n_img = stats["image_analysis_segments"]
        story.append(Paragraph(
            f"Image analysis &mdash; {n_img:,} segments ({100 * n_img / total:.1f}%) require reviewing a photo "
            "the patient shared (rubrics GEN-AI-075 through 079 score whether the assistant asks for one when "
            "warranted, incorporates the actual finding, and never asserts a visual detail it hasn't reviewed).",
            styles["Bodyc"]))
        story.append(Spacer(1, 6))

        patients = json.loads(patients_path.read_text(encoding="utf-8"))
        nationality = nationality_stats(patients)
        story.append(Paragraph(f"Nationality (all {len(nationality)}, % of {stats['patients']:,} patients)", styles["Bodyc"]))
        story.append(_dist_table(nationality, stats["patients"], "Nationality", max_rows=None))
        story.append(Spacer(1, 6))

        conversation_type = conversation_type_stats(patients)
        story.append(Paragraph("Conversation type (self vs. proxy, % of patients)", styles["Bodyc"]))
        story.append(_dist_table(conversation_type, stats["patients"], "Conversation type", max_rows=None))
        story.append(Spacer(1, 6))

        story.append(PageBreak())
        story.append(Paragraph(f"{section_num}a. {label} &mdash; every condition, grouped by clinical category", styles["H2c"]))
        category_totals = stats["category"]
        _category_condition_section(stats["condition_by_category"], category_totals, total, story)

        story.append(PageBreak())
        section_num += 1

    doc.build(story)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    build()

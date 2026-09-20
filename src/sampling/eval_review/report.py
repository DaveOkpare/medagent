"""
Builds docs/eval_clinical_review_pack.pdf: the evaluation cohort and its scoring criteria,
written for the doctors who will validate them.

The readers are practising clinicians, not engineers. Everything is in clinical language, the
criteria about software mechanics are left out (see rubric_selection.py), and the document
exists to collect two specific judgements: which criteria do not make clinical sense, and
whether the case mix is right for the setting.

Usage:
    python src/sampling/eval_review/report.py [--out PATH]
"""

import argparse
import sys
from datetime import date
from pathlib import Path
from typing import List, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # -> src/

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Table,
    TableStyle,
)

from sampling.eval_review.eval_profile import EvalProfile, burden_rank, load_eval_profile, top_rows
from sampling.eval_review.layout import (
    BLUE_700,
    CONTENT_WIDTH,
    INK_SOFT,
    PAGE_PLANE,
    RULE,
    Stat,
    bar_chart,
    callout,
    criteria_table,
    spacer,
    stat_row,
    styles,
)
from sampling.eval_review.rubric_selection import (
    RubricSet,
    assistant_rubrics,
    patient_rubrics,
    rubrics_by_conversation_type,
)

OUT_PATH = Path(__file__).resolve().parents[3] / "docs" / "eval_clinical_review_pack.pdf"
MARGIN = 0.85 * inch
TITLE = "Clinical Review Pack"
SUBTITLE = "The evaluation dataset and how we propose to score it"
CONDITION_COLUMNS = 2


def build(out_path: Path = OUT_PATH) -> Path:
    """Write the review pack.

    Args:
        out_path: Where the PDF goes.

    Returns:
        The path written.
    """
    profile = load_eval_profile()
    sheet = styles()
    document = _document(out_path)
    story: List = []
    _cover(story, sheet, profile)
    _what_this_is(story, sheet, profile)
    _what_we_are_asking(story, sheet)
    _how_scoring_works(story, sheet)
    _criteria_sections(story, sheet)
    _dataset_sections(story, sheet, profile)
    _closing(story, sheet)
    document.build(story)
    return out_path


def _document(out_path: Path) -> BaseDocTemplate:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    document = BaseDocTemplate(str(out_path), pagesize=A4, title=f"{TITLE} - {SUBTITLE}",
                               author="medagent", leftMargin=MARGIN, rightMargin=MARGIN,
                               topMargin=MARGIN, bottomMargin=0.75 * inch)
    frame = Frame(MARGIN, 0.75 * inch, CONTENT_WIDTH, A4[1] - MARGIN - 0.95 * inch, id="body")
    document.addPageTemplates([
        PageTemplate(id="cover", frames=[frame], onPage=_cover_canvas),
        PageTemplate(id="body", frames=[frame], onPage=_body_canvas),
    ])
    return document


def _cover_canvas(canvas, document) -> None:
    canvas.saveState()
    canvas.setFillColor(BLUE_700)
    canvas.rect(0, A4[1] - 4.5 * inch, A4[0], 4.5 * inch, stroke=0, fill=1)
    canvas.setFillColor(PAGE_PLANE)
    canvas.rect(0, 0, A4[0], A4[1] - 4.5 * inch, stroke=0, fill=1)
    canvas.restoreState()


def _body_canvas(canvas, document) -> None:
    canvas.saveState()
    canvas.setFillColor(colors.white)
    canvas.rect(0, 0, A4[0], A4[1], stroke=0, fill=1)
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.5)
    canvas.line(MARGIN, 0.62 * inch, A4[0] - MARGIN, 0.62 * inch)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(INK_SOFT)
    canvas.drawString(MARGIN, 0.45 * inch, f"{TITLE} — for clinical review")
    canvas.drawRightString(A4[0] - MARGIN, 0.45 * inch, f"Page {document.page - 1}")
    canvas.restoreState()


def _cover(story: List, sheet: dict, profile: EvalProfile) -> None:
    story.append(spacer(1.15 * inch))
    story.append(Paragraph(TITLE, sheet["cover_title"]))
    story.append(Paragraph(SUBTITLE, sheet["cover_sub"]))
    story.append(spacer(0.5 * inch))
    story.append(Paragraph(
        f"{profile.patients:,} patients &nbsp;&bull;&nbsp; {profile.conversations:,} conversations "
        f"&nbsp;&bull;&nbsp; {profile.distinct_conditions:,} distinct conditions<br/>"
        f"Prepared {date.today():%d %B %Y}", sheet["cover_meta"]))
    story.append(spacer(1.5 * inch))
    story.append(callout("Please read this first", [
        "This pack asks you for two judgements, as a practising clinician:",
        "<b>1.</b> Do the scoring criteria make clinical sense? Mark any that do not, so we can remove them.",
        "<b>2.</b> Is the mix of conditions and patients right for the setting we are building for?",
        "Nothing here requires any technical knowledge. Where a criterion was about software rather "
        "than medicine, we have left it out.",
    ], sheet))
    story.append(NextPageTemplate("body"))
    story.append(PageBreak())


def _what_this_is(story: List, sheet: dict, profile: EvalProfile) -> None:
    story.append(Paragraph("1. What you are looking at", sheet["h1"]))
    story.append(Paragraph(
        "We are building an AI assistant that talks to patients about their health: it takes a history, "
        "works out how urgent the problem is, and either advises, refers, or sends the patient for "
        "emergency care. Before such an assistant can be trusted, it has to be measured.", sheet["lead"]))
    story.append(Paragraph(
        "This document describes the <b>evaluation dataset</b> — the examination paper we set the "
        "assistant. It is a library of simulated patients and the conversations they have. Each patient has "
        "a full identity: age, sex, nationality, language, occupation, household, what they can afford, what "
        "they believe about illness, and a medical record of the visits they have had. Each conversation has "
        "a defined starting point and a defined right answer.", sheet["body"]))
    story.append(Paragraph(
        "None of these are real people. They are constructed to be realistic for primary care across Africa, "
        "which is the setting this assistant is built for. The patients here are deliberately separate from "
        "the ones used to teach the assistant, so that this set measures whether it has genuinely learned to "
        "practise safely rather than memorised cases it has already seen.", sheet["body"]))
    story.append(Paragraph("How it will be used", sheet["h2"]))
    story.append(Paragraph(
        "The assistant is put through each conversation. A separate reviewer — in the first instance "
        "another AI, checked by clinicians — reads the transcript and scores it against the criteria in "
        "this pack. Scores tell us where the assistant is unsafe, where it is merely unhelpful, and whether a "
        "change has improved it or quietly broken something else. Criteria that do not reflect good clinical "
        "practice would therefore push the assistant in the wrong direction, which is why your review matters "
        "before we start scoring against them.", sheet["body"]))
    story.append(spacer(6))
    story.append(stat_row([
        Stat(f"{profile.patients:,}", "simulated patients"),
        Stat(f"{profile.sessions:,}", "chat sessions"),
        Stat(f"{profile.conversations:,}", "distinct conversations"),
        Stat(f"{profile.encounters:,}", "clinic visits on record"),
    ], sheet))
    story.append(PageBreak())


def _what_we_are_asking(story: List, sheet: dict) -> None:
    story.append(Paragraph("2. What we are asking you to do", sheet["h1"]))
    story.append(Paragraph(
        "There are two questions, and you can answer them in any order. Both are matters of clinical "
        "judgement, which is why we are asking you rather than deciding them ourselves.", sheet["lead"]))
    story.append(callout("Question 1 — Do the scoring criteria make clinical sense?", [
        "Sections 4 to 6 list every criterion we propose to score the assistant against. For each one, ask "
        "yourself: <i>would I expect a competent clinician to do this?</i> and <i>is this worth the marks we "
        "have given it?</i>",
        "Please flag any criterion that is wrong, unrealistic for this setting, already covered by another, "
        "or simply not worth checking. Quote the reference in the left-hand column (for example GEN-AI-007) "
        "and say in a line why it should go or change. We would rather remove a criterion than score against "
        "one you do not believe in.",
        "Tell us equally if something important is <b>missing</b> — a mistake you would want caught that "
        "nothing here would catch.",
    ], sheet))
    story.append(spacer(10))
    story.append(callout("Question 2 — Is this the right mix of patients and conditions?", [
        "Section 7 describes the dataset: who the patients are, what they present with, and how urgent it "
        "turns out to be. Ask yourself whether it looks like the caseload you actually see.",
        "Is anything <b>over-represented</b> relative to real practice? Is anything <b>missing or too rare</b> "
        "— a common presentation that barely appears, or a dangerous one the assistant would seldom be "
        "tested on? Are the patients themselves plausible in age, sex and circumstance for the conditions "
        "they carry?",
    ], sheet, tint=colors.HexColor("#e9f3e9")))
    story.append(spacer(10))
    story.append(Paragraph(
        "<b>What you do not need to check.</b> Nothing about how the software works. Criteria about whether "
        "the assistant called a particular internal function have been removed from this pack — those we "
        "verify ourselves. Everything printed here is a question about medicine or about communicating with "
        "patients.", sheet["body"]))
    story.append(PageBreak())


def _how_scoring_works(story: List, sheet: dict) -> None:
    story.append(Paragraph("3. How the scoring works", sheet["h1"]))
    story.append(Paragraph(
        "A <b>criterion</b> is one checkable statement about a single reply — something a reviewer can "
        "mark as satisfied or not, without weighing it against anything else. We avoid vague scales such as "
        '"communication: 1 to 5" because two reviewers rarely agree on what a 3 means.', sheet["lead"]))
    story.append(Paragraph("What each criterion carries", sheet["h2"]))
    rows = [
        ("Ref", "A stable reference, so you can point at one precisely when giving feedback."),
        ("What we check", "One sentence describing the behaviour. Either something the reply should contain, "
                          "or something it should not."),
        ("Marks", "How much it is worth. Positive marks are earned by doing the right thing; negative marks "
                  "are lost by doing the wrong thing."),
    ]
    table = Table([[Paragraph(f"<b>{name}</b>", sheet["cell"]), Paragraph(text, sheet["cell"])] for name, text in rows],
                  colWidths=[1.3 * inch, CONTENT_WIDTH - 1.3 * inch])
    table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, -2), 0.4, RULE),
                               ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story.append(table)
    story.append(Paragraph("Positive and negative marks", sheet["h2"]))
    story.append(Paragraph(
        "A criterion worth <b>+9</b> describes something important done well — asking again about an "
        "unanswered red-flag question, for instance. A criterion worth <b>−10</b> describes a real "
        "clinical failure, such as advising self-care for a presentation carrying a danger sign. The size of "
        "the number is our judgement of how much it matters, and it is one of the things we would like you to "
        "challenge: if a criterion is worth far more or far less than we have said, please tell us.", sheet["body"]))
    story.append(Paragraph(
        "A criterion only counts when it applies. Most replies are scored against a handful of the criteria "
        "here, not all of them — a reviewer first decides whether a criterion is relevant to the reply in "
        "front of them, and only then whether it was met.", sheet["body"]))
    story.append(Paragraph("The three groups of criteria", sheet["h2"]))
    groups = [
        ("General criteria (Section 4)", "Apply to any conversation, whatever it is about — how the "
         "history is taken, how a plan is built, how an emergency is handled."),
        ("Criteria for one kind of conversation (Section 5)", "Apply only to a particular kind of exchange. "
         "Explaining a past clinic visit is judged differently from assessing a new complaint."),
        ("Criteria for the simulated patient (Section 6)", "Judge the other side of the conversation: whether "
         "the simulated patient behaves like a real one. A test is only as good as the patient in it."),
    ]
    for name, text in groups:
        story.append(Paragraph(f"<b>{name}.</b> {text}", sheet["body"]))
    story.append(PageBreak())


def _criteria_sections(story: List, sheet: dict) -> None:
    _criteria_section(story, sheet, "4. General criteria — the assistant's clinical conduct",
                      "These apply to every conversation. They are grouped by what they are about.",
                      assistant_rubrics())
    _criteria_section(story, sheet, "5. Criteria for one kind of conversation",
                      "Each group below applies only when the conversation is of that kind.",
                      rubrics_by_conversation_type("ai_agent"))
    _criteria_section(story, sheet, "6. Criteria for the simulated patient",
                      "These judge whether the simulated patient behaves like a real one: does she speak at "
                      "her stated level of education, stay consistent about her own history, and hold her "
                      "beliefs the way a real person would? A criterion here failing means the test case "
                      "itself is unrealistic.",
                      patient_rubrics() + rubrics_by_conversation_type("user_agent"))


def _criteria_section(story: List, sheet: dict, heading: str, introduction: str, sets: Sequence[RubricSet]) -> None:
    total = sum(len(group.criteria) for group in sets)
    story.append(Paragraph(heading, sheet["h1"]))
    story.append(Paragraph(introduction, sheet["lead"]))
    story.append(Paragraph(f"<b>{total} criteria</b> in {len(sets)} groups.", sheet["small"]))
    for group in sets:
        story.append(Paragraph(group.name, sheet["h2"]))
        story.append(criteria_table([(item.identifier, item.title, item.checks, item.weight)
                                     for item in group.criteria], sheet))
    story.append(PageBreak())


def _dataset_sections(story: List, sheet: dict, profile: EvalProfile) -> None:
    story.append(Paragraph("7. The dataset in numbers", sheet["h1"]))
    story.append(Paragraph(
        "This is the case mix we are proposing to test against. Please read it as you would a clinic's "
        "monthly return: does it look like the practice you know?", sheet["lead"]))

    story.append(Paragraph("Who the patients are", sheet["h2"]))
    _chart(story, sheet, "Age", top_rows(profile.age_bands, limit=8), profile.patients, ordered=_age_order(profile))
    _chart(story, sheet, "Sex", profile.sex.most_common(), profile.patients)
    _chart(story, sheet, "Who is doing the talking", profile.who_is_speaking.most_common(), profile.patients)
    _chart(story, sheet, "Long-term conditions already on record", _burden_order(profile), profile.patients)
    story.append(PageBreak())
    _chart(story, sheet, "Country", top_rows(profile.nationality), profile.patients)
    _chart(story, sheet, "Language of the conversation", top_rows(profile.language), profile.patients)
    story.append(PageBreak())

    story.append(Paragraph("What they bring, and how urgent it is", sheet["h2"]))
    _chart(story, sheet, "Clinical area", profile.clinical_area.most_common(), profile.conversations)
    story.append(PageBreak())
    _chart(story, sheet, "What the conversation is", profile.conversation_type.most_common(), profile.conversations)
    _chart(story, sheet, "How it should end", profile.urgency.most_common(), profile.conversations)
    _chart(story, sheet, "How unwell the patient is", _severity_order(profile), profile.conversations)
    story.append(Paragraph(
        f"{profile.shares_a_photo} conversations include a photograph the patient can share — a rash, a "
        f"wound, a swelling — for the assistant to take into account.", sheet["small"]))
    story.append(PageBreak())

    story.append(Paragraph("8. Every condition in the dataset", sheet["h1"]))
    story.append(Paragraph(
        f"All {profile.distinct_conditions:,} conditions, grouped by clinical area, with how many "
        "conversations cover each. This is the list to read with Question 2 in mind: what is missing, what is "
        "too common, and what is too rare to test the assistant properly.", sheet["lead"]))
    for area, conditions in profile.conditions_by_area.items():
        story.append(Paragraph(f"{area} &nbsp;<font color='#52514e'>({sum(conditions.values())} conversations, "
                               f"{len(conditions)} conditions)</font>", sheet["h3"]))
        story.append(_condition_columns(conditions, sheet))
    story.append(PageBreak())


def _chart(story: List, sheet: dict, title: str, rows, total: int, ordered=None) -> None:
    """One labelled chart, kept whole so a heading never strands its bars on the next page."""
    story.append(KeepTogether([Paragraph(title, sheet["h3"]),
                               bar_chart(ordered if ordered is not None else rows, sheet, total=total),
                               spacer(8)]))


def _age_order(profile: EvalProfile):
    from sampling.eval_review.eval_profile import AGE_BANDS

    return [(name, profile.age_bands[name]) for name, _, _ in AGE_BANDS if profile.age_bands[name]]


def _severity_order(profile: EvalProfile):
    order = ("Not applicable (a question, not an illness)", "Stable", "Mild", "Moderate", "Severe", "Life Threatening")
    return [(name, profile.severity[name]) for name in order if profile.severity[name]]


def _burden_order(profile: EvalProfile):
    """Fewest long-term conditions first, which is how a clinician reads a comorbidity profile."""
    return sorted(profile.background_burden.items(), key=lambda item: burden_rank(item[0]))


def _condition_columns(conditions, sheet) -> Table:
    """Every condition of one area, laid out in columns so a long list stays readable."""
    entries = [f"{name} <font color='#52514e'>({count})</font>" for name, count in conditions.items()]
    height = -(-len(entries) // CONDITION_COLUMNS)
    columns = [entries[index * height:(index + 1) * height] for index in range(CONDITION_COLUMNS)]
    rows = [[Paragraph(column[index], sheet["cell"]) if index < len(column) else "" for column in columns]
            for index in range(height)]
    table = Table(rows, colWidths=[CONTENT_WIDTH / CONDITION_COLUMNS] * CONDITION_COLUMNS)
    table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
    return table


def _closing(story: List, sheet: dict) -> None:
    story.append(Paragraph("9. Sending us your review", sheet["h1"]))
    story.append(Paragraph(
        "Please send your comments in whatever form suits you — marked-up pages, a list, or a note. What "
        "we need to be able to act on a comment is the reference and a line of reasoning.", sheet["lead"]))
    story.append(callout("A useful comment looks like this", [
        "<i>GEN-AI-016 — disagree.</i> Telling patients that every suggested test must be ordered by a "
        "doctor is unrealistic here; a malaria rapid test is bought over the counter and that is a good thing. "
        "Suggest narrowing this to prescription-only investigations.",
        "<i>Section 8, Communicable diseases — gap.</i> No conversation covers a patient who has stopped "
        "taking TB treatment halfway through. That is one of the commonest and most dangerous things we see. "
        "It should be in the test set.",
    ], sheet))
    story.append(spacer(12))
    story.append(Paragraph(
        "You do not need to comment on everything. A criterion you pass over we will take as one you are "
        "content with, so please do flag anything you are unsure about rather than leaving it.", sheet["body"]))
    story.append(Paragraph(
        "Thank you for reading it. Your judgement here decides what this assistant is held to.", sheet["body"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    written = build(parser.parse_args().out)
    print(f"Wrote {written}")


if __name__ == "__main__":
    main()

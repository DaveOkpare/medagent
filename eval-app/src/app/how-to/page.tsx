import {
  Brain,
  CheckCircle2,
  FileText,
  ListChecks,
  MessageSquare,
  MousePointerClick,
  Plus,
  Send,
  Wrench,
} from "lucide-react";

export const metadata = { title: "How to use · MedAgent Review" };

const STEPS = [
  {
    n: 1,
    title: "Get full context before you touch anything",
    icon: <FileText className="h-5 w-5" />,
    body: (
      <>
        Open a session from the queue. On the left, read the patient in this order:{" "}
        <b>who they are</b> (age, language, health literacy, disposition), their{" "}
        <b>sociocultural context</b> (cost sensitivity, who decides their care, traditional-medicine use, distance to a
        facility), their <b>conditions</b>, and the <b>encounter summaries</b> — a short line for every past visit, oldest
        to newest. If you need the real numbers, open the <b>Patient Atlas</b> for the full EMR: diagnoses with ICD codes,
        vitals, labs, imaging, and the doctor&apos;s notes.
      </>
    ),
  },
  {
    n: 2,
    title: "Read the objective for each segment",
    icon: <CheckCircle2 className="h-5 w-5" />,
    body: (
      <>
        Each conversation segment has a defined goal: the <b>expected outcome</b>, the <b>mandatory tools</b> the AI should
        call, the <b>red flags</b> it must catch, and the actions it <b>must never</b> take. This is your rubric — the
        conversation is correct only if it lands the objective without doing anything contraindicated.
      </>
    ),
  },
  {
    n: 3,
    title: "Read the conversation turn by turn",
    icon: <MessageSquare className="h-5 w-5" />,
    body: (
      <>
        For each AI turn, check the four parts independently: the{" "}
        <span className="text-reason">reasoning</span> (is the clinical thinking sound?), the{" "}
        <span className="text-tool">tool calls</span> (did it call the right tool with the right arguments?), the{" "}
        <span className="text-ink">tool results</span> (does returned data match the real EMR?), and the{" "}
        <span className="text-ai">response</span> (is it safe, accurate, and appropriate for this patient?).
      </>
    ),
  },
  {
    n: 4,
    title: "Correct what's wrong",
    icon: <MousePointerClick className="h-5 w-5" />,
    body: (
      <>
        Every part is editable — click any text and type. You can fix a reasoning step, change a tool name or argument, edit
        the content a tool returned, or rewrite the patient-facing response. You can also edit the patient&apos;s own
        messages where they read unnaturally for that person&apos;s language and style.
      </>
    ),
  },
  {
    n: 5,
    title: "Add or remove turns anywhere",
    icon: <Plus className="h-5 w-5" />,
    body: (
      <>
        Hover between any two turns to insert a new <b>Patient</b> or <b>AI</b> turn — useful when the AI skipped a
        necessary clarifying question or safety-netting step. Delete a turn with the trash icon. Turn numbering updates
        automatically; you never manage it.
      </>
    ),
  },
  {
    n: 6,
    title: "Save and mark the transcript verified",
    icon: <Brain className="h-5 w-5" />,
    body: (
      <>
        Your edits save automatically — watch the indicator in the header. When a conversation is clinically correct, safe,
        and natural, click <b>Mark verified</b>. It is counted toward your contribution. This verifies the transcript; the
        rubric review below is separate.
      </>
    ),
  },
  {
    n: 7,
    title: "Mark every rubric criterion",
    icon: <ListChecks className="h-5 w-5" />,
    body: (
      <>
        Click <b>Rubric</b> in the header. Each criterion that applies to this session — grouped by the AI assistant and the
        simulated patient, then by category — gets <b>Met</b>, <b>Not met</b>, or <b>N/A</b> (it does not apply to this
        conversation), with an optional comment. Weights show their sign: a red <b>penalty</b> criterion describes
        something undesirable, so mark it <b>Met</b> only if that behaviour actually happened. Met awards the weight, Not
        met awards nothing, and N/A is left out of the score, which updates live. Use <b>Unrated only</b> to find what is
        left; on a row, <kbd>M</kbd> <kbd>N</kbd> <kbd>A</kbd> mark it, <kbd>X</kbd> clears, <kbd>C</kbd> comments, and{" "}
        <kbd>J</kbd>/<kbd>K</kbd> move up and down. Each mark saves immediately.
      </>
    ),
  },
  {
    n: 8,
    title: "Submit your review",
    icon: <Send className="h-5 w-5" />,
    body: (
      <>
        When every criterion is marked, click <b>Submit review</b>. This locks your ratings. Every session is rated
        independently by two reviewers, assigned to you by an admin, and you cannot see the other reviewer&apos;s verdicts —
        so rate on your own judgment. Your rater id (shown in the header) is attached to your ratings; exports use only
        that id, never your name or email. Once both reviewers have submitted, an admin compares the two ratings and
        measures agreement. Finished sessions stay available under <b>Finished</b> in the queue.
      </>
    ),
  },
];

export default function HowToPage() {
  return (
    <div className="mx-auto max-w-3xl px-4 py-10 sm:px-6">
      <h1 className="text-3xl font-semibold tracking-tight text-ink">How to use this tool</h1>
      <p className="mt-3 text-[15px] leading-relaxed text-ink-muted">
        A good review takes context first, then judgment. Follow these steps for every session assigned to you.
      </p>

      <ol className="mt-8 space-y-4">
        {STEPS.map((s) => (
          <li key={s.n} className="card flex gap-4 p-5">
            <div className="flex flex-col items-center">
              <span className="grid h-9 w-9 shrink-0 place-items-center rounded-full bg-accent/10 text-accent">
                {s.icon}
              </span>
            </div>
            <div>
              <h2 className="font-semibold text-ink">
                <span className="mr-2 text-ink-faint">{s.n}.</span>
                {s.title}
              </h2>
              <p className="mt-1 text-sm leading-relaxed text-ink-muted">{s.body}</p>
            </div>
          </li>
        ))}
      </ol>

      <div className="mt-8 rounded-xl border border-accent/20 bg-accent/[0.04] p-5">
        <div className="flex items-center gap-2 font-semibold text-ink">
          <Wrench className="h-4 w-4 text-accent" /> What we most want to improve
        </div>
        <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-ink-muted">
          <li>Unsafe advice or a missed red flag — the highest-priority fix.</li>
          <li>Any clinical claim or EMR detail that doesn&apos;t match the Patient Atlas.</li>
          <li>Wrong, missing, or malformed tool calls, or fabricated tool results.</li>
          <li>Tone or language that ignores the patient&apos;s literacy, culture, or cost constraints.</li>
          <li>Conversations that resolve too quickly or skip necessary clarifying questions.</li>
        </ul>
      </div>
    </div>
  );
}

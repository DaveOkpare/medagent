import Link from "next/link";
import type { ReactNode } from "react";
import { PageHeader } from "@/components/ui";
import { SHORTCUT_GROUPS } from "@/lib/shortcuts";

export const metadata = { title: "How to validate · MedAgent Validate" };

function Shot({ file, caption }: { file: string; caption: string }) {
  return (
    <figure className="my-4 overflow-hidden rounded-xl border border-border bg-surface-2">
      {/* eslint-disable-next-line @next/next/no-img-element -- static screenshots, sizes vary */}
      <img src={`/howto/${file}`} alt={caption} loading="lazy" className="w-full" />
      <figcaption className="border-t border-border bg-surface px-3 py-2 text-xs text-ink-muted">{caption}</figcaption>
    </figure>
  );
}

function Section({ id, n, title, children }: { id: string; n: number; title: string; children: ReactNode }) {
  return (
    <section id={id} className="scroll-mt-20 border-t border-border py-8 first:border-t-0">
      <h2 className="flex items-center gap-3 text-xl font-semibold text-ink">
        <span className="grid h-7 w-7 place-items-center rounded-full bg-accent text-sm text-white">{n}</span>
        {title}
      </h2>
      <div className="mt-3 space-y-3 text-[15px] leading-relaxed text-ink-muted [&_b]:text-ink [&_li]:ml-5 [&_li]:list-disc [&_ol_li]:list-decimal">{children}</div>
    </section>
  );
}

const CONTENTS = [
  ["start", "Sign in and find your way"],
  ["emr", "Check a patient's record"],
  ["edit", "Correct a mistake"],
  ["clinical", "Labs, imaging and prescriptions"],
  ["map", "The map"],
  ["chat", "Read a chat"],
  ["mark", "Mark the criteria"],
  ["add", "Add your own criterion, edit a message"],
  ["submit", "Submit"],
  ["admin", "For admins"],
  ["keys", "Keyboard shortcuts"],
  ["faq", "Questions doctors ask"],
] as const;

export default function HowToPage() {
  return (
    <div className="mx-auto max-w-[900px] px-4 py-6 sm:px-6">
      <PageHeader
        title="How to validate"
        subtitle="Everything here is a synthetic patient: made-up people, records and conversations. Your job is to say what a careful doctor would say about them. No engineering knowledge needed."
      />
      <nav aria-label="Contents" className="card mb-6 grid gap-x-6 gap-y-1 p-4 text-sm sm:grid-cols-2">
        {CONTENTS.map(([id, label], i) => (
          <a key={id} href={`#${id}`} className="py-0.5 text-ink-muted hover:text-accent">{i + 1}. {label}</a>
        ))}
      </nav>

      <Section id="start" n={1} title="Sign in and find your way">
        <p>Create an account with your email and a password (the very first account becomes the admin). You get a short anonymous id such as <b>R003</b>; it is the only name that appears in exports.</p>
        <p>The <b>Home</b> page shows what is waiting for you: chats assigned to you, the next record nobody has checked, and your latest corrections. The top bar takes you to Patients, Chats, Labs, Imaging, Prescriptions and the Map. Press <kbd>⌘K</kbd> (or <kbd>Ctrl K</kbd>) to search for a patient or chat from anywhere.</p>
        <Shot file="01-home.jpg" caption="Home: your queue, progress, and the next record to check." />
      </Section>

      <Section id="emr" n={2} title="Check a patient's record">
        <p>Open <Link className="text-accent hover:underline" href="/patients">Patients</Link> and choose one. The left panel is their <b>biodata</b>: age, sex, language, occupation, health literacy, conditions. Keep it in view; it is the context for everything else.</p>
        <p>The <b>EMR timeline</b> lists every visit, newest last. Open a visit to read its note, vitals, labs, imaging and prescriptions. Ask yourself: is this plausible for this patient, at this time, in this setting?</p>
        <ol>
          <li>Read the visit. Does the diagnosis fit the history, the vitals and the labs?</li>
          <li>Press <b>Valid</b> if it does, or <b>Issue</b> and say what is wrong. Your mark is kept with your id.</li>
          <li>Move between visits with <kbd>[</kbd> and <kbd>]</kbd>; <kbd>v</kbd> marks the visit valid.</li>
        </ol>
        <Shot file="02-encounter.jpg" caption="A visit with its biodata, note, vitals and results. Each record has its own validation control." />
        <p>The right-hand <b>Cited by</b> chips show which chats used this record. If a chat says something that does not match the record, that is worth a note.</p>
      </Section>

      <Section id="edit" n={3} title="Correct a mistake">
        <p>Click any value (a note, a lab result, a dose) to change it. You will be asked <b>why</b>. Your change is saved <b>beside</b> the original, never over it: the original, your value, your id, the time and your reason are all kept, and the changed value carries an <b>Edited</b> badge you can click to see the history or restore the original.</p>
        <Shot file="03-edit.jpg" caption="Editing a value asks for a reason; the original stays on record." />
      </Section>

      <Section id="clinical" n={4} title="Labs, imaging and prescriptions">
        <p>The <b>Labs</b>, <b>Imaging</b> and <b>Prescriptions</b> pages list every result across all patients. Each row names its patient and the visit it came from, so you never judge a result without its context. Filter by text or show abnormal results only. The same lists exist inside each patient.</p>
        <Shot file="04-labs.jpg" caption="Labs across patients, with each result's visit as context. Abnormal values are marked." />
      </Section>

      <Section id="map" n={5} title="The map">
        <p>The <b>Linkages</b> view (the default) lays one patient out on a single time axis, oldest on the left: the biodata and conditions in the left column, then the planned timeline, the EMR visits, the chat sessions and their segments. Turn on <b>EMR detail</b> to see each visit&apos;s diagnoses, labs, imaging and drugs, and <b>Rubrics</b> to see what each segment is graded against. Lines show what cites what; a <b>red dashed line</b> is a chat citing something that happens after it, and the Reference checks panel lists every broken reference.</p>
        <Shot file="11-linkages.jpg" caption="Linkages: biodata, EMR, labs, chat seeds and rubrics on one time axis." />
        <p>The <b>Records &amp; chats</b> view shows one patient on a timeline: the biodata on the left, then each visit with the labs, imaging and prescriptions it produced. <b>Pink boxes above</b> are the chat segments; lines run from a segment to the visits it is about (solid) and to the exact documents the assistant opened (dotted). An <b>amber dashed line</b> means a chat refers to a visit that happens after it, which usually signals a data error.</p>
        <p>Drag to pan, scroll to zoom, click any box to inspect it and open it.</p>
        <Shot file="05-map.jpg" caption="The patient map: visits, results, and the chats that cite them." />
      </Section>

      <Section id="chat" n={6} title="Read a chat">
        <p>Open a chat from <Link className="text-accent hover:underline" href="/chats">Chats</Link>. A chat may cover several <b>segments</b>; each has a <b>scenario</b>: the full brief of what the patient is going through and why they write. The side panels hold the context the assistant had: biodata, the visits and results it could see, photos the patient sent (with descriptions), prescriptions, and each agent's rubric.</p>
        <p>Under an assistant message, small chips show <b>the documents it opened</b>. Click one to read that record.</p>
        <Shot file="06-chat.jpg" caption="A chat with the scenario, the patient and assistant messages, and document chips." />
      </Section>

      <Section id="mark" n={7} title="Mark the criteria">
        <p>Click a message. The panel shows <b>only the criteria that applied to that message</b>, with what the automatic judge decided and why. For each one choose:</p>
        <ul>
          <li><b>Met</b>: the message did what the criterion asks.</li>
          <li><b>Not met</b>: it did not.</li>
          <li><b>n/a</b>: the criterion does not apply here. A negative-weight criterion (a thing the message should <i>not</i> do) is “met” when the message did the bad thing.</li>
        </ul>
        <p>Disagree with the judge? Just mark what you think; add a comment if it helps. Your marks save as you go. The counter shows how many criteria remain.</p>
        <p><b>Engineering checks.</b> By default you see the clinical criteria only. If you also know AI or software, press the <b>wrench</b> in the top bar: the checks on the assistant&apos;s tool calls appear (did it call the right tool, with the right arguments), together with the tool calls themselves under each message. Some are marked <b>Auto-verified</b>: a program decided them from the calls. Marking these is optional; your review can be submitted without them.</p>
        <Shot file="07-criteria.jpg" caption="Criteria for one message, with the judge's verdict and reason, and your three buttons." />
      </Section>

      <Section id="add" n={8} title="Add your own criterion, edit a message">
        <p>If something important is missing, use <b>Add a criterion</b> in the panel: describe what a good (or bad) message should do and give it a weight (negative for a harm). It applies to that message and is yours to edit until another rater has rated it.</p>
        <p>You can also <b>edit a message</b> (or the brief) where the wording is wrong or unsafe. Like record edits, this is stored beside the original with your reason.</p>
        <p>To <b>reword a criterion</b> that came with the chat, press the pencil on it. Your version is saved as a correction linked to the original, which stays visible under &ldquo;Reworded by&hellip;&rdquo;. It cannot be changed once the other doctor has marked it.</p>
        <p>If the chat is missing a message, select the one before it and press <b>Add message after</b>: choose patient or assistant, write it, and say why. It is tagged with your id, other doctors can see and mark it, and you can edit or remove it until someone else has built on it.</p>
        <Shot file="08-add-criterion.jpg" caption="Adding a criterion of your own to a message." />
      </Section>

      <Section id="submit" n={9} title="Submit">
        <p>When every clinical criterion on every message is marked, press <b>Submit review</b>. After that your marks are locked. Every chat is rated by two doctors independently; you do not see the other doctor's marks.</p>
      </Section>

      <Section id="admin" n={10} title="For admins">
        <p><b>Admin</b> assigns each chat to two doctors (by hand, or <b>Auto-assign</b> to balance the load), shows progress, changes roles, re-imports the data and exports ratings as CSV. <b>Agreement</b> shows how often two doctors agree and how often they match the LLM judge, with a side-by-side comparison per chat. <b>Contributors</b> counts what each doctor has done.</p>
        <p>The engineering checks (<i>tool_use</i> criteria and tool-call arguments) are hidden until someone switches them on with the wrench button in the top bar. Anyone can; engineers always see them and must mark them.</p>
        <Shot file="09-admin.jpg" caption="Admin: assignment, progress, role management and export." />
        <Shot file="10-compare.jpg" caption="Compare two raters on one chat; differences are shaded and the judge's verdict is alongside." />
      </Section>

      <Section id="keys" n={11} title="Keyboard shortcuts">
        <div className="grid gap-4 sm:grid-cols-2">
          {SHORTCUT_GROUPS.map((group) => (
            <div key={group.title} className="card p-3">
              <h3 className="mb-1 text-sm font-semibold text-ink">{group.title}</h3>
              <dl className="space-y-1 text-sm">
                {group.rows.map(([keys, label]) => (
                  <div key={keys} className="flex justify-between gap-3"><dt><kbd>{keys}</kbd></dt><dd>{label}</dd></div>
                ))}
              </dl>
            </div>
          ))}
        </div>
      </Section>

      <Section id="faq" n={12} title="Questions doctors ask">
        <p><b>Will my edit change the data for everyone?</b> The original is never overwritten. Your edit is stored with your id and reason; the team reviews edits before using them.</p>
        <p><b>The chat says “Sample data”.</b> It is an illustrative conversation written from a real scenario and rubric while the full run is pending. Rate it exactly the same way.</p>
        <p><b>I cannot decide.</b> Use n/a only when a criterion truly does not apply; otherwise pick the closest verdict and explain in the comment.</p>
        <p><b>Something looks broken.</b> Tell an admin; include the patient id and the chat key shown in the page address.</p>
      </Section>
    </div>
  );
}

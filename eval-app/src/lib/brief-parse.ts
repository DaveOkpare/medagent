/** The labelled brief ("SETTING: ...\n\nTRANSITION: ...") split into its parts. */
export interface BriefSection {
  label: string;
  text: string;
}

const LABEL = /^([A-Z][A-Z ]{2,24}):\s*/;

export function parseBrief(brief: string): BriefSection[] {
  const sections: BriefSection[] = [];
  for (const paragraph of brief.split(/\n\s*\n/)) {
    const trimmed = paragraph.trim();
    if (trimmed === "") continue;
    const match = LABEL.exec(trimmed);
    if (match) sections.push({ label: match[1], text: trimmed.slice(match[0].length) });
    else if (sections.length > 0) sections[sections.length - 1].text += `\n\n${trimmed}`;
    else sections.push({ label: "SCENARIO", text: trimmed });
  }
  return sections;
}

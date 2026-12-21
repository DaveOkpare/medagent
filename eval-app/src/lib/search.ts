/** Ranking for the command palette: every query word must appear; earlier and whole-word hits rank first. */
export interface SearchEntry {
  kind: "patient" | "chat" | "page";
  title: string;
  subtitle: string;
  href: string;
  haystack: string;
}

export const MAX_SEARCH_RESULTS = 12;

function score(entry: SearchEntry, words: string[]): number | null {
  const text = entry.haystack.toLowerCase();
  const title = entry.title.toLowerCase();
  let total = 0;
  for (const word of words) {
    const at = text.indexOf(word);
    if (at < 0) return null;
    total += at === 0 || /\W/.test(text[at - 1]) ? 0 : 5;
    total += title.includes(word) ? 0 : 3;
  }
  return total;
}

export function rankSearch(entries: SearchEntry[], query: string): SearchEntry[] {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (words.length === 0) return entries.filter((entry) => entry.kind === "page").slice(0, MAX_SEARCH_RESULTS);
  return entries
    .map((entry) => ({ entry, rank: score(entry, words) }))
    .filter((item): item is { entry: SearchEntry; rank: number } => item.rank !== null)
    .sort((a, b) => a.rank - b.rank || a.entry.title.localeCompare(b.entry.title))
    .slice(0, MAX_SEARCH_RESULTS)
    .map((item) => item.entry);
}

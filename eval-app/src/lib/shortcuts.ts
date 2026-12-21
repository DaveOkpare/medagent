/** Keyboard shortcuts: the go-to keys and the help table, shared by the shell and the how-to page. */

export const GO_SHORTCUTS: Record<string, { href: string; label: string }> = {
  h: { href: "/", label: "Home" },
  p: { href: "/patients", label: "Patients" },
  c: { href: "/chats", label: "Chats" },
  l: { href: "/labs", label: "Labs" },
  i: { href: "/imaging", label: "Imaging" },
  r: { href: "/prescriptions", label: "Prescriptions" },
  m: { href: "/map", label: "Map" },
};

export const SHORTCUT_GROUPS: { title: string; rows: [string, string][] }[] = [
  {
    title: "Anywhere",
    rows: [
      ["⌘K  or  /", "Search patients and chats"],
      ["?", "This list"],
      ...Object.entries(GO_SHORTCUTS).map(([key, { label }]): [string, string] => [`g then ${key}`, `Go to ${label}`]),
    ],
  },
  {
    title: "Reading a chat",
    rows: [
      ["j / k", "Next / previous message"],
      ["[  ]", "Previous / next segment"],
      ["1  2  3  …", "Jump to the nth criterion on the message"],
      ["m  n  a", "Mark the highlighted criterion met / not met / not applicable"],
      ["↑ ↓", "Move between criteria"],
      ["x", "Clear the mark"],
      ["c", "Comment on the criterion"],
      ["+", "Add a criterion of your own"],
      ["e", "Edit the message"],
      ["Esc", "Close a dialog or editor"],
    ],
  },
  {
    title: "Reading an EMR record",
    rows: [
      ["[  ]", "Previous / next encounter"],
      ["v", "Mark the encounter valid"],
    ],
  },
];

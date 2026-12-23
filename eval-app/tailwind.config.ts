import type { Config } from "tailwindcss";

/**
 * Warm clinical palette driven by CSS variables (see globals.css) so the whole
 * app themes light/dark from one place. Reviewers stare at this for hours, so
 * surfaces stay quiet and color is spent on progress and on what to do next.
 */
const config: Config = {
  darkMode: "class",
  content: ["./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      opacity: { 8: "0.08", 12: "0.12", 15: "0.15", 85: "0.85" },
      colors: {
        canvas: "rgb(var(--canvas) / <alpha-value>)",
        surface: "rgb(var(--surface) / <alpha-value>)",
        "surface-2": "rgb(var(--surface-2) / <alpha-value>)",
        border: "rgb(var(--border) / <alpha-value>)",
        ink: "rgb(var(--ink) / <alpha-value>)",
        "ink-muted": "rgb(var(--ink-muted) / <alpha-value>)",
        "ink-faint": "rgb(var(--ink-faint) / <alpha-value>)",
        accent: "rgb(var(--accent) / <alpha-value>)",
        "accent-soft": "rgb(var(--accent-soft) / <alpha-value>)",
        highlight: "rgb(var(--highlight) / <alpha-value>)",
        user: "rgb(var(--user) / <alpha-value>)",
        ai: "rgb(var(--ai) / <alpha-value>)",
        reason: "rgb(var(--reason) / <alpha-value>)",
        tool: "rgb(var(--tool) / <alpha-value>)",
        danger: "rgb(var(--danger) / <alpha-value>)",
        warn: "rgb(var(--warn) / <alpha-value>)",
        ok: "rgb(var(--ok) / <alpha-value>)",
      },
      fontFamily: {
        sans: ["var(--font-sans)", "system-ui", "sans-serif"],
        mono: ["var(--font-mono)", "ui-monospace", "monospace"],
      },
      boxShadow: {
        card: "0 1px 2px rgb(0 0 0 / 0.04), 0 1px 3px rgb(0 0 0 / 0.06)",
        lift: "0 4px 12px rgb(0 0 0 / 0.08)",
      },
      borderRadius: {
        xl: "0.875rem",
      },
    },
  },
  plugins: [],
};

export default config;

#!/usr/bin/env node
/**
 * Copies the rubric criteria libraries from the Python repo's src/data/ into
 * eval-app/src/data/ so the app can be deployed standalone from its own root
 * directory (it cannot import files outside eval-app/).
 *
 *   npm run sync-rubrics             copy the three files, then validate them
 *   npm run sync-rubrics -- --check  exit 1 if the copies differ from the source
 *
 * Run it from a full checkout whenever the Python-side rubric JSON changes,
 * and commit the resulting eval-app/src/data/*.json.
 */
import { copyFileSync, existsSync, mkdirSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const APP_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const SOURCE_DIR = resolve(APP_ROOT, "..", "src", "data");
const TARGET_DIR = join(APP_ROOT, "src", "data");
const FILES = [
  "general_rubrics_ai_agent.json",
  "general_rubrics_user_agent.json",
  "theme_based_rubrics.json",
];
const MIN_WEIGHT = -10;
const MAX_WEIGHT = 10;
const THEME_SIDES = ["ai_agent", "user_agent"];

function fail(message) {
  console.error(`sync-rubrics: ${message}`);
  process.exit(1);
}

function readJson(path) {
  return JSON.parse(readFileSync(path, "utf8"));
}

function validateCriteria(criteria, label, seenIds) {
  if (!Array.isArray(criteria)) fail(`${label} is not a list`);
  for (const c of criteria) {
    for (const key of ["id", "title", "category", "match_criteria"]) {
      if (typeof c[key] !== "string" || !c[key]) fail(`${label}: criterion missing "${key}"`);
    }
    if (!Number.isInteger(c.weight) || c.weight < MIN_WEIGHT || c.weight > MAX_WEIGHT) {
      fail(`${label}: ${c.id} has weight ${c.weight}, expected an integer in ${MIN_WEIGHT}..${MAX_WEIGHT}`);
    }
    if (seenIds.has(c.id)) fail(`${label}: duplicate criterion id ${c.id}`);
    seenIds.add(c.id);
  }
}

function validateTargets() {
  const seenIds = new Set();
  validateCriteria(readJson(join(TARGET_DIR, FILES[0])), FILES[0], seenIds);
  validateCriteria(readJson(join(TARGET_DIR, FILES[1])), FILES[1], seenIds);
  const themes = readJson(join(TARGET_DIR, FILES[2]));
  for (const [theme, lists] of Object.entries(themes)) {
    for (const side of THEME_SIDES) validateCriteria(lists[side], `${FILES[2]} / ${theme} / ${side}`, seenIds);
  }
  console.log(`sync-rubrics: ${seenIds.size} criteria validated (ids unique, weights in range).`);
}

function isInSync() {
  return FILES.every((name) => {
    const target = join(TARGET_DIR, name);
    return existsSync(target) && readFileSync(target, "utf8") === readFileSync(join(SOURCE_DIR, name), "utf8");
  });
}

if (!existsSync(SOURCE_DIR)) {
  fail(`source directory ${SOURCE_DIR} not found; run this from a full medagent checkout.`);
}

if (process.argv.includes("--check")) {
  if (!isInSync()) fail("eval-app/src/data is out of date; run `npm run sync-rubrics`.");
  validateTargets();
} else {
  mkdirSync(TARGET_DIR, { recursive: true });
  for (const name of FILES) copyFileSync(join(SOURCE_DIR, name), join(TARGET_DIR, name));
  console.log(`sync-rubrics: copied ${FILES.length} files to ${TARGET_DIR}`);
  validateTargets();
}

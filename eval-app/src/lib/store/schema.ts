/**
 * The single description of every table the app stores. The SQLite adapter
 * builds its DDL from it, both adapters use it to convert JSON and boolean
 * columns, and a test checks that `supabase/migrations` declares the same
 * tables and columns, so the two backends cannot drift apart silently.
 */
export type ColumnType = "text" | "int" | "real" | "bool" | "json";

export interface TableSpec {
  columns: Record<string, ColumnType>;
  primaryKey: string[];
  /** Columns that may be NULL; every other column is NOT NULL. */
  nullable?: string[];
  /** What a column holds in rows written before it existed; also lets an old database gain it. */
  defaults?: Record<string, string>;
  /** Extra columns that are unique on their own. */
  unique?: string[];
  indexes?: string[][];
}

export const TABLES = {
  profiles: {
    columns: {
      id: "text",
      rater_id: "text",
      email: "text",
      full_name: "text",
      role: "text",
      engineer_view: "bool",
      created_at: "text",
    },
    primaryKey: ["id"],
    unique: ["rater_id", "email"],
  },
  credentials: {
    columns: { user_id: "text", password_hash: "text" },
    primaryKey: ["user_id"],
  },
  patients: {
    columns: {
      patient_id: "text",
      cohort: "text",
      name: "text",
      age: "int",
      sex: "text",
      nationality: "text",
      tier: "text",
      data: "json",
      imported_at: "text",
    },
    primaryKey: ["patient_id"],
    nullable: ["age", "sex", "nationality", "tier"],
  },
  encounters: {
    columns: {
      patient_id: "text",
      event_index: "int",
      offset_days: "real",
      setting: "text",
      severity: "text",
      linked_condition: "text",
      data: "json",
    },
    primaryKey: ["patient_id", "event_index"],
    nullable: ["offset_days", "setting", "severity", "linked_condition"],
  },
  conversations: {
    columns: {
      session_key: "text",
      patient_id: "text",
      session_id: "text",
      is_fixture: "bool",
      turn_count: "int",
      segment_count: "int",
      themes: "json",
      record: "json",
      imported_at: "text",
    },
    primaryKey: ["session_key"],
    indexes: [["patient_id"]],
  },
  record_edits: {
    columns: {
      id: "text",
      scope: "text",
      entity_type: "text",
      entity_key: "text",
      field: "text",
      original: "json",
      edited: "json",
      reason: "text",
      origin: "text",
      user_id: "text",
      rater_id: "text",
      created_at: "text",
    },
    primaryKey: ["id"],
    defaults: { origin: "clinician_edit" },
    indexes: [["scope"], ["entity_type", "entity_key"], ["user_id"]],
  },
  validations: {
    columns: {
      scope: "text",
      entity_type: "text",
      entity_key: "text",
      user_id: "text",
      rater_id: "text",
      status: "text",
      comment: "text",
      updated_at: "text",
    },
    primaryKey: ["entity_type", "entity_key", "user_id"],
    indexes: [["scope"], ["entity_type", "entity_key"]],
  },
  assignments: {
    columns: { session_key: "text", user_id: "text", assigned_by: "text", assigned_at: "text" },
    primaryKey: ["session_key", "user_id"],
    nullable: ["assigned_by"],
    indexes: [["user_id"]],
  },
  turn_ratings: {
    columns: {
      session_key: "text",
      user_id: "text",
      turn_index: "int",
      criterion_id: "text",
      rater_id: "text",
      side: "text",
      weight: "int",
      verdict: "text",
      comment: "text",
      created_at: "text",
      updated_at: "text",
    },
    primaryKey: ["session_key", "user_id", "turn_index", "criterion_id"],
    indexes: [["session_key"]],
  },
  submissions: {
    columns: { session_key: "text", user_id: "text", rater_id: "text", submitted_at: "text" },
    primaryKey: ["session_key", "user_id"],
  },
  custom_criteria: {
    columns: {
      id: "text",
      session_key: "text",
      seq: "int",
      turn_index: "int",
      segment_id: "text",
      side: "text",
      category: "text",
      title: "text",
      match_criteria: "text",
      weight: "int",
      origin: "text",
      user_id: "text",
      rater_id: "text",
      created_at: "text",
      updated_at: "text",
    },
    primaryKey: ["id"],
    defaults: { origin: "clinician_added" },
    indexes: [["session_key"]],
  },
  added_turns: {
    columns: {
      id: "text",
      session_key: "text",
      seq: "int",
      turn_index: "int",
      after_turn_index: "int",
      segment_id: "text",
      role: "text",
      content: "text",
      reason: "text",
      origin: "text",
      user_id: "text",
      rater_id: "text",
      created_at: "text",
      updated_at: "text",
    },
    primaryKey: ["id"],
    defaults: { origin: "clinician_added" },
    indexes: [["session_key"]],
  },
  counters: {
    columns: { name: "text", value: "int" },
    primaryKey: ["name"],
  },
} as const satisfies Record<string, TableSpec>;

export type TableName = keyof typeof TABLES;
export const TABLE_NAMES = Object.keys(TABLES) as TableName[];

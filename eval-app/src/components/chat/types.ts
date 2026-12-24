import type { FieldEdit } from "@/lib/edit-overlay";
import type { MyRating, ReviewState } from "@/lib/review-service";
import type { Encounter, PatientBiodata, RecordSegment, Turn, TurnCriterion } from "@/lib/types";

export interface ChatViewer {
  id: string;
  /** The anonymised id other raters see; it marks which added messages are the viewer's own. */
  raterId: string;
  isAdmin: boolean;
  isEngineer: boolean;
  /** Assigned to this conversation (or an admin): may edit messages and criteria. */
  canEdit: boolean;
  /** Assigned to this conversation: may mark criteria and submit. */
  canRate: boolean;
  /** An admin who has not yet taken this chat: may start marking it. */
  canClaim: boolean;
  /** The engineering checks (`tool_use`) may be left unmarked: submitting does not wait on them. */
  toolChecksOptional: boolean;
}

export interface ChatWorkspaceProps {
  sessionKey: string;
  patientId: string;
  patient: PatientBiodata;
  isFixture: boolean;
  runModels: Record<string, string>;
  segments: RecordSegment[];
  turns: Turn[];
  turnEdits: Record<number, FieldEdit>;
  briefEdits: Record<string, FieldEdit>;
  criterionEdits: Record<string, Record<string, FieldEdit>>;
  review: ReviewState;
  viewer: ChatViewer;
  /** Encounters this conversation is about or opened, edits applied. */
  encounters: Encounter[];
  knownSessionKeys: string[];
  initialTurn: number;
}

export type RatingMap = Record<string, MyRating>;
export type CriteriaByTurn = Record<number, TurnCriterion[]>;

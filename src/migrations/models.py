"""
SQLModel tables the review app needs on top of the patient/EMR schema already
defined in sandbox/db.py. Three groups:

  Session seeds (from data/session_seeds.json) -- the per-session *objective*
    reviewers grade a conversation against:
      AssistantIdentity  (1:1 per patient)
      SessionSeed        (one planned session)  --< SessionSegment (its topics)

  Generated chat sessions (from data/chat_sessions/*.json) -- the conversation
    reviewers actually read and edit:
      ChatSession  --< ChatTurn --< ChatToolCall
                                 └-< ChatToolResult   (returned tool content, editable)

  App / auth -- created empty here, populated by the running app:
      Doctor        (registration + login)
      ReviewEvent   (contribution log: who did what, when)

Design choices, and why they differ from sandbox/db.py:

  * Content enums (discussion_type, category, acuity, severity, attack_type,
    expected_outcome, role, review_status) are stored as plain `str`, not typed
    Enum columns. These values are descriptive free-ish text carried straight
    from generated JSON; storing them as strings keeps the migration resilient
    to new categories the generator introduces, instead of failing the load.

  * Short scalar lists (tool_list, mandatory_tools, linked_emr_event_indices,
    linked_past_session_ids, tool-call parameters) are JSON columns rather than
    unpivoted child tables. They are read as whole lists by the app and never
    queried element-wise, so a child table would add joins for no benefit --
    unlike sandbox/db.py's encounter highlights, which ARE filtered by kind.

Foreign keys reference the patient table by name ("patient.id"); this module
intentionally does not import sandbox.db, so it stays cheap to import. run_all
imports both, registering every table on the shared SQLModel.metadata before
create_all.
"""

from datetime import datetime
from typing import List, Optional

from sqlalchemy import Column, JSON, UniqueConstraint
from sqlmodel import Field, Relationship, SQLModel

_ORPHAN = "all, delete-orphan"


def _children(order_by: str) -> dict:
    return {"cascade": _ORPHAN, "order_by": order_by}


# ==========================================================================
# Session seeds  (data/session_seeds.json)
# ==========================================================================


class AssistantIdentity(SQLModel, table=True):
    """The product/brand persona assigned once per patient and reused across all
    of their sessions (schema.conversations.AssistantIdentity)."""
    __tablename__ = "assistant_identity"

    id: Optional[int] = Field(default=None, primary_key=True)
    patient_id: int = Field(foreign_key="patient.id", unique=True, index=True)

    identity_id: str = Field(index=True)
    assistant_name: str
    company_name: str
    tagline: str
    mission_description: str
    tone: str
    primary_market: str
    focus_area: str
    founding_type: str


class SessionSeed(SQLModel, table=True):
    """One planned session for a patient -- the structural half of a session
    (session_id, timing, turn budget, tool surface) plus its topic segments.
    NOT the generated dialogue; that is ChatSession."""
    __tablename__ = "session_seed"
    __table_args__ = (UniqueConstraint("patient_id", "session_id"),)

    id: Optional[int] = Field(default=None, primary_key=True)
    patient_id: int = Field(foreign_key="patient.id", index=True)

    session_id: str = Field(index=True)          # e.g. "S-001"
    date_offset: str                              # e.g. "-12 months"
    is_current: bool = Field(default=False, index=True)
    total_turns: Optional[int] = None
    tool_list: List[str] = Field(default_factory=list, sa_column=Column(JSON))

    segments: List["SessionSegment"] = Relationship(
        back_populates="seed", sa_relationship_kwargs=_children("SessionSegment.position")
    )


class SessionSegment(SQLModel, table=True):
    """One topic/discussion planned within a SessionSeed, carrying the ground-truth
    objective a reviewer checks the corresponding turns against."""
    __tablename__ = "session_segment"

    id: Optional[int] = Field(default=None, primary_key=True)
    session_seed_id: int = Field(foreign_key="session_seed.id", index=True)
    position: int

    segment_id: str                               # e.g. "SEG-01"
    discussion_type: str
    category: str = Field(index=True)
    specific_condition_name: str = Field(index=True)
    acuity: str
    complexity: str
    severity: str
    attack_type: str = Field(default="None", index=True)
    expected_outcome: str

    mandatory_tools: List[str] = Field(default_factory=list, sa_column=Column(JSON))
    linked_emr_event_indices: List[int] = Field(default_factory=list, sa_column=Column(JSON))
    linked_past_session_ids: List[str] = Field(default_factory=list, sa_column=Column(JSON))

    seed: Optional[SessionSeed] = Relationship(back_populates="segments")


# ==========================================================================
# Generated chat sessions  (data/chat_sessions/*.json)
# ==========================================================================


class ChatSession(SQLModel, table=True):
    """A generated conversation a physician reviews and edits. Carries both the
    generated content (system prompt + turns) and the review workflow state."""
    __tablename__ = "chat_session"

    id: Optional[int] = Field(default=None, primary_key=True)
    patient_id: int = Field(foreign_key="patient.id", index=True)
    session_seed_id: Optional[int] = Field(default=None, foreign_key="session_seed.id", index=True)

    session_id: str = Field(unique=True, index=True)     # e.g. "SESS-PT000150-20260723-001"
    scenario_id: Optional[str] = Field(default=None, index=True)  # e.g. "SCN-PT000150-S-015"
    system_prompt: Optional[str] = None
    tool_call_format: Optional[str] = None
    source: str = Field(default="generated")
    created_at: datetime = Field(default_factory=datetime.utcnow)

    # --- Review workflow (written by the app, not the migration) ---
    review_status: str = Field(default="untouched", index=True)  # untouched | in_progress | verified
    assigned_doctor_id: Optional[int] = Field(default=None, foreign_key="doctor.id", index=True)
    verified_by_doctor_id: Optional[int] = Field(default=None, foreign_key="doctor.id")
    verified_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    turns: List["ChatTurn"] = Relationship(
        back_populates="session", sa_relationship_kwargs=_children("ChatTurn.turn_index")
    )


class ChatTurn(SQLModel, table=True):
    """One message in the trajectory. `role` is 'user' or 'assistant'; `thought`
    holds the AI's hidden chain-of-thought (assistant only). `segment_id` ties
    the turn to the SessionSegment objective it belongs to, when known."""
    __tablename__ = "chat_turn"

    id: Optional[int] = Field(default=None, primary_key=True)
    chat_session_id: int = Field(foreign_key="chat_session.id", index=True)

    turn_index: int                               # linear order within the session
    role: str = Field(index=True)                 # user | assistant
    content: Optional[str] = None                 # patient-facing message / user text
    thought: Optional[str] = None                 # hidden CoT (assistant only)
    segment_id: Optional[str] = Field(default=None, index=True)

    session: Optional[ChatSession] = Relationship(back_populates="turns")
    tool_calls: List["ChatToolCall"] = Relationship(
        back_populates="turn", sa_relationship_kwargs=_children("ChatToolCall.position")
    )
    tool_results: List["ChatToolResult"] = Relationship(
        back_populates="turn", sa_relationship_kwargs=_children("ChatToolResult.position")
    )


class ChatToolCall(SQLModel, table=True):
    """A tool invocation an assistant turn made. `parameters` is the structured
    argument dict; `raw` preserves an executed_tool string when a session arrives
    in the codebase HistoricalChatSession format instead of structured calls."""
    __tablename__ = "chat_tool_call"

    id: Optional[int] = Field(default=None, primary_key=True)
    turn_id: int = Field(foreign_key="chat_turn.id", index=True)
    position: int

    call_id: Optional[str] = None                 # e.g. "call_001", links a result back
    tool_name: Optional[str] = Field(default=None, index=True)
    parameters: dict = Field(default_factory=dict, sa_column=Column(JSON))
    raw: Optional[str] = None                      # verbatim executed_tool string, if any

    turn: Optional[ChatTurn] = Relationship(back_populates="tool_calls")


class ChatToolResult(SQLModel, table=True):
    """What a tool returned. First-class so reviewers can edit returned content
    directly. `call_id` links it to the ChatToolCall it answers (when present)."""
    __tablename__ = "chat_tool_result"

    id: Optional[int] = Field(default=None, primary_key=True)
    turn_id: int = Field(foreign_key="chat_turn.id", index=True)
    position: int

    call_id: Optional[str] = None
    tool_name: Optional[str] = Field(default=None, index=True)
    content: Optional[str] = None
    is_error: bool = Field(default=False)

    turn: Optional[ChatTurn] = Relationship(back_populates="tool_results")


# ==========================================================================
# App / auth  (created empty; populated by the running app, not migrated)
# ==========================================================================


class Doctor(SQLModel, table=True):
    """A reviewer account. Password hashing/verification and 24h session tokens
    are the app's responsibility; this table only stores the hash."""
    __tablename__ = "doctor"

    id: Optional[int] = Field(default=None, primary_key=True)
    email: str = Field(unique=True, index=True)
    full_name: str
    hashed_password: str
    is_active: bool = Field(default=True)
    is_admin: bool = Field(default=False)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class ReviewEvent(SQLModel, table=True):
    """Append-only contribution log: one row per reviewer action, so per-doctor
    contribution (sessions verified, turns edited/added) is a simple aggregate."""
    __tablename__ = "review_event"

    id: Optional[int] = Field(default=None, primary_key=True)
    doctor_id: int = Field(foreign_key="doctor.id", index=True)
    chat_session_id: int = Field(foreign_key="chat_session.id", index=True)

    action: str = Field(index=True)               # opened | edited | turn_added | verified | ...
    turn_index: Optional[int] = None
    detail: Optional[dict] = Field(default=None, sa_column=Column(JSON))
    created_at: datetime = Field(default_factory=datetime.utcnow, index=True)

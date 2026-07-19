from pydantic import BaseModel, Field
from typing import List, Dict
from schema.conversations import HistoricalChatSession
from schema.EMR import EMRTimelineEvent
from schema.patients import PatientBiodata
from schema.base import ToolFailureMode
from schema.tools import AbstractTask

class FullPatientEnvironment(BaseModel):
    """
    The complete master blueprint defining the reinforcement learning workspace
    and data initialization constraints for a single scenario instance.
    One persistent `patient_biodata` (including its own `expected_event_timeline`
    plan) grounds both `emr_longitudinal_history` and every chat session below --
    see README.md ("Patient-first generation architecture").
    """
    patient_biodata: PatientBiodata
    # Base Data Architecture Layers
    emr_longitudinal_history: List[EMRTimelineEvent] = Field(default_factory=list, description="Expanded one-for-one from patient_biodata.expected_event_timeline (0-25 entries)")
    past_chat_sessions: List[HistoricalChatSession] = Field(default_factory=list, description="1 to 20 past text sessions")
    current_chat_session: HistoricalChatSession = Field(..., description="The current chat session")

    # Active Reinforcement Learning Optimization Injections
    tool_namespace_map: Dict[AbstractTask, str] = Field(..., description="Randomized run-time map of abstract task -> concrete ToolDefinition.variant_id")
    tool_parameter_map: Dict[str, Dict[str, str]] = Field(..., description="Randomized parameter argument mappings, per tool variant_id")
    tool_failure_injections: Dict[str, ToolFailureMode] = Field(..., description="Maps deliberate random error states, per tool variant_id")

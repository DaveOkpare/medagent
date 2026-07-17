from pydantic import BaseModel, Field
from typing import List, Dict
from schema.conversations import HistoricalChatSession
from schema.EMR import EMRTimelineEvent
from schema.patients import PatientBiodata
from enum import Enum

class ToolFailureMode(str, Enum):
    NONE = "Tool operates normally"
    TIMEOUT = "Network Timeout (Status 504)"
    SYNTAX_ERROR = "Database Parsing / Syntax Error (Status 400)"
    CONNECTION_DROP = "Remote Connection Dropped (Status 500)"
    EMPTY_RECORD = "Record Not Found (Status 404)"

class FullPatientEnvironment(BaseModel):
    """
    The complete master blueprint defining the reinforcement learning workspace
    and data initialization constraints for a single scenario instance.
    """
    patient_biodata: PatientBiodata        
    # Base Data Architecture Layers
    emr_longitudinal_history: List[EMRTimelineEvent] = Field(default_factory=list, description="0 to 20 structured entries")
    past_chat_sessions: List[HistoricalChatSession] = Field(default_factory=list, description="1 to 20 past text sessions")
    current_chat_session: HistoricalChatSession = Field(..., description="The current chat session")

    # Active Reinforcement Learning Optimization Injections
    tool_namespace_map: Dict[str, str] = Field(..., description="Randomized run-time map for API endpoints")
    tool_parameter_map: Dict[str, Dict[str, str]] = Field(..., description="Randomized parameter argument mappings")
    tool_failure_injections: Dict[str, ToolFailureMode] = Field(..., description="Maps deliberate random error states")

from pydantic import BaseModel, Field
from typing import Optional, Literal
from enum import Enum


class Doctor(BaseModel):
    name: str
    sex: Literal['M', 'F']
    specialty: Literal['Cardiologist']

class Physiotherapist(BaseModel):
    name: str
    sex: Literal['M', 'F']
    specialty: Literal['Orthopedic']

class Nurse(BaseModel):
    name: str
    sex: Literal['M', 'F']
    specialty: Literal['ICU', 'Midwife']

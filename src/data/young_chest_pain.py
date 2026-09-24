"""
Age-appropriate causes for severe chest pain in a patient too young for coronary disease.

Fourteen encounters put a 15- to 25-year-old on a full acute-coronary-syndrome pathway --
aspirin loading, therapeutic enoxaparin, "ischaemic features mandate an ACS pathway" -- on the
strength of one template written for a 60-year-old. Atherosclerotic infarction is not what
causes this presentation at that age, and the treatment that follows from it is wrong: an
antiplatelet and an anticoagulant are actively harmful in pericarditis.

Each `Presentation` here is a real cause of acute chest pain in a young adult, written out in
full -- history, examination, reasoning, investigations and treatment -- so that the encounters
that move onto them do not all become the same note. Which one an encounter takes is decided by
what its own record already shows: a documented ST change and a clear chest point one way,
hypoxaemia another, a reproducible costochondral tenderness a third.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

PULMONARY_EMBOLISM_AGE_RANGE = (18.0, 49.0)


@dataclass(frozen=True)
class Drug:
    """One order a presentation carries."""

    drug_name: str
    dosage: float
    dosage_unit: str
    route: str
    frequency: str
    duration: str

    def as_record(self) -> Dict[str, object]:
        """The order in the shape an encounter stores it."""
        return {"drug_name": self.drug_name, "dosage": self.dosage, "dosage_unit": self.dosage_unit,
                "route": self.route, "frequency": self.frequency, "duration": self.duration,
                "adherence_status_verified": True}


# How the corpus writes each severity inside a sentence.
SEVERITY_IN_PROSE: Dict[str, str] = {
    "Stable": "stable", "Mild": "mild", "Moderate": "moderate", "Severe": "severe",
    "Life Threatening": "life-threatening",
}


@dataclass(frozen=True)
class Presentation:
    """A complete, internally consistent account of one cause of chest pain."""

    diagnosis: str
    icd10_code: str
    history: str                  # formatted with the patient's first name
    examination: str              # replaces everything after the vital-sign prefix
    reasoning: str                # the sentence after "<diagnosis>, <severity> presentation."
    investigations: Tuple[str, ...]
    drugs: Tuple[Drug, ...]
    directions: Tuple[str, ...]   # numbered plan items that follow the drug lines
    summary_complaint: str = ""   # the complaint as the planned timeline summarises it
    summary_plan: str = ""        # the plan as the planned timeline summarises it
    severity: Optional[str] = None            # when the cause changes how severe this is
    vitals: Dict[str, object] = field(default_factory=dict)


MYOPERICARDITIS = Presentation(
    diagnosis="Acute myopericarditis",
    icd10_code="I30.9",
    history=("{first} presents with sharp left-sided chest pain since this morning, worse lying flat and on "
             "deep breathing and easier sitting forward, about two weeks after a flu-like illness. No tearing "
             "back pain, no calf swelling, no fainting."),
    examination=("Uncomfortable but not distressed, tachycardic, a soft scratchy rub at the left sternal edge, "
                 "chest clear, ECG with widespread concave ST elevation and PR depression."),
    reasoning=("Positional pleuritic pain after a viral prodrome, with widespread concave ST elevation and PR "
               "depression, is pericardial rather than coronary; the raised troponin marks myocardial "
               "involvement, which is what makes admission and rhythm monitoring necessary at this age."),
    investigations=("Cardiac Troponin I (0 and 3 hours)", "C-Reactive Protein", "Echocardiogram", "Chest XRAY"),
    drugs=(Drug("ibuprofen", 600.0, "mg", "oral", "three times daily", "14 days"),
           Drug("colchicine", 0.5, "mg", "oral", "once daily", "3 months")),
    directions=("Admitted for rhythm monitoring and echocardiography; no antiplatelet or anticoagulant, which "
                "would risk bleeding into the pericardium.",
                "No competitive sport for 3 months; return immediately with breathlessness at rest, fainting, "
                "or pain that keeps worsening."),
    summary_complaint=("sharp left-sided chest pain worse lying flat and easier sitting forward, two weeks after a flu-like illness"),
    summary_plan=("ibuprofen for 14 days with colchicine for 3 months, admitted for rhythm monitoring and echocardiography, no antiplatelet or anticoagulant, and no competitive sport for 3 months")
)

PULMONARY_EMBOLISM = Presentation(
    diagnosis="Pulmonary embolism",
    icd10_code="I26.99",
    history=("{first} presents with sudden right-sided pleuritic chest pain and breathlessness since this "
             "morning, on a combined oral contraceptive and off her feet after a long bus journey. No "
             "haemoptysis, no fever, no calf pain."),
    examination=("Breathless at rest and anxious, tachycardic and tachypnoeic, chest clear with no focal signs, "
                 "calves soft and equal, ECG sinus tachycardia."),
    reasoning=("Sudden pleuritic pain with hypoxaemia on a clear chest, in a young woman on combined oral "
               "contraception after prolonged immobility, is embolic rather than coronary; the Wells score and "
               "CT pulmonary angiogram settle it."),
    investigations=("Cardiac Troponin I (0 and 3 hours)", "D-Dimer", "CT Pulmonary Angiogram", "Chest XRAY"),
    drugs=(Drug("enoxaparin", 0.0, "mg", "subcutaneous", "every 12 hours", "5 days (1 mg/kg)"),),
    directions=("Therapeutic anticoagulation started on clinical probability before imaging; combined oral "
                "contraceptive stopped and an alternative method discussed.",
                "Return immediately with fainting, worsening breathlessness or coughing blood."),
    vitals={"PR": 118, "RR": 26, "oxygen_saturation_pct": 92},
    summary_complaint=("sudden right-sided pleuritic chest pain and breathlessness on a combined oral contraceptive after a long bus journey"),
    summary_plan=("therapeutic enoxaparin started on clinical probability before imaging, CT pulmonary angiogram arranged, and the combined oral contraceptive stopped")
)

STIMULANT_VASOSPASM = Presentation(
    diagnosis="Stimulant-related coronary vasospasm",
    icd10_code="I20.1",
    history=("{first} presents with crushing central chest pain that began a couple of hours ago, after a long "
             "night chewing khat with friends. No tearing back pain, no calf swelling, no fever."),
    examination=("Pale and sweaty with ongoing pain, tachycardic and mildly hypertensive, chest clear, ECG with "
                 "ST-segment elevation that settles as the pain eases."),
    reasoning=("Ischaemic ECG change in a young adult after heavy stimulant use is vasospasm rather than "
               "atherosclerotic occlusion; a beta-blocker is withheld because unopposed alpha stimulation makes "
               "the spasm worse."),
    investigations=("Cardiac Troponin I (0 and 3 hours)", "Urine Drug Screen", "Chest XRAY"),
    drugs=(Drug("aspirin", 300.0, "mg", "oral", "every 24 hours", "single loading dose"),
           Drug("glyceryl trinitrate", 500.0, "micrograms", "sublingual", "as needed", "for ongoing pain"),
           Drug("diazepam", 5.0, "mg", "oral", "once", "single dose")),
    directions=("Serial ECG and troponin with cardiology review; no beta-blocker.",
                "Counselled that stopping khat is what prevents this recurring; return immediately if the pain "
                "comes back or lasts more than 15 minutes."),
    vitals={"BP": "148/92"},
    summary_complaint=("crushing central chest pain after a long night chewing khat"),
    summary_plan=("aspirin, sublingual glyceryl trinitrate and a single dose of diazepam with serial ECG and troponin, no beta-blocker, and counselling that stopping khat prevents recurrence")
)

COSTOCHONDRITIS = Presentation(
    diagnosis="Costochondritis",
    icd10_code="M94.0",
    history=("{first} presents with left-sided chest pain since this morning, sharper on pressing the spot and "
             "on twisting. No radiation to arm or jaw, no sweating, no haemoptysis, no calf swelling."),
    examination=("Comfortable at rest, reproducible tenderness over the left costochondral junctions, heart "
                 "sounds normal, chest clear, ECG normal sinus rhythm."),
    reasoning=("Pain reproduced by pressing the costochondral junctions, with a normal ECG and a normal troponin "
               "at 0 and 3 hours, is chest-wall rather than cardiac, and needs analgesia and a safety net rather "
               "than an ischaemia pathway."),
    investigations=("Cardiac Troponin I (0 and 3 hours)", "Chest XRAY"),
    drugs=(Drug("ibuprofen", 400.0, "mg", "oral", "three times daily", "5 days"),),
    directions=("Outpatient review if the pain has not settled in a week.",
                "Call emergency services for pain lasting more than 15 minutes, sweating, breathlessness or "
                "fainting."),
    summary_complaint=("left-sided chest pain sharper on pressing the spot and on twisting"),
    summary_plan=("ibuprofen for 5 days with outpatient review in a week and a safety net for pain lasting more than 15 minutes"),
    severity="Mild",
)

# Causes that can carry a documented ischaemic ECG change, in the order they are offered.
ISCHAEMIC_LOOKING: Tuple[Presentation, ...] = (MYOPERICARDITIS, STIMULANT_VASOSPASM, PULMONARY_EMBOLISM)


def eligible(presentation: Presentation, sex: str, age: float) -> bool:
    """Whether a patient can plausibly have this cause.

    Args:
        presentation: The candidate cause.
        sex: The patient's recorded sex.
        age: The patient's age at the encounter.

    Returns:
        `True` when nothing about the patient rules it out.
    """
    if presentation is not PULMONARY_EMBOLISM:
        return True
    low, high = PULMONARY_EMBOLISM_AGE_RANGE
    return sex.upper().startswith("F") and low <= age <= high

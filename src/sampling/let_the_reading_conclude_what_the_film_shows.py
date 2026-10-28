"""Give a radiology reading something to say that its own findings do not already say.

Three hundred and eighty-eight of the corpus's three thousand two hundred and forty-five imaging
studies carry a `clinical_impression` that is not a reading at all. Three hundred and eleven repeat
the `description` word for word -- "Displaced midshaft fractures of the radius and ulna" as both
the finding and the conclusion drawn from it. Sixty-six are a fragment of it, because one sentence
was cut at its semicolon and half of it filed as the reading: a cardiomegaly film concluded "no
infiltrates or pleural effusion", a resolving oedema concluded "cardiac silhouette unchanged". And
eleven say "Not stated" in both fields, six of those while the finding sits in a stray `result`
key the shape has no place for.

A radiologist's findings describe; the reading names the entity and what follows from it. Each of
the hundred and sixty-three distinct findings here is given a reading written for it, from its own
words and from the diagnosis the visit is about: the knee's narrowing and osteophytes become
"Bilateral medial compartment osteoarthritis, moderate", the ulcer's absent periosteal reaction
becomes "No radiographic evidence of underlying osteomyelitis", and a serial film's resolution
becomes the state of the oedema rather than a list of what is no longer there.

Three fragments are left as they are, because a fragment can be the reading: a head computed
tomograph whose findings end "No acute intracranial abnormality" is already concluding, and
"Left haemopneumothorax" is the entity its own findings measure.

The studies with nothing in them are filled from their own records, which all still hold the
finding somewhere -- in the stray key, in the daily notes ("a chest radiograph on admission showed
mild pulmonary congestion which cleared by the second day"), or in the operative log that says
what the follow-up film is looking at. Nothing is invented: a study whose record says nothing
about it would be left alone and reported.

Two findings carried text that is not a finding -- an "Impression:" label and a sentence about
nasal oxygen -- and two more were filed with no anatomical site while describing a chest. The
stray `result`, `study_type`, `imaging_type`, `body_part` and `impression` keys go once their
contents are in the fields the shape holds.

Usage:
    python src/sampling/let_the_reading_conclude_what_the_film_shows.py [--dry-run]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write

DATA_DIR = ROOT / "data"
COHORT_FILES = {"main": "emr.json", "eval": "emr_eval.json"}

# What a field the corpus never filled in looks like. Only these are written over, so a study
# this pass has already filled is finished with.
A_FIELD_LEFT_UNSAID = ("Not stated", "", "None", "Digital Radiography (X-Ray)")
# A reading that is a fragment of its own findings but is nonetheless a reading.
A_FRAGMENT_THAT_CONCLUDES = ("no acute intracranial abnormality", "left haemopneumothorax")
# Keys the imaging shape has no place for. Their contents reach the fields it does hold first.
A_KEY_THE_SHAPE_DOES_NOT_HOLD = ("result", "study_type", "imaging_type", "body_part", "impression")

# What each finding should be read as: the entity it shows and what follows from it.
AS_THE_FILM_IS_READ: Dict[str, str] = {
    # Bone, joint and soft tissue.
    "Anterior dislocation of the humeral head, no fracture; congruent joint after reduction":
        "Anterior glenohumeral dislocation, reduced and congruent",
    "Biconvex 16.6\u202fmm left temporal extradural haematoma with 5.3\u202fmm midline shift and overlying skull fracture":
        "Acute left temporal extradural haematoma with mass effect",
    "Comminuted midshaft tibial fracture with overlying soft tissue gas":
        "Open comminuted fracture of the tibial shaft",
    "Cortical thickening with a sequestrum and involucrum in the mid tibia":
        "Chronic osteomyelitis of the tibia with an established sequestrum",
    "Cupping, splaying and fraying of the distal radial and ulnar metaphyses":
        "Active rickets at the wrists",
    "Displaced midshaft femoral fracture": "Closed femoral shaft fracture, displaced and unstable",
    "Displaced midshaft fractures of the radius and ulna":
        "Closed displaced both-bone forearm shaft fracture",
    "Distal radius fracture with dorsal angulation, no intra\u2011articular extension":
        "Extra-articular distal radius fracture with dorsal angulation",
    "Dorsally angulated distal radius fracture, satisfactory position after reduction":
        "Distal radius fracture, reduced and in satisfactory position",
    "Medial joint space narrowing, osteophytes and subchondral sclerosis bilaterally":
        "Bilateral medial compartment osteoarthritis, moderate",
    "Multiple acute and healed fractures of femur and tibia consistent with chronic neglect; no new dislocations":
        "Fractures of several ages in one limb, raising concern for repeated injury",
    "No periosteal reaction or bone destruction beneath the ulcer":
        "No radiographic evidence of underlying osteomyelitis",
    "No radio-opaque foreign body or bone involvement":
        "No retained foreign body and no osteomyelitis",
    "No radio\u2011opaque foreign body or bone involvement":
        "No foreign body retained and no bony infection",
    "Normal glenohumeral joint without arthritis or calcification":
        "Normal shoulder radiograph; adhesive capsulitis is a clinical diagnosis",
    "Periapical radiolucency at the root apex of the lower first molar":
        "Odontogenic abscess arising from the lower first molar",
    "Sclerotic lesions in L3 and L4 vertebral bodies consistent with metastases":
        "Sclerotic lumbar metastases, in keeping with prostatic primary",
    "Soft tissue swelling without bone destruction":
        "Soft tissue infection with no radiographic osteomyelitis",
    "Subcutaneous gas tracking along fascial planes":
        "Gas-forming soft tissue infection, in keeping with necrotising fasciitis",
    "Transverse midshaft tibial fracture with fibular fracture, minimal displacement":
        "Closed tibia and fibula shaft fractures, alignment acceptable",
    "Transverse midshaft tibial fracture with fibular fracture, minimal displacement.":
        "Closed tibia and fibula shaft fractures in acceptable alignment",
    "Undisplaced midshaft ulnar (nightstick) fracture": "Isolated undisplaced ulnar shaft fracture",
    "Undisplaced midshaft ulnar (night\u2011stick) fracture":
        "Isolated ulnar shaft fracture without displacement",
    # Head and neck.
    "Cholesteatoma confined to attic and mastoid, no intracranial extension, facial nerve canal intact.":
        "Cholesteatoma limited to the attic and mastoid, facial nerve canal spared",
    "Extensive attic cholesteatoma eroding the ossicular chain, mastoid air cell opacification, no intracranial extension, facial nerve canal intact.":
        "Attic cholesteatoma with ossicular erosion and mastoiditis, no intracranial extension",
    "Extensive attic cholesteatoma with mastoid air cell involvement; no intracranial extension, no venous sinus thrombosis.":
        "Cholesteatoma with mastoiditis, suitable for mastoidectomy",
    "Extensive cholesteatoma involving epitympanum, antrum and mastoid air cells; no intracranial extension or venous sinus thrombosis.":
        "Extensive cholesteatoma with mastoid involvement, no intracranial complication",
    "Extensive left cholesteatoma involving the attic and mastoid air cells, erosion of ossicular chain, no intracranial or dural involvement.":
        "Left cholesteatoma with ossicular erosion, dura uninvolved",
    "No haemorrhage or infarct, no mass effect.": "No acute intracranial abnormality",
    "No residual extradural collection, midline shift resolved, post\u2011craniotomy changes noted":
        "Satisfactory post-operative appearance with no residual collection",
    "Opacified mastoid air cells, erosion of the scutum, large attic cholesteatoma with soft\u2011tissue density extending into the antrum; no intracranial extension or sigmoid sinus thrombosis.":
        "Attic cholesteatoma with scutum erosion and mastoiditis, no intracranial complication",
    # Liver, abdomen and pelvis.
    "4.2 cm irregular enhancing mass on the posterior bladder wall with wall calcification, no hydronephrosis or lymphadenopathy":
        "Bladder wall tumour without upper tract obstruction or nodal spread",
    "5.8 mm calculus at the right vesicoureteric junction with mild hydronephrosis":
        "Obstructing right distal ureteric calculus",
    "Circumferential mid-oesophageal wall thickening over 6.2 cm with enlarged paraoesophageal nodes, no liver lesions":
        "Mid-oesophageal tumour with regional nodes, no hepatic metastases",
    "Circumferential mid-oesophageal wall thickening over 6.3 cm with enlarged paraoesophageal nodes, no liver lesions":
        "Locally advanced mid-oesophageal tumour with nodal involvement",
    "Free fluid in the splenorenal recess and pelvis \u2013 positive FAST":
        "Haemoperitoneum on FAST",
    "Irregular sigmoid wall thickening 5.1 cm with pericolic nodes, no distant metastases":
        "Sigmoid tumour with pericolic nodes, no distant spread",
    "Minimal residual fluid, no new collection, drains visualised and low output":
        "Satisfactory post-operative abdomen, drains functioning",
    "Single 4\u202fcm hypoechoic lesion in right hepatic lobe consistent with amoebic liver abscess.":
        "Small solitary amoebic liver abscess",
    "Single 5\u202fcm hypoechoic lesion in right hepatic lobe consistent with amoebic liver abscess; no biliary dilatation.":
        "Amoebic abscess of the right lobe, no ductal obstruction",
    "Single 5\u202fcm hypoechoic lesion in right hepatic lobe consistent with an amoebic liver abscess.":
        "Solitary amoebic abscess in the right hepatic lobe",
    "Single 5\u202fcm hypoechoic lesion in right hepatic lobe, consistent with amoebic abscess.":
        "Single amoebic abscess of the right hepatic lobe",
    "Single 5\u202fcm hypoechoic lesion in the right hepatic lobe consistent with an amoebic liver abscess; no biliary dilatation.":
        "Amoebic liver abscess, no biliary obstruction",
    "Single 6\u202fcm hypoechoic lesion in right hepatic lobe consistent with amoebic liver abscess; surrounding liver parenchyma mildly heterogeneous.":
        "Amoebic liver abscess with reactive change in the adjacent parenchyma",
    "Single 6\u202fcm hypoechoic lesion in the right hepatic lobe consistent with an amoebic liver abscess":
        "Solitary right lobe amoebic abscess",
    "Single 7\u202fcm hypoechoic lesion in right hepatic lobe consistent with amoebic abscess; no biliary obstruction.":
        "Large solitary amoebic abscess, biliary tree uninvolved",
    "Single hypoechoic collection measuring 6\u202fcm in the right hepatic lobe, consistent with an amoebic liver abscess.":
        "Solitary amoebic collection in the right lobe",
    "Single hypoechoic lesion 4\u202fcm in right hepatic lobe consistent with amoebic liver abscess; mild hepatomegaly.":
        "Small amoebic abscess on an enlarged liver",
    "Single hypoechoic lesion 5\u202fcm in right hepatic lobe, consistent with amoebic abscess; no biliary dilatation.":
        "Solitary amoebic abscess, biliary tree clear",
    "Single hypoechoic lesion 5\u202fcm in right hepatic lobe, consistent with amoebic abscess; no intra\u2011hepatic biliary dilatation.":
        "Amoebic abscess of the right lobe, intrahepatic ducts normal",
    "Single hypoechoic lesion 6\u202fcm in diameter in right hepatic lobe, no intra\u2011hepatic duct dilatation.":
        "Right lobe hepatic abscess, ducts undilated",
    "Single hypoechoic lesion 6\u202fcm in right hepatic lobe consistent with amoebic liver abscess.":
        "Unilocular amoebic liver abscess",
    "Single hypoechoic lesion in right hepatic lobe measuring 6.2 cm consistent with amoebic liver abscess":
        "Solitary amoebic liver abscess of the right lobe",
    "Single hypoechoic lesion measuring 6\u202fcm in the right hepatic lobe, consistent with an amoebic liver abscess":
        "Right lobe amoebic abscess, no second collection",
    "Single right\u2011lobe hypoechoic lesion measuring 6\u202fcm consistent with amoebic liver abscess; no biliary dilatation.":
        "Solitary amoebic abscess, biliary tree normal",
    "Single right\u2011lobe liver abscess measuring 6\u202fcm, no intra\u2011abdominal free fluid.":
        "Right lobe liver abscess, unruptured",
    # Heart and lungs.
    "Bilateral basal infiltrates consistent with pulmonary oedema, cardiomegaly.":
        "Cardiogenic basal pulmonary oedema",
    "Bilateral basal infiltrates consistent with pulmonary oedema.": "Basal pulmonary oedema",
    "Bilateral bibasal infiltrates consistent with pulmonary oedema.": "Bibasal pulmonary oedema",
    "Bilateral bibasal infiltrates with mild interstitial oedema consistent with fluid overload.":
        "Fluid overload with bibasal oedema",
    "Bilateral interstitial infiltrates consistent with pulmonary congestion and mild pleural effusions.":
        "Pulmonary congestion with small effusions",
    "Bilateral interstitial infiltrates with mild pleural effusions consistent with pulmonary oedema.":
        "Pulmonary oedema with small bilateral effusions",
    "Bilateral interstitial infiltrates with prominent hilar vascular markings consistent with pulmonary oedema; cardiomegaly noted.":
        "Pulmonary oedema of cardiac origin",
    "Bilateral perihilar vascular congestion with mild interstitial oedema; cardiac silhouette mildly enlarged.":
        "Perihilar congestion with mild cardiomegaly",
    "Cardiac silhouette normal, no pulmonary congestion, no pleural effusion.":
        "Normal cardiothoracic appearance",
    "Cardiomegaly with bilateral interstitial infiltrates and basal congestion \u2013 consistent with pulmonary oedema.":
        "Pulmonary oedema complicating atrial fibrillation",
    "Cardiomegaly with bilateral interstitial infiltrates consistent with pulmonary congestion; small pleural effusions.":
        "Congestive cardiac failure with small effusions",
    "Cardiomegaly with bilateral interstitial infiltrates consistent with pulmonary oedema; no pneumothorax.":
        "Cardiogenic pulmonary oedema",
    "Cardiomegaly with bilateral interstitial oedema, prominent hilar vessels, no pneumothorax.":
        "Cardiogenic interstitial oedema with hilar prominence",
    "Cardiomegaly with mild pulmonary congestion; no infiltrates or pleural effusion.":
        "Cardiomegaly with mild congestion, no consolidation",
    "Cardiomegaly with mild pulmonary vascular congestion; no infiltrates or pleural effusion.":
        "Mild vascular congestion on an enlarged heart",
    "Cardiomegaly with pulmonary congestion, interstitial oedema.": "Decompensated cardiac failure",
    "Cardiothoracic ratio mildly increased, no acute infiltrates, no pleural effusion. No pulmonary oedema.":
        "Mild cardiomegaly without pulmonary oedema",
    "Chest radiograph shows mild bilateral interstitial oedema and cardiomegaly consistent with chronic heart failure; no infiltrates.":
        "Chronic heart failure with mild interstitial oedema",
    "Clear lung fields, no infiltrates, normal cardiac silhouette.": "Normal chest radiograph",
    "Clear lung fields, resolution of previous basal congestion.":
        "Basal congestion fully resolved",
    "Clear lung fields, resolution of previous perihilar infiltrates, cardiac size unchanged.":
        "Perihilar infiltrates resolved",
    "Clearer vascular markings, resolution of prior congestion, no new infiltrates.":
        "Decongestion achieved, no new disease",
    "Dense right lower lobe consolidation with small parapneumonic effusion":
        "Lobar pneumonia with a complicating effusion",
    "Extensive bilateral consolidation with left pleural effusion":
        "Severe bilateral pneumonia with a left effusion",
    "Improved vascular markings, cardiomegaly unchanged, no new infiltrates.":
        "Vascular congestion improved, heart size unchanged",
    "Improvement noted; vascular markings reduced, lung fields clear.":
        "Radiological improvement after treatment",
    "Marked reduction in alveolar opacities, residual mild interstitial changes.":
        "Alveolar oedema largely cleared",
    "Marked reduction in interstitial markings with resolution of bibasal congestion.":
        "Marked improvement in pulmonary congestion",
    "Marked reduction in vascular congestion, resolution of most Kerley B lines, pleural effusions minimal, indicating clearance of pulmonary oedema.":
        "Pulmonary oedema largely cleared after diuresis",
    "Marked reduction of interstitial markings, clear lung fields, no congestion.":
        "Interstitial oedema cleared",
    "Marked reduction of interstitial markings, near\u2011complete resolution of pulmonary congestion.":
        "Pulmonary congestion nearly resolved",
    "Mild basal congestion with interstitial fluid, no infiltrates.":
        "Basal pulmonary congestion, mild",
    "Mild basal congestion with modest cardiomegaly; no pleural effusion.":
        "Mild basal congestion with modest cardiac enlargement",
    "Mild basal infiltrates with interstitial oedema; cardiac silhouette within normal limits.":
        "Mild basal interstitial oedema, heart size normal",
    "Mild bilateral basal haziness consistent with early pulmonary congestion, no pleural effusion.":
        "Early basal pulmonary congestion",
    "Mild bilateral basal haziness consistent with early pulmonary congestion; cardiac silhouette within normal limits.":
        "Early basal congestion on a normal-sized heart",
    "Mild bilateral basal infiltrates consistent with early pulmonary congestion; cardiac silhouette within normal limits.":
        "Early pulmonary congestion, heart size normal",
    "Mild bilateral basal infiltrates consistent with pulmonary congestion; cardiac silhouette mildly enlarged.":
        "Basal congestion with mild cardiomegaly",
    "Mild bilateral basal infiltrates with interstitial oedema, small pleural effusions consistent with early pulmonary congestion; cardiac silhouette normal size.":
        "Early congestion with small effusions, heart size normal",
    "Mild bilateral interstitial infiltrates consistent with pulmonary congestion; cardiac silhouette mildly enlarged.":
        "Mild interstitial congestion with cardiomegaly",
    "Mild bilateral interstitial markings consistent with mild pulmonary congestion; no overt oedema.":
        "Mild congestive interstitial change",
    "Mild bilateral perihilar interstitial oedema without pleural effusion.":
        "Mild perihilar interstitial oedema",
    "Mild bilateral vascular congestion and interstitial markings consistent with early pulmonary oedema; no infiltrates.":
        "Early pulmonary oedema without consolidation",
    "Mild cardiomegaly with interstitial oedema consistent with fluid overload.":
        "Fluid overload on an enlarged heart",
    "Mild cardiomegaly with interstitial pulmonary oedema; no consolidation.":
        "Cardiogenic interstitial oedema, mild",
    "Mild interstitial congestion with slight perihilar haziness, no pleural effusion.":
        "Early pulmonary venous congestion",
    "Mild interstitial fluid noted in lower zones, consistent with early congestion; otherwise unchanged.":
        "Early lower zone congestion, otherwise stable",
    "Mild interstitial markings consistent with early congestion, no infiltrates, cardiac silhouette within normal limits.":
        "Early congestion on a normal-sized heart",
    "Mild interstitial markings consistent with early congestion, small bilateral pleural effusions.":
        "Early congestion with bilateral small effusions",
    "Mild interstitial oedema with perihilar haze, no consolidation.":
        "Early interstitial pulmonary oedema",
    "Mild interstitial oedema with slightly enlarged cardiac silhouette; no infiltrates.":
        "Mild interstitial oedema, borderline heart size",
    "Mild interstitial oedema with vascular congestion, no pleural effusion.":
        "Mild pulmonary oedema of venous origin",
    "Mild interstitial oedema with vascular redistribution; no pleural effusion.":
        "Pulmonary venous hypertension with mild oedema",
    "Mild pulmonary congestion and cardiomegaly without infiltrates.":
        "Mild congestion on an enlarged heart",
    "Mild pulmonary congestion with basal crackles and mild cardiomegaly.":
        "Mild cardiogenic pulmonary congestion",
    "Mild pulmonary congestion with basal crackles, no infiltrates.":
        "Mild pulmonary congestion without consolidation",
    "Mild pulmonary congestion with basal crackles; cardiac silhouette normal size.":
        "Mild congestion, heart size normal",
    "Mild pulmonary congestion with interstitial oedema; no infiltrates.":
        "Mild interstitial pulmonary congestion",
    "Mild pulmonary vascular congestion with basal crackles; no overt infiltrates.":
        "Mild venous congestion without consolidation",
    "Mild pulmonary vascular congestion with interstitial markings, no infiltrates.":
        "Mild pulmonary venous congestion",
    "Mild pulmonary vascular congestion, no infiltrates.": "Mild vascular congestion only",
    "Mild pulmonary venous congestion and slight cardiomegaly, no infiltrates.":
        "Mild venous congestion with slight cardiac enlargement",
    "Mild pulmonary venous congestion with interstitial oedema, cardiomegaly, no infiltrates.":
        "Cardiogenic venous congestion with interstitial oedema",
    "Mildly dilated left atrium, normal left ventricular systolic function, no mitral stenosis \u2013 consistent with non\u2011valvular atrial fibrillation.":
        "Non-valvular atrial fibrillation with preserved systolic function",
    "Moderate bilateral perihilar infiltrates suggesting pulmonary congestion; no pleural effusion.":
        "Moderate perihilar pulmonary congestion",
    "No evidence of congestion; lungs clear.": "No radiological evidence of congestion",
    "Normal lung fields, no congestion.": "Lungs clear with no congestive change",
    "PA and lateral views demonstrate cardiomegaly and diffuse pulmonary oedema; no focal infiltrates. Kerley B lines and small pleural effusions consistent with fluid overload.":
        "Cardiogenic pulmonary oedema with fluid overload",
    "Reduced interstitial markings compared with prior film; cardiomegaly unchanged.":
        "Improvement since the previous film",
    "Reduced interstitial markings, cardiac silhouette unchanged; signs of congestion markedly improved.":
        "Congestion markedly improved",
    "Reduced interstitial markings, clear lung fields, cardiac silhouette unchanged.":
        "Interstitial congestion improving",
    "Reduced interstitial markings, improved vascular congestion, persistent cardiomegaly.":
        "Congestion improving on a persistently enlarged heart",
    "Reduced interstitial oedema, clearing of pulmonary congestion.":
        "Oedema clearing after treatment",
    "Reduced vascular congestion, clearing of basal infiltrates, heart size unchanged \u2013 improvement after diuresis.":
        "Response to diuresis",
    "Repeat chest radiograph demonstrates resolution of interstitial fluid with clear lung fields; cardiac silhouette unchanged.":
        "Interstitial fluid cleared",
    "Resolution of basal congestion, cardiac silhouette unchanged, lungs clear.":
        "Basal congestion resolved, heart size stable",
    "Resolution of basal haziness, clear lung fields, cardiac silhouette unchanged.":
        "Basal haziness resolved",
    "Resolution of basal haziness, clear lung fields; no pleural effusion.":
        "Basal congestion resolved",
    "Resolution of basal infiltrates, clear lung fields, cardiac size stable.":
        "Basal infiltrates resolved, heart size stable",
    "Resolution of basal infiltrates, decreased vascular congestion, heart size unchanged.":
        "Oedema resolved on an unchanged heart size",
    "Resolution of basal infiltrates, lung fields clear, no evidence of oedema.":
        "No residual congestive change",
    "Resolution of basal infiltrates, lungs clear, no pleural effusion; consistent with improving pulmonary oedema.":
        "Pulmonary oedema improving",
    "Resolution of basal infiltrates, no pleural effusion, lungs clear; no new infiltrates.":
        "Congestion resolved with no new disease",
    "Resolution of basal infiltrates, pulmonary vascular markings decreased, no new consolidation.":
        "Basal oedema resolved",
    "Resolution of basal infiltrates; lung fields clear.": "Basal infiltrates cleared",
    "Resolution of basal infiltrates; lungs clear.": "Basal infiltrates resolved",
    "Resolution of bibasal infiltrates, lung fields clear with only faint residual interstitial markings.":
        "Near-complete resolution of the bibasal oedema",
    "Resolution of interstitial infiltrates, clear lung fields, cardiac silhouette unchanged.":
        "Interstitial congestion resolved",
    "Resolution of interstitial markings, clear lung fields, no residual congestion.":
        "No residual pulmonary congestion",
    "Resolution of interstitial markings, heart size unchanged, no new infiltrates.":
        "Interstitial congestion resolved, heart size unchanged",
    "Resolution of interstitial markings, lungs clear, no pleural effusion.":
        "Interstitial oedema resolved",
    "Resolution of interstitial markings, pleural spaces clear, cardiac silhouette unchanged.":
        "Congestion and effusions resolved",
    "Resolution of interstitial markings; lungs clear.": "Interstitial markings resolved",
    "Resolution of interstitial oedema, cardiac silhouette normalised; lungs clear.":
        "Oedema resolved and heart size normal",
    "Resolution of interstitial oedema, vascular markings normalised; no new infiltrates.":
        "Interstitial oedema fully resolved",
    "Resolution of majority of interstitial infiltrates, reduced vascular congestion, cardiac silhouette unchanged; compatible with improving heart failure.":
        "Heart failure improving radiologically",
    "Resolution of most interstitial markings, cardiac silhouette unchanged, no new infiltrates; suggests decongestion.":
        "Decongestion in progress",
    "Resolution of perihilar congestion, pulmonary fields clear, no pleural effusion.":
        "Perihilar congestion resolved",
    "Resolution of previous congestion, clear lung fields.": "Pulmonary congestion resolved",
    "Resolution of previous congestion, lung fields clear.": "Congestion resolved",
    "Resolution of previous interstitial changes, lung fields clear, no new infiltrates.":
        "Interstitial changes resolved",
    "Resolution of previous interstitial changes, lungs clear.":
        "Previous interstitial changes resolved",
    "Resolution of previously noted interstitial markings; lung fields clear.":
        "Interstitial markings no longer present",
    "Resolution of previously noted pulmonary congestion; cardiac silhouette unchanged.":
        "Congestion resolved on a stable heart size",
    "Resolution of pulmonary congestion, clear lung fields, cardiac silhouette unchanged.":
        "Pulmonary congestion fully resolved",
    "Resolution of vascular congestion, clear lung fields, no pleural effusion.":
        "Complete resolution of the pulmonary oedema",
    "Significant reduction in vascular congestion; clear lung fields, no pleural effusion.":
        "Vascular congestion largely resolved",
}


# Two studies whose findings carry text that is not a finding -- a reading's own label, and a
# sentence of management that belongs in the note -- and whose readings were the cut-off tail of
# that same sentence. The patient, the visit, the study, the field, the passage and its correction.
AS_THE_STUDY_SHOULD_READ: Dict[str, Tuple[Tuple[int, int, str, str, str], ...]] = {
    "EV000163": ((4, 0, "description",
                  "No haemorrhage or infarct, no mass effect. Impression: no acute intracranial "
                  "abnormality.",
                  "No haemorrhage or infarct, no mass effect."),
                 (4, 0, "clinical_impression", "Impression: no acute intracranial abnormality.",
                  "No acute intracranial abnormality")),
    "EV000342": ((3, 1, "description",
                  "Moderate bilateral perihilar infiltrates suggesting pulmonary congestion; no "
                  "pleural effusion. Patient placed on low‑flow nasal oxygen.",
                  "Moderate bilateral perihilar infiltrates suggesting pulmonary congestion; no "
                  "pleural effusion."),
                 (3, 1, "clinical_impression", "Patient placed on low‑flow nasal oxygen.",
                  "Moderate perihilar pulmonary congestion")),
}

# The studies filed with "Not stated" in both fields. Each record still holds its finding: six in
# the stray `result` key, and five in the prose -- PT000135's daily notes say the admission film
# showed a congestion that had cleared by the second day, PT000349's say the pre-operative scan
# showed a left cholesteatoma reaching the mastoid with no intracranial extension, and PT001124's
# operative log says a uniplanar external fixator was applied across the tibia.
#
# PT000135's and PT000349's descriptions carry a finding their prose does not:
# `let_a_radiology_report_be_filed_as_a_study` found each film filed a second time as a lab
# panel, and the duplicate named a cardiomegaly, an unchanged cardiac silhouette, the attic
# involvement of the cholesteatoma and the absence of a lateral sinus thrombosis. Those are
# written here, where the description is owned, rather than left to be dropped with the panel.
AS_THE_STUDY_IS_FILED: Dict[str, Tuple[Tuple[int, int, Dict[str, str]], ...]] = {
    "PT000135": ((18, 0, {"description": "Mild pulmonary vascular congestion in both lower "
                                         "zones, mild cardiomegaly, no infiltrates",
                          "clinical_impression": "Mild pulmonary congestion"}),
                 (18, 1, {"description": "Lung fields clear, the previous congestion no longer "
                                         "seen, cardiac silhouette unchanged",
                          "clinical_impression": "Congestion no longer present"})),
    "PT000201": ((2, 0, {"description": "No haemorrhage, mass effect or hydrocephalus",
                         "clinical_impression": "No acute intracranial abnormality"}),),
    "PT000337": ((8, 0, {"description": "Single hypoechoic lesion 5 cm in the right lobe "
                                        "consistent with amoebic liver abscess",
                         "clinical_impression": "Right lobe amoebic liver abscess, single"}),),
    "PT000349": ((4, 0, {"description": "Left‑sided cholesteatoma involving the attic and "
                                        "extending into the mastoid with erosion of the "
                                        "ossicular chain, no intracranial extension or lateral "
                                        "sinus thrombosis",
                         "clinical_impression": "Left cholesteatoma with mastoid extension"}),),
    "PT000917": ((1, 0, {"modality": "Ultrasonography (US)", "anatomical_site": "Abdomen",
                         "description": "Single 6‑cm hypoechoic lesion in the right hepatic "
                                        "lobe, consistent with amoebic abscess",
                         "clinical_impression": "Amoebic liver abscess of the right lobe"}),
                 (1, 1, {"modality": "Ultrasonography (US)", "anatomical_site": "Abdomen",
                         "description": "Lesion reduced to approximately 4 cm, no new "
                                        "collections",
                         "clinical_impression": "Abscess shrinking on treatment"})),
    "PT000957": ((1, 0, {"description": "No structural lesion identified",
                         "clinical_impression": "No secondary cause for the trigeminal "
                                               "neuralgia"}),),
    "PT001124": ((1, 0, {"description": "Midshaft tibial fracture with overlying soft tissue gas "
                                        "and an open wound tract",
                         "clinical_impression": "Open midshaft tibial fracture"}),
                 (1, 1, {"description": "External fixator spanning the tibial fracture, alignment "
                                        "maintained",
                         "clinical_impression": "Satisfactory position in the external fixator"})),
    "EV000489": ((1, 0, {"modality": "Ultrasonography (US)", "anatomical_site": "Abdomen",
                         "description": "Single hypoechoic lesion 5 cm in the right hepatic "
                                        "lobe consistent with amoebic liver abscess, no free "
                                        "fluid",
                         "clinical_impression": "Unruptured amoebic liver abscess"}),),
}

# Where a study was filed without an anatomical site, its own findings name one: Kerley B lines
# and a cardiac silhouette are a chest, a hepatic lobe is an abdomen.
THE_SITE_A_FINDING_NAMES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("Chest", ("lung field", "interstitial", "pleural", "cardiac silhouette", "cardiomegaly",
               "infiltrat", "congestion", "perihilar", "kerley", "pulmonary")),
    ("Abdomen", ("hepatic", "liver", "splenic", "gallbladder", "ascites")),
)


def the_reading_of(description: str) -> Optional[str]:
    """What a finding should be read as, where this pass holds a reading for it.

    Args:
        description: The finding as the study states it.

    Returns:
        The reading, or `None` where the finding is not one of these.
    """
    return AS_THE_FILM_IS_READ.get(description.strip())


def it_concludes(description: str, impression: str) -> bool:
    """Whether a reading says something its own findings do not already say.

    Args:
        description: The finding as the study states it.
        impression: The reading as the study states it.

    Returns:
        `True` where the reading is a reading rather than a copy or a cut of the findings.
    """
    finding, reading = description.strip(), impression.strip()
    if not finding or not reading or "Not stated" in (finding, reading):
        return False
    if reading.lower().rstrip(".") in A_FRAGMENT_THAT_CONCLUDES:
        return True
    return reading not in finding and finding not in reading


def the_site_a_finding_names(description: str) -> Optional[str]:
    """The anatomical site a study's own findings name, where they name one.

    Args:
        description: The finding as the study states it.

    Returns:
        The site, or `None` where the findings do not say.
    """
    said = description.lower()
    for site, words in THE_SITE_A_FINDING_NAMES:
        if any(word in said for word in words):
            return site
    return None


def _the_stray_keys_dropped(image: Dict[str, Any], tally: Counter) -> int:
    """Keys the imaging shape has no place for, removed.

    Args:
        image: The study, corrected in place.
        tally: What was corrected.

    Returns:
        How many keys went.
    """
    stray = [key for key in A_KEY_THE_SHAPE_DOES_NOT_HOLD if key in image]
    for key in stray:
        del image[key]
        tally["a key the imaging shape does not hold"] += 1
    return len(stray)


def _the_reading_written(image: Dict[str, Any], tally: Counter) -> int:
    """The reading this pass holds for a study's findings, written where it is wanted.

    Args:
        image: The study, corrected in place.
        tally: What was corrected.

    Returns:
        1 where the reading changed.
    """
    description = str(image.get("description") or "")
    reading = the_reading_of(description)
    if not reading or it_concludes(description, str(image.get("clinical_impression") or "")):
        return 0
    image["clinical_impression"] = reading
    tally["a reading that only restated its own findings"] += 1
    return 1


def _the_site_written(image: Dict[str, Any], tally: Counter) -> int:
    """The site a study's own findings name, written where the study states none.

    Args:
        image: The study, corrected in place.
        tally: What was corrected.

    Returns:
        1 where the site changed.
    """
    if str(image.get("anatomical_site") or "").strip() not in ("", "Not stated"):
        return 0
    site = the_site_a_finding_names(str(image.get("description") or ""))
    if not site:
        return 0
    image["anatomical_site"] = site
    tally["a study filed without an anatomical site"] += 1
    return 1


def the_study_read(image: Dict[str, Any], tally: Counter) -> int:
    """One study given a reading, a site and a shape, in place.

    Args:
        image: The study, corrected in place.
        tally: What was corrected.

    Returns:
        How many fields changed.
    """
    return (_the_stray_keys_dropped(image, tally) + _the_reading_written(image, tally)
            + _the_site_written(image, tally))


def _the_passages_corrected(rows: Sequence[Tuple[str, str, str]], image: Dict[str, Any],
                            tally: Counter) -> int:
    """The hand-written rows for one study applied to the fields they name.

    Args:
        rows: Each (field, passage, correction) written down for this study.
        image: The study, corrected in place.
        tally: What was corrected.

    Returns:
        How many fields changed.
    """
    changed = 0
    for field, was, instead in rows:
        if image.get(field) == was:
            image[field] = instead
            tally["a field holding text that does not belong in it"] += 1
            changed += 1
    return changed


def _the_empty_study_filled(fields: Dict[str, str], image: Dict[str, Any],
                            tally: Counter) -> int:
    """A study filed with nothing in it given what its own record says, in place.

    Only a field the corpus left unsaid is written, which is what makes the pass settle.

    Args:
        fields: What this study should say, written down for it.
        image: The study, corrected in place.
        tally: What was corrected.

    Returns:
        How many fields changed.
    """
    changed = 0
    for field, value in fields.items():
        if str(image.get(field)) in A_FIELD_LEFT_UNSAID:
            image[field] = value
            tally["a study filed with nothing in it"] += 1
            changed += 1
    return changed


def the_record_settled(mrn: str, encounters: List[Dict[str, Any]], tally: Counter) -> int:
    """One patient's imaging settled, in place.

    The hand-written rows run first, because a study has to say what it shows before a reading can
    be looked up for it.

    Args:
        mrn: The patient's number.
        encounters: Their visits, corrected in place.
        tally: What was corrected.

    Returns:
        How many fields changed.
    """
    changed = 0
    for encounter in encounters:
        event = encounter["metadata"]["event_index"]
        for position, image in enumerate(encounter.get("imaging_results") or []):
            here = (event, position)
            changed += _the_passages_corrected(
                [row[2:] for row in AS_THE_STUDY_SHOULD_READ.get(mrn, ()) if row[:2] == here],
                image, tally)
            for at_event, at_position, fields in AS_THE_STUDY_IS_FILED.get(mrn, ()):
                if (at_event, at_position) == here:
                    changed += _the_empty_study_filled(fields, image, tally)
            changed += the_study_read(image, tally)
    return changed


def correct(cohort: str, dry_run: bool) -> Counter:
    """Correct one cohort.

    Args:
        cohort: `main` or `eval`.
        dry_run: Report without writing.

    Returns:
        What was corrected.
    """
    emr = json.loads((DATA_DIR / COHORT_FILES[cohort]).read_text(encoding="utf-8"))
    tally: Counter = Counter()
    changed = sum(the_record_settled(mrn, encounters, tally) for mrn, encounters in emr.items())
    if changed and not dry_run:
        write(DATA_DIR / COHORT_FILES[cohort], emr)
    return tally


def main() -> None:
    """Run the pass over both cohorts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    for cohort in COHORT_FILES:
        tally = correct(cohort, arguments.dry_run)
        print(f"{cohort}:")
        for what, count in tally.most_common():
            print(f"  {count:5d}  {what}")


if __name__ == "__main__":
    main()

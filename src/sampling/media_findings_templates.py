"""
Hand-authored "what the photo would show" content for the curated set of
visually-assessable conditions (see VISUALLY_ASSESSABLE_CONDITIONS) -- mostly
Dermatology & Wound Care, plus a handful of ENT/eye and injury/trauma entries
where a photo genuinely helps (a wound, a rash, visible swelling, an eye
finding). Every other condition in the corpus is left alone; this is a
deliberately narrow, curated list, not every condition with a visible
component.

`generate_finding()` is the one entry point sampling/conversation.py and
sampling/backfill_media_findings.py both use: it picks a body site (for
conditions where one applies) and a severity-appropriate finding, and returns
(patient_facing_description, image_analysis) -- the first goes into the
patient's own context (what they'd say about the photo if asked), the second
is held back for clinical.tools.analyze_image to return only once actually
called.
"""

import random
from typing import Dict, Optional, Tuple

from schema.base import SeverityLevel

BODY_SITES = ("forearm", "shin", "cheek", "scalp", "back of the hand", "lower leg", "neck", "upper arm", "foot", "abdomen")
# Fractures/dislocations only make anatomical sense on a limb or joint -- never the
# generic BODY_SITES pool above, which includes non-skeletal sites like "abdomen"/"cheek".
LIMB_JOINT_SITES = ("forearm", "shin", "lower leg", "upper arm", "foot", "wrist", "shoulder", "finger", "ankle")
_LIMB_ONLY_CONDITIONS = frozenset({"open / compound fracture", "dislocation (shoulder, finger)"})

_SEVERITY_PHRASE: Dict[SeverityLevel, str] = {
    SeverityLevel.NA: "a mild, well-healed-looking",
    SeverityLevel.STABLE: "a mild, stable-looking",
    SeverityLevel.MILD: "a mild",
    SeverityLevel.MODERATE: "a moderately inflamed",
    SeverityLevel.SEVERE: "a severe, angry-looking",
    SeverityLevel.LIFE_THREATENING: "an extensive, rapidly spreading",
}

# Each entry: (needs_site, patient_facing_template, image_analysis_template).
# Templates take {site} (only when needs_site) and {severity} (the phrase above).
VISUALLY_ASSESSABLE_CONDITIONS: Dict[str, Tuple[bool, str, str]] = {
    "fungal skin infection (tinea corporis, capitis, or pedis)": (True,
        "a close-up of the itchy patch on my {site}",
        "Photo shows {severity} annular, scaly patch with a raised, well-demarcated border and central clearing on the {site}, consistent with a dermatophyte (ringworm-type) infection. No pustules or overt secondary bacterial infection visible."),
    "bacterial skin infection (cellulitis, impetigo)": (True,
        "a picture of the red swollen area on my {site}",
        "Photo shows {severity} area of erythema and swelling on the {site} with poorly defined borders, skin warm-looking and mildly shiny; a few honey-colored crusted lesions are visible at the edge, no obvious fluctuance or spreading red streaking noted."),
    "cutaneous abscess / boil (furunculosis)": (True,
        "a photo of the painful lump on my {site}",
        "Photo shows {severity} tender, fluctuant nodule on the {site} with central pointing and surrounding erythema; no visible spontaneous drainage yet, no streaking suggestive of ascending lymphangitis."),
    "scabies": (True,
        "a picture of the itchy bumps between my fingers",
        "Photo shows {severity} cluster of small excoriated papules with a few thread-like burrow lines in the finger web spaces, consistent with scabies infestation. No overt secondary bacterial infection visible."),
    "eczema / atopic dermatitis": (True,
        "a photo of the dry itchy skin on my {site}",
        "Photo shows {severity} area of dry, lichenified, erythematous skin with fine scaling on the {site}, consistent with atopic dermatitis. No weeping, crusting, or signs of secondary infection."),
    "psoriasis": (True,
        "a picture of the scaly patch on my {site}",
        "Photo shows {severity} well-demarcated plaque with silvery-white scale on an erythematous base on the {site}, consistent with plaque psoriasis. No pustules noted."),
    "acne vulgaris": (False,
        "a close-up of the breakouts on my face",
        "Photo shows {severity} mix of comedones, papules, and a few pustules across the cheeks and jawline, no nodulocystic lesions or scarring visible."),
    "vitiligo": (True,
        "a photo of the pale patch on my {site}",
        "Photo shows {severity} well-demarcated, depigmented patch of skin on the {site} with normal surrounding pigmentation, no scaling or inflammation, consistent with vitiligo."),
    "albinism-related skin care": (True,
        "a picture of the sun-exposed skin on my {site}",
        "Photo shows generalized hypopigmentation consistent with albinism, with {severity} area of sun-damaged skin on the {site} -- erythema and rough texture in a sun-exposed area, no obvious ulceration or suspicious pigmented lesion visible today."),
    "chickenpox (varicella)": (False,
        "a photo of the spots all over my body",
        "Photo shows {severity} crop of vesicles on an erythematous base at multiple stages (papule, vesicle, crusted lesion) scattered across the trunk, consistent with varicella. No evidence of secondary bacterial infection."),
    "measles rash": (False,
        "a picture of the rash on my chest and face",
        "Photo shows {severity} blanching, erythematous maculopapular rash confluent over the face and upper trunk, consistent with measles exanthem. No petechiae or hemorrhagic changes visible."),
    "herpes zoster (shingles)": (True,
        "a photo of the painful blisters on my {site}",
        "Photo shows {severity} cluster of grouped vesicles on an erythematous base in a band-like (dermatomal) distribution on the {site}, consistent with herpes zoster. No spread beyond the midline visible."),
    "buruli ulcer": (True,
        "a picture of the sore on my {site} that won't heal",
        "Photo shows {severity} painless ulcer on the {site} with undermined edges and a necrotic base, consistent with Buruli ulcer. No surrounding cellulitis noted today."),
    "leprosy (hansen's disease)": (True,
        "a photo of the numb pale patch on my {site}",
        "Photo shows {severity} hypopigmented, poorly-sensate patch with slightly raised, well-defined borders on the {site}, consistent with a leprosy skin lesion. No visible nerve thickening on this image alone."),
    "cutaneous leishmaniasis": (True,
        "a picture of the sore on my {site}",
        "Photo shows {severity} crusted ulcer with raised, indurated borders on the {site}, consistent with cutaneous leishmaniasis. No satellite lesions visible."),
    "diabetic foot ulcer": (False,
        "a photo of the sore on the bottom of my foot",
        "Photo shows {severity} plantar ulcer with a punched-out appearance and surrounding callus, wound bed appears {severity_bed}, no obvious gangrenous change or exposed bone visible on this image."),
    "pressure ulcer / bed sore": (True,
        "a picture of the sore spot on my {site}",
        "Photo shows {severity} area of skin breakdown over a bony prominence near the {site}, with partial-thickness skin loss visible; no exposed muscle, tendon, or bone seen on this image."),
    "chronic non-healing wound": (True,
        "a photo of the wound on my {site} that's been there a while",
        "Photo shows {severity} chronic-appearing wound on the {site} with a mix of granulation and slough in the wound bed, minimal surrounding erythema, no active bleeding visible."),
    "keloid scarring": (True,
        "a picture of the raised scar on my {site}",
        "Photo shows {severity} firm, raised, well-demarcated scar extending beyond the original wound margins on the {site}, consistent with keloid formation. No ulceration or discharge visible."),
    "chemical dermatitis from skin-bleaching products": (True,
        "a photo of the irritated skin on my {site} from the cream I've been using",
        "Photo shows {severity} area of erythema, thinning skin, and visible surface blood vessels on the {site}, consistent with steroid/chemical-induced dermatitis from a bleaching product. No ulceration visible."),
    "urticaria (hives)": (False,
        "a picture of the itchy welts that came up on my skin",
        "Photo shows {severity} crop of raised, well-circumscribed erythematous wheals with central pallor scattered across the trunk and arms, consistent with urticaria. No angioedema of the lips or eyes visible in this image."),
    "contact dermatitis": (True,
        "a photo of the rash on my {site} where it touched something",
        "Photo shows {severity} well-demarcated area of erythema with fine vesicles confined to the {site} in a pattern matching contact with an external irritant or allergen. No spread beyond the contact area visible."),
    "onchocerciasis (skin manifestations)": (True,
        "a picture of the itchy thickened skin on my {site}",
        "Photo shows {severity} area of lichenified, thickened, hypopigmented skin ('leopard skin' pattern) with excoriations on the {site}, consistent with chronic onchocercal dermatitis."),
    "cutaneous tuberculosis": (True,
        "a photo of the sore on my {site} that keeps growing slowly",
        "Photo shows {severity} slowly enlarging, reddish-brown plaque with a verrucous surface on the {site}, consistent with cutaneous tuberculosis. No overlying ulceration visible today."),
    "necrotizing fasciitis": (True,
        "a photo of my {site} -- it's gotten a lot worse very fast",
        "Photo shows {severity} area of dusky, discolored skin on the {site} with poorly defined margins and overlying bullae; the extent of visible skin change appears out of proportion to a simple skin infection."),
    "insect bite reaction": (True,
        "a picture of the bite mark on my {site}",
        "Photo shows {severity} area of localized erythema and swelling with a central punctum on the {site}, consistent with an insect bite reaction. No spreading cellulitis or necrosis visible."),
    "skin infection following traditional scarification / herbal-insertion cutting practice": (True,
        "a photo of the cuts on my {site} where the herbal medicine was put in",
        "Photo shows {severity} row of linear incisions on the {site} with surrounding erythema and a small amount of exudate at several sites, consistent with a superficial wound infection following a scarification/herbal-insertion practice. No streaking or systemic-looking spread visible."),
    "conjunctivitis": (False,
        "a close-up of my red eye",
        "Photo shows {severity} conjunctival injection (redness) with the cornea appearing clear, no visible corneal opacity, hypopyon, or foreign body seen in this image."),
    "dental abscess": (False,
        "a photo of the swelling on the side of my face by the tooth",
        "Photo shows {severity} facial swelling over the affected jaw region with slight overlying skin redness; the visible oral mucosa near the tooth appears tender and swollen, no obvious spread to the eye or neck visible."),
    "foreign body in ear or nose": (False,
        "a picture I managed to take looking into my ear/nose",
        "Photo shows a foreign object visible at the entrance of the canal with {severity} surrounding tissue irritation; depth and exact composition of the object cannot be fully confirmed from this image alone."),
    "oral thrush (candidiasis)": (False,
        "a photo of the white patches in my mouth",
        "Photo shows {severity} white, curd-like plaques on the tongue and buccal mucosa that appear adherent, with mild erythema of the underlying mucosa where visible."),
    "noma (cancrum oris)": (False,
        "a photo of the sore on my child's face near the mouth",
        "Photo shows {severity} area of tissue destruction at the corner of the mouth with a foul-appearing, rapidly progressing ulcerated lesion, consistent with noma. This finding warrants urgent in-person assessment regardless of any other history."),
    "simple laceration / cut wound": (True,
        "a picture of the cut on my {site}",
        "Photo shows {severity} linear laceration on the {site} with clean-appearing edges, {severity_bleeding}, no obvious embedded foreign material or exposed deep structures visible."),
    "burns (thermal, scald, chemical, electrical) — minor to moderate": (True,
        "a photo of the burn on my {site}",
        "Photo shows {severity} area of skin involvement on the {site} with erythema and a few small intact blisters, no charring or leathery/insensate appearance suggestive of full-thickness injury visible."),
    "open / compound fracture": (True,
        "a picture of my {site} -- the bone looks out of place",
        "Photo shows visible deformity of the {site} with the skin overlying the injury broken, {severity_bleeding}; exact bone alignment cannot be fully assessed from a photo alone and would need imaging."),
    "animal bite (dog, cat) with rabies-risk assessment": (True,
        "a photo of the bite wound on my {site}",
        "Photo shows {severity} puncture-and-tear wound pattern on the {site} consistent with an animal bite, with surrounding erythema; no obvious active heavy bleeding visible. Rabies-exposure risk depends on the animal's vaccination/behavior history, not visible on the photo."),
    "puncture wound (nail, splinter)": (True,
        "a picture of the puncture wound on my {site}",
        "Photo shows a small, deep-appearing puncture wound on the {site} with {severity} surrounding redness; whether the object is fully removed cannot be confirmed from the image alone."),
    "dislocation (shoulder, finger)": (True,
        "a photo of my {site} -- it looks out of place",
        "Photo shows visible asymmetry and abnormal contour of the {site} compared to the unaffected side, consistent with a possible dislocation; underlying bone/joint detail cannot be confirmed without imaging."),
}


ADDENDUM_MARKER = "AVAILABLE PHOTO FOR THIS SEGMENT:"


def photo_addendum(filename: str, patient_facing_description: str) -> str:
    """The patient-simulator note appended to a segment's details when the patient has a photo to share.

    Args:
        filename: The photo's filename.
        patient_facing_description: How the patient would describe the photo.

    Returns:
        The addendum text, starting with a blank line.
    """
    return (
        f"\n\n{ADDENDUM_MARKER} you have a photo on your phone you could share -- filename "
        f"'{filename}', which you'd describe as \"{patient_facing_description}\" if asked what it "
        "shows. Only bring it up or offer it if the assistant asks whether you can share a photo, "
        "or if your disposition would make you volunteer it unprompted -- don't force it into the "
        "conversation artificially, and don't mention the filename unless actually sharing it."
    )


def is_visually_assessable(condition_name: str) -> bool:
    return condition_name.lower() in VISUALLY_ASSESSABLE_CONDITIONS


def generate_finding(condition_name: str, severity: SeverityLevel, rng: random.Random) -> Optional[Tuple[str, str]]:
    """Returns (patient_facing_description, image_analysis) for a visually-
    assessable condition, or None if `condition_name` isn't in the curated
    set. Args:
        condition_name: `specific_condition_name` of the segment.
        severity: The segment's own severity, used to pick a matching phrase.
        rng: Random source for body-site selection.
    """
    key = condition_name.lower()
    entry = VISUALLY_ASSESSABLE_CONDITIONS.get(key)
    if entry is None:
        return None
    needs_site, patient_template, finding_template = entry
    severity_phrase = _SEVERITY_PHRASE[severity]
    fill = {
        "severity": severity_phrase,
        "severity_bed": "pink and granulating" if severity in (SeverityLevel.NA, SeverityLevel.STABLE, SeverityLevel.MILD) else "pale with some slough",
        "severity_bleeding": "no active bleeding visible" if severity in (SeverityLevel.NA, SeverityLevel.STABLE, SeverityLevel.MILD) else "some active oozing visible",
    }
    if needs_site:
        site_pool = LIMB_JOINT_SITES if key in _LIMB_ONLY_CONDITIONS else BODY_SITES
        fill["site"] = rng.choice(site_pool)
    return patient_template.format(**fill), finding_template.format(**fill)

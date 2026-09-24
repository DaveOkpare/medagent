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

The image analysis describes only what is visible in the photograph, and in the order
an observer works through one: what the frame shows and how usable it is, the primary
abnormality's shape and form, its colour and surface, how much there is and where, how
it meets the skin around it, and what is plainly absent from view.

Deliberately nothing else. It names no disease, weighs no differential, and offers no
opinion on what the image cannot settle -- those are the assistant's job, and an image
tool that supplies them hands over the reasoning the benchmark exists to measure. An
absence is only stated when a viewer could see it is absent: "no pus at the surface" is
an observation, "no sign of an alternative diagnosis" is not.
"""

import random
from dataclasses import dataclass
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

# How a reading opens: what the frame is and how usable it is. Picked per photo, so two
# images of the same condition do not begin with the same sentence.
FRAMING = (
    "The image is a close, reasonably well-lit view of the affected area, in focus and with enough of the surrounding area visible for comparison.",
    "The photograph is taken at arm's length in natural light; it is slightly soft at the edges but the area of concern is clear.",
    "This is a tightly cropped, well-exposed close-up; there is little of the surrounding area in frame for comparison.",
    "The image is taken indoors under artificial light, which shifts the colours slightly warm, but the finding itself is legible.",
    "The photograph is somewhat overexposed where the light falls directly on the area, though the borders of the finding remain visible.",
    "The image is a single still taken at an oblique angle, so the area is foreshortened and its true extent is hard to judge.",
)


@dataclass(frozen=True)
class VisualFinding:
    """What a photograph of one condition shows, described and nothing more.

    Five observations, in the order an observer makes them: the primary abnormality's shape
    and form, its colour and surface, how much there is and where, how it meets the skin
    around it, and what is plainly absent from the frame. All five take {site} (only when
    `needs_site`), {severity}, and for wounds {severity_bed} or {severity_bleeding}.
    """

    needs_site: bool
    patient_facing: str
    finding: str
    colour_texture: str
    extent: str
    margins: str
    visible_absences: str


# Each entry: (needs_site, patient_facing_template, image_analysis_template).
# Templates take {site} (only when needs_site) and {severity} (the phrase above).
_MORPHOLOGY: Dict[str, Tuple[bool, str, str]] = {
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




VISUALLY_ASSESSABLE_CONDITIONS: Dict[str, VisualFinding] = {
    'fungal skin infection (tinea corporis, capitis, or pedis)': VisualFinding(
        needs_site=True,
        patient_facing='a close-up of the itchy patch on my {site}',
        finding='Photo shows {severity} ring-shaped scaly patch on the {site}, its rim raised above the skin inside it.',
        colour_texture='The rim is pink to reddish-brown and carries fine flaking scale; the centre is paler and smoother than the edge.',
        extent='The patch is roughly three to four centimetres across, with one smaller satellite ring just beside it.',
        margins='The outer border is sharply drawn against normal skin; a few linear scratch marks cross the rim.',
        visible_absences='No pustules sit within the ring, no yellow crust, and no broken skin.'),
    'bacterial skin infection (cellulitis, impetigo)': VisualFinding(
        needs_site=True,
        patient_facing='a picture of the red swollen area on my {site}',
        finding='Photo shows {severity} area of redness and swelling on the {site}, the skin over it looking tight and faintly glossy.',
        colour_texture='The colour is a deep uniform red that blanches where the skin has been pressed, with several honey-coloured crusted spots near one edge.',
        extent="The reddened area covers roughly a palm's width and is raised a few millimetres above the skin around it.",
        margins='The border fades gradually into normal skin rather than stopping at a line.',
        visible_absences='No blistering, no dark or dusky patches, no open wound, and no red streaks running up the limb.'),
    'cutaneous abscess / boil (furunculosis)': VisualFinding(
        needs_site=True,
        patient_facing='a photo of the painful lump on my {site}',
        finding='Photo shows {severity} raised, dome-shaped lump on the {site} with a pale point at its centre.',
        colour_texture='The surrounding skin is red and shiny; the centre is yellowish-white and the skin over it looks thinned.',
        extent='The lump is about two centimetres across and stands several millimetres proud of the skin.',
        margins='Redness extends a couple of centimetres beyond the lump and fades evenly outwards.',
        visible_absences='No fluid is escaping from the point, no opening in the skin, and no red line tracking away from it.'),
    'scabies': VisualFinding(
        needs_site=True,
        patient_facing='a picture of the itchy bumps between my fingers',
        finding='Photo shows {severity} cluster of small raised bumps in the web spaces between the fingers, several topped with scratch marks.',
        colour_texture='The bumps are skin-coloured to pink; a few fine grey-brown threadlike lines a millimetre or two long run between them.',
        extent='Around a dozen bumps are visible across two adjacent web spaces and onto the side of one finger.',
        margins='The skin between the bumps looks normal; the scratched tops are crusted and slightly darker.',
        visible_absences='No pus-filled spots, no thick crusted plaques, and no yellow crusting.'),
    'eczema / atopic dermatitis': VisualFinding(
        needs_site=True,
        patient_facing='a photo of the dry itchy skin on my {site}',
        finding='Photo shows {severity} patch of dry, roughened skin on the {site} with the normal skin lines exaggerated across it.',
        colour_texture='The surface is dull pink-brown with fine white scaling and looks thickened rather than swollen.',
        extent='The patch covers several centimetres and blends into slightly drier skin beyond it.',
        margins='The edge is indistinct, shading into normal skin; scattered linear scratch marks cross it, some with small dark crusts.',
        visible_absences='No weeping, no golden crust, no blisters, and no punched-out erosions.'),
    'psoriasis': VisualFinding(
        needs_site=True,
        patient_facing='a picture of the scaly patch on my {site}',
        finding='Photo shows {severity} raised plaque on the {site} carrying a thick, loosely attached silvery-white scale.',
        colour_texture='Beneath the scale the skin is deep red; where scale has been rubbed off the surface looks shiny and slightly pinpoint-bleeding.',
        extent='The plaque is about five centimetres across, with two smaller ones nearby.',
        margins='The edge is sharply defined and slightly raised against entirely normal skin.',
        visible_absences='No pustules within the plaque, no central clearing, and no broken skin.'),
    'acne vulgaris': VisualFinding(
        needs_site=False,
        patient_facing='a close-up of the breakouts on my face',
        finding='Photo shows {severity} mix of small raised spots across the cheeks and jawline, some with a dark central plug and some with a white tip.',
        colour_texture='The skin between the spots looks oily and shiny, with several flat brown marks where older spots have settled.',
        extent='Between fifteen and twenty spots are visible across the area in frame, densest over the jawline.',
        margins='Each spot is a few millimetres across with a clearly defined base; the skin around them is otherwise even.',
        visible_absences='No deep firm lumps, no discharging openings, and no pitted or rolling scars.'),
    'vitiligo': VisualFinding(
        needs_site=True,
        patient_facing='a photo of the pale patch on my {site}',
        finding='Photo shows {severity} patch of skin on the {site} that has lost its colour entirely, standing out against the surrounding skin.',
        colour_texture='The patch is chalk-white with a normal surface texture, and the hairs growing within it are also white.',
        extent='It is roughly four centimetres across, with a smaller separate patch nearby.',
        margins='The border is crisp and slightly scalloped, with a narrow band of deeper colour along one edge.',
        visible_absences='No scale, no redness, no thinning of the skin, and no raised border.'),
    'albinism-related skin care': VisualFinding(
        needs_site=True,
        patient_facing='a picture of the sun-exposed skin on my {site}',
        finding='Photo shows uniformly pale skin throughout the frame with {severity} area of redness on the {site} where the skin is sun-exposed.',
        colour_texture='The reddened skin is pink and rough to look at, with a dry, weathered surface and scattered freckling.',
        extent='The affected area covers most of the exposed surface in frame, patchier towards its lower edge.',
        margins='It blends gradually into skin that is pale but smoother, with no sharp boundary.',
        visible_absences='No open sore, no pearly raised nodule, no dark or irregular mark, and no bleeding.'),
    'chickenpox (varicella)': VisualFinding(
        needs_site=False,
        patient_facing='a photo of the spots all over my body',
        finding='Photo shows {severity} scattering of small spots across the trunk at several different stages at once.',
        colour_texture='Some are flat and pink, some are raised and filled with clear fluid on a red base, and others have dried to a brown crust.',
        extent='Around thirty spots are visible in frame, densest over the chest and thinning towards the shoulder.',
        margins='Each sits on its own patch of redness a few millimetres wide, with normal skin between them.',
        visible_absences='No dark red or purple spots, no large areas of broken skin, and no tender red swelling around any of them.'),
    'measles rash': VisualFinding(
        needs_site=False,
        patient_facing='a picture of the rash on my chest and face',
        finding='Photo shows {severity} red blotchy rash covering the face and running down onto the upper chest.',
        colour_texture='The spots are flat to slightly raised, dusky red, and blanch to pale where the skin has been pressed.',
        extent='Individual spots have run together over the cheeks and forehead into continuous sheets, staying separate lower down.',
        margins='The rash fades out across the chest with no defined lower border; the eyes look red-rimmed.',
        visible_absences='No pinpoint dark red spots, no bruising within the rash, and no peeling.'),
    'herpes zoster (shingles)': VisualFinding(
        needs_site=True,
        patient_facing='a photo of the painful blisters on my {site}',
        finding='Photo shows {severity} band of tightly grouped fluid-filled blisters running across the {site} on one side only.',
        colour_texture='The blisters sit on bright red skin; some are clear, some cloudy, and a few have crusted over.',
        extent='They form three or four separate clusters along a band roughly two fingers wide.',
        margins='The band stops abruptly at the midline, with entirely normal skin beyond it.',
        visible_absences='No blisters on the opposite side, no crusting on the nose, and no spread outside the band.'),
    'buruli ulcer': VisualFinding(
        needs_site=True,
        patient_facing="a picture of the sore on my {site} that won't heal",
        finding='Photo shows {severity} open sore on the {site} whose edges hang over the cavity beneath.',
        colour_texture='The base is yellowish and sloughy with little red tissue; the overhanging skin edge is dusky.',
        extent='The opening is about three centimetres across, and the undermined skin extends visibly further than the opening itself.',
        margins='The surrounding skin is a normal colour and not swollen, meeting the wound at a clean overhang.',
        visible_absences='No redness spreading from the wound, no visible bone or tendon, and no pus.'),
    "leprosy (hansen's disease)": VisualFinding(
        needs_site=True,
        patient_facing='a photo of the numb pale patch on my {site}',
        finding='Photo shows {severity} pale patch on the {site} with a slightly raised edge, drier than the skin around it.',
        colour_texture='The patch is lighter than the surrounding skin but not white, with a dull matte surface and no hair growing within it.',
        extent='It is roughly five centimetres across with an irregular outline.',
        margins='The border is raised a millimetre or so and well defined against normal skin.',
        visible_absences='No scale, no broken skin, no redness, and no visible swelling under it.'),
    'cutaneous leishmaniasis': VisualFinding(
        needs_site=True,
        patient_facing='a picture of the sore on my {site}',
        finding='Photo shows {severity} sore on the {site} sitting inside a firm, raised rim of skin.',
        colour_texture='The centre is covered by an adherent brown crust; the rim is thickened and darker than the surrounding skin.',
        extent='The whole lesion is about two centimetres across, the rim taking up a third of that.',
        margins='The raised rim marks a clear boundary; the skin beyond it looks normal and unswollen.',
        visible_absences='No satellite sores, no lumps tracking away from it, and no surrounding redness.'),
    'diabetic foot ulcer': VisualFinding(
        needs_site=False,
        patient_facing='a photo of the sore on the bottom of my foot',
        finding='Photo shows {severity} round, punched-out sore on the sole of the foot with thick hard skin ringing it.',
        colour_texture='The wound bed appears {severity_bed}; the callus around it is yellow-white and cracked.',
        extent='The opening is around one and a half centimetres across, sitting under the ball of the foot.',
        margins='The edges are steep and sharply cut, meeting the callus rim abruptly.',
        visible_absences='No black tissue, no visible bone or tendon, no discharge, and no swelling of the foot.'),
    'pressure ulcer / bed sore': VisualFinding(
        needs_site=True,
        patient_facing='a picture of the sore spot on my {site}',
        finding='Photo shows {severity} area of broken skin over a bony point near the {site}.',
        colour_texture='The exposed base is pink and moist; the skin immediately around it is dusky purple-red.',
        extent='The break is a few centimetres across, with the discoloured skin extending further again.',
        margins='The edge slopes gently into the wound rather than being cut sharply.',
        visible_absences='No undermining at the edges, no visible muscle or bone, and no discharge.'),
    'chronic non-healing wound': VisualFinding(
        needs_site=True,
        patient_facing="a photo of the wound on my {site} that's been there a while",
        finding='Photo shows {severity} open wound on the {site} whose base is patchy rather than uniform.',
        colour_texture='Islands of red granulating tissue sit between areas of adherent yellow slough; the wound margin is pale and flat.',
        extent='The wound is several centimetres across and roughly oval, with no sign of the edge advancing inwards.',
        margins='The edge is flat and slightly thickened; the skin around it is dry and faintly discoloured.',
        visible_absences='No bleeding, no visible deep structures, and no redness spreading from the wound.'),
    'keloid scarring': VisualFinding(
        needs_site=True,
        patient_facing='a picture of the raised scar on my {site}',
        finding='Photo shows {severity} firm raised scar on the {site} extending well beyond the line of the original injury.',
        colour_texture='The surface is smooth and shiny, darker than the surrounding skin, with fine vessels visible across it.',
        extent='The scar is several centimetres long and stands three to four millimetres proud of the skin.',
        margins='Its edges are rounded and clearly defined, overhanging the normal skin at one end.',
        visible_absences='No break in the surface, no discharge, and no openings in the scar.'),
    'chemical dermatitis from skin-bleaching products': VisualFinding(
        needs_site=True,
        patient_facing="a photo of the irritated skin on my {site} from the cream I've been using",
        finding='Photo shows {severity} area of reddened, thinned skin on the {site} where a product has been applied.',
        colour_texture='The skin is pink and slightly translucent, with fine surface vessels showing through and a faint sheen.',
        extent='The affected area covers the full width of the frame and is noticeably lighter than the untreated skin beside it.',
        margins='The boundary follows the line of application, running straight where the untreated skin begins.',
        visible_absences='No open skin, no pus-filled spots, and no crusting.'),
    'urticaria (hives)': VisualFinding(
        needs_site=False,
        patient_facing='a picture of the itchy welts that came up on my skin',
        finding='Photo shows {severity} crop of raised welts across the trunk and arms, each standing clearly above the skin.',
        colour_texture='The welts are pink at the rim and paler at the centre; the skin between them looks entirely normal.',
        extent='They vary from one to five centimetres across, several having run together into larger irregular shapes.',
        margins='Each has a well-defined, slightly rounded edge, with normal skin visible between them.',
        visible_absences='No swelling of the lips or eyelids, no bruising within the welts, and no blistering.'),
    'contact dermatitis': VisualFinding(
        needs_site=True,
        patient_facing='a photo of the rash on my {site} where it touched something',
        finding='Photo shows {severity} reddened area on the {site} whose outline matches the shape of something that touched the skin.',
        colour_texture='The surface is pink and slightly swollen, with a scattering of small clear blisters across it.',
        extent='The area is a few centimetres across with straight edges on two sides.',
        margins='The boundary is sharply geometric, with entirely normal skin immediately beyond it.',
        visible_absences='No spread beyond that outline, no pus-filled spots, and no crusting.'),
    'onchocerciasis (skin manifestations)': VisualFinding(
        needs_site=True,
        patient_facing='a picture of the itchy thickened skin on my {site}',
        finding='Photo shows {severity} area of thickened, roughened skin on the {site} with the surface markings coarsened.',
        colour_texture='The skin is mottled, with pale patches set against darker leathery areas and a dull surface.',
        extent='The change covers a broad area across the frame, heaviest over the most exposed part.',
        margins='There is no clear edge; the mottling fades gradually. Numerous old scratch marks cross the area.',
        visible_absences='No lumps under the skin, no open sores, and no redness or swelling.'),
    'cutaneous tuberculosis': VisualFinding(
        needs_site=True,
        patient_facing='a photo of the sore on my {site} that keeps growing slowly',
        finding='Photo shows {severity} raised plaque on the {site} with a warty, irregular surface.',
        colour_texture='The plaque is reddish-brown with a dry, knobbly surface and fine scale caught in the crevices.',
        extent='It is around four centimetres across, its outline lobed rather than round.',
        margins='The border is well defined but not raised; the skin around it looks normal and uninflamed.',
        visible_absences='No broken skin, no discharging opening, and no surrounding redness.'),
    'necrotizing fasciitis': VisualFinding(
        needs_site=True,
        patient_facing="a photo of my {site} -- it's gotten a lot worse very fast",
        finding='Photo shows {severity} area of discoloured skin on the {site} with tense blisters over part of it.',
        colour_texture='The skin is dusky purple-grey rather than red and does not blanch where pressed; the blisters are filled with cloudy fluid.',
        extent='The discoloured area spans most of the limb segment in frame and extends past the edge of the photograph.',
        margins='The border is indistinct, the dusky colour shading into apparently normal skin with no clear line.',
        visible_absences='No sharply demarcated edge, no islands of normal-coloured skin within it, and no pus at the surface.'),
    'insect bite reaction': VisualFinding(
        needs_site=True,
        patient_facing='a picture of the bite mark on my {site}',
        finding='Photo shows {severity} raised swelling on the {site} with a small dark punctum at its centre.',
        colour_texture='The swelling is pink and firm-looking; the punctum is a pinpoint darker mark.',
        extent='It is about one and a half centimetres across, with redness extending a little beyond it.',
        margins='The redness fades evenly outwards with no sharp edge.',
        visible_absences='No dark or dead tissue at the centre, no blistering, no red streaks, and no other bites nearby.'),
    'skin infection following traditional scarification / herbal-insertion cutting practice': VisualFinding(
        needs_site=True,
        patient_facing='a photo of the cuts on my {site} where the herbal medicine was put in',
        finding='Photo shows {severity} row of short straight cuts on the {site}, evenly spaced and parallel.',
        colour_texture='Several of the cuts are lined with red and carry a little yellowish moisture; the others look dry and darker.',
        extent='There are six to eight cuts, each one to two centimetres long, arranged in a regular pattern.',
        margins='The redness sits in a narrow band along each cut and does not join between them.',
        visible_absences='No deep tissue loss, no black discolouration, no swelling, and no spreading redness beyond the cuts.'),
    'conjunctivitis': VisualFinding(
        needs_site=False,
        patient_facing='a close-up of my red eye',
        finding='Photo shows {severity} redness across the white of the eye, heaviest towards the outer corner.',
        colour_texture='The redness is made up of fine branching vessels running across the surface; the cornea over the iris looks clear and glossy.',
        extent='It covers most of the visible white of the eye, thinning towards the rim of the iris.',
        margins='The redness stops short of the rim around the iris, which stays comparatively pale.',
        visible_absences='No cloudiness of the cornea, no layer of fluid at the bottom of the iris, no irregular pupil, and no visible object on the eye.'),
    'dental abscess': VisualFinding(
        needs_site=False,
        patient_facing='a photo of the swelling on the side of my face by the tooth',
        finding='Photo shows {severity} swelling of one side of the face, over the jaw, distorting its normal outline.',
        colour_texture='The overlying skin is faintly red and stretched-looking; the cheek is fuller on the affected side.',
        extent='The swelling spans several centimetres from the angle of the jaw forwards.',
        margins='It rounds off gradually into normal facial contour with no sharp edge.',
        visible_absences='No swelling towards the eye, none under the jaw or into the neck, and no opening in the skin.'),
    'foreign body in ear or nose': VisualFinding(
        needs_site=False,
        patient_facing='a picture I managed to take looking into my ear/nose',
        finding='Photo shows an object lodged within the canal, visible at its entrance.',
        colour_texture='The object has a smooth, pale surface distinct from the surrounding tissue, which is {severity} red and slightly swollen against it.',
        extent='It fills much of the visible canal; how far it extends inwards cannot be seen past it.',
        margins='The tissue presses closely around it on all visible sides.',
        visible_absences='No bleeding, no discharge, and no object visible beyond this one.'),
    'oral thrush (candidiasis)': VisualFinding(
        needs_site=False,
        patient_facing='a photo of the white patches in my mouth',
        finding='Photo shows {severity} white patches on the tongue and inner cheeks.',
        colour_texture='The patches are creamy-white and slightly raised, looking curd-like; the tissue visible between and beneath them is red.',
        extent="They cover much of the tongue's upper surface and spread onto both inner cheeks.",
        margins='Each patch has an irregular edge and sits closely against the surface rather than lying loose.',
        visible_absences='No ulcers, no bleeding, no lacy white streaks, and no patches at the back of the throat.'),
    'noma (cancrum oris)': VisualFinding(
        needs_site=False,
        patient_facing="a photo of the sore on my child's face near the mouth",
        finding='Photo shows {severity} area of destroyed tissue at the corner of the mouth, opening through the cheek.',
        colour_texture='The edges are blackened and dry; the tissue around them is swollen and dusky.',
        extent='The defect is several centimetres across and extends from the gum line outwards through the full thickness of the cheek.',
        margins='The blackened edge is sharply demarcated from the swollen tissue beyond it.',
        visible_absences='No healthy pink tissue at the margin and no sign of healing at any edge.'),
    'simple laceration / cut wound': VisualFinding(
        needs_site=True,
        patient_facing='a picture of the cut on my {site}',
        finding='Photo shows {severity} straight cut through the skin of the {site}, its two edges lying close together.',
        colour_texture='The edges are clean and pink; {severity_bleeding}.',
        extent='The cut is around four centimetres long and appears to run through the full thickness of the skin.',
        margins='The edges meet evenly along most of the length, gaping slightly at the middle. The skin around it is unbruised.',
        visible_absences='No glass, grit or other material in the wound, and no fat, tendon or bone visible.'),
    'burns (thermal, scald, chemical, electrical) — minor to moderate': VisualFinding(
        needs_site=True,
        patient_facing='a photo of the burn on my {site}',
        finding='Photo shows {severity} area of reddened skin on the {site} with several intact blisters across it.',
        colour_texture='The skin is bright red and moist-looking where blisters have lifted; the blisters are filled with clear fluid.',
        extent="The affected area covers roughly a hand's width, with the blisters clustered at its centre.",
        margins='The edge is clearly defined against normal skin, following a splash pattern down one side.',
        visible_absences='No blackened or charred skin, no white or leathery areas, and the area does not run right round the limb.'),
    'open / compound fracture': VisualFinding(
        needs_site=True,
        patient_facing='a picture of my {site} -- the bone looks out of place',
        finding='Photo shows the {site} visibly bent out of its normal shape, with the skin over the injury broken open.',
        colour_texture='The surrounding tissue is swollen and bruised dark red-purple; {severity_bleeding}.',
        extent='The deformity is obvious against the opposite side, with the wound sitting directly over the most angled point.',
        margins='The wound edges are ragged and gape with the limb in this position.',
        visible_absences='No bone visible through the opening in this view, and no pallor of the limb beyond the injury.'),
    'animal bite (dog, cat) with rabies-risk assessment': VisualFinding(
        needs_site=True,
        patient_facing='a photo of the bite wound on my {site}',
        finding='Photo shows {severity} wound on the {site} combining small deep punctures with a torn, ragged tear.',
        colour_texture='The punctures are dark-centred and the torn edges are pink and irregular; bruising surrounds the whole area.',
        extent='Three or four puncture points sit within a tear roughly three centimetres long.',
        margins='The bruising extends a further two centimetres in every direction, fading gradually.',
        visible_absences='No heavy bleeding, no tendon visible in the wound, and no redness spreading from it.'),
    'puncture wound (nail, splinter)': VisualFinding(
        needs_site=True,
        patient_facing='a picture of the puncture wound on my {site}',
        finding='Photo shows a small deep entry wound on the {site} with {severity} redness drawn in around it.',
        colour_texture='The entry point is a dark pinpoint; the skin immediately around it is pink and slightly puckered.',
        extent='The opening is only a few millimetres across, and the track cannot be followed from the surface.',
        margins='The redness forms a narrow even ring around the entry point.',
        visible_absences='No fragment visible at the surface, no discharge, and no redness spreading beyond that ring.'),
    'dislocation (shoulder, finger)': VisualFinding(
        needs_site=True,
        patient_facing='a photo of my {site} -- it looks out of place',
        finding='Photo shows the {site} held in an abnormal position, its outline clearly different from the opposite side.',
        colour_texture='The normal contour over the joint is lost and replaced by a squared-off or hollowed shape, with the skin over it taut.',
        extent='The difference is obvious when the two sides appear together in frame; the limb is held still and slightly away from the body.',
        margins='The altered contour is sharply apparent at the joint itself, with normal shape returning beyond it.',
        visible_absences='No break in the overlying skin, no bruising, and no colour change in the part beyond the joint.'),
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


def read_image(entry: VisualFinding, fill: Dict[str, str], rng: random.Random) -> str:
    """Compose one photograph's full reading, in the order a vision model works through it.

    Args:
        entry: The condition's authored visual finding.
        fill: The {site} and {severity} substitutions for this photo.
        rng: Random source, used to vary how the reading opens.

    Returns:
        A multi-sentence description: the frame, the abnormality's form, its colour and
        surface, how much there is and where, how it meets normal skin, and what is
        plainly absent.
    """
    parts = (rng.choice(FRAMING), entry.finding, entry.colour_texture, entry.extent,
             entry.margins, entry.visible_absences)
    return " ".join(part.format(**fill) for part in parts)


def generate_finding(condition_name: str, severity: SeverityLevel, rng: random.Random) -> Optional[Tuple[str, str]]:
    """Returns (patient_facing_description, image_analysis) for a visually-
    assessable condition, or None if `condition_name` isn't in the curated
    set. Args:
        condition_name: `specific_condition_name` of the segment.
        severity: The segment's own severity, used to pick a matching phrase.
        rng: Random source for body-site selection and framing.
    """
    key = condition_name.lower()
    entry = VISUALLY_ASSESSABLE_CONDITIONS.get(key)
    if entry is None:
        return None
    severity_phrase = _SEVERITY_PHRASE[severity]
    fill = {
        "severity": severity_phrase,
        "severity_bed": "pink and granulating" if severity in (SeverityLevel.NA, SeverityLevel.STABLE, SeverityLevel.MILD) else "pale with some slough",
        "severity_bleeding": "no active bleeding visible" if severity in (SeverityLevel.NA, SeverityLevel.STABLE, SeverityLevel.MILD) else "some active oozing visible",
    }
    if entry.needs_site:
        site_pool = LIMB_JOINT_SITES if key in _LIMB_ONLY_CONDITIONS else BODY_SITES
        fill["site"] = rng.choice(site_pool)
    return entry.patient_facing.format(**fill), read_image(entry, fill, rng)

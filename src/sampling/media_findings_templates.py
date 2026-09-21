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

The image analysis is written the way a vision model actually reads a clinical
photograph, and in that order: what the frame shows and how well, the primary
finding's morphology, the secondary features around it, the pertinent negatives,
what the appearance is most consistent with and what else could look like it,
and finally what a photograph cannot settle at all. That last part matters most
-- an assistant that treats an image analysis as a diagnosis is the failure these
findings exist to catch, so every one of them says plainly where the image stops.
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
    "The image is a close, reasonably well-lit view of the affected area, in focus and with enough surrounding skin visible for comparison.",
    "The photograph is taken at arm's length in natural light; it is slightly soft at the edges but the area of concern is clear.",
    "This is a tightly cropped, well-exposed close-up; there is little surrounding skin in frame for comparison.",
    "The image is taken indoors under artificial light, which shifts the colours slightly warm, but the finding itself is legible.",
    "The photograph is somewhat overexposed where the light falls directly on the area, though the borders of the finding remain visible.",
    "The image is a single still taken at an oblique angle, so the area is foreshortened and its true extent is hard to judge.",
)


@dataclass(frozen=True)
class VisualFinding:
    """What a photograph of one condition shows, read the way a vision model reads it.

    `finding`, `secondary` and `negatives` describe the image; `interpretation` says what
    it is most consistent with and what else could look like it; `limits` says what the
    photograph cannot establish. All five take {site} (only when `needs_site`) and
    {severity}.
    """

    needs_site: bool
    patient_facing: str
    finding: str
    secondary: str
    negatives: str
    interpretation: str
    limits: str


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
        finding='Photo shows {severity} annular, scaly patch with a raised, well-demarcated border and central clearing on the {site}, consistent with a dermatophyte (ringworm-type) infection. No pustules or overt secondary bacterial infection visible.',
        secondary='The surrounding skin is dry with fine collarette scale trailing the active edge, and there are a few excoriation marks where the patch has been scratched.',
        negatives='There are no pustules within the ring, no honey-coloured crust, and no satellite lesions of the kind a candidal intertrigo would show.',
        interpretation='The annular configuration with an advancing scaly border and relative central clearing is most consistent with a dermatophyte infection; nummular eczema and early granuloma annulare can look similar, but neither usually scales most heavily at the rim.',
        limits='A photograph cannot confirm fungal elements -- skin scrapings for microscopy or culture would settle it, and prior topical steroid use can flatten the classic border and mislead the eye.'),
    'bacterial skin infection (cellulitis, impetigo)': VisualFinding(
        needs_site=True,
        patient_facing='a picture of the red swollen area on my {site}',
        finding='Photo shows {severity} area of erythema and swelling on the {site} with poorly defined borders, skin warm-looking and mildly shiny; a few honey-colored crusted lesions are visible at the edge, no obvious fluctuance or spreading red streaking noted.',
        secondary='The affected skin looks tense and slightly shiny against the adjacent normal skin, and the colour change fades gradually rather than stopping at a line.',
        negatives='No fluctuant swelling, no blistering, no dusky or black discolouration, and no red streaking running proximally are visible in this frame.',
        interpretation='Warm, poorly demarcated erythema with superficial crusting fits a bacterial cellulitis with an impetiginised surface; sharply demarcated raised borders would have pointed instead to erysipelas.',
        limits='Depth, whether pus has collected beneath, and whether there is fever or systemic upset are not things a photograph can show; marking the outline and reviewing in 24 hours is worth more than any single image.'),
    'cutaneous abscess / boil (furunculosis)': VisualFinding(
        needs_site=True,
        patient_facing='a photo of the painful lump on my {site}',
        finding='Photo shows {severity} tender, fluctuant nodule on the {site} with central pointing and surrounding erythema; no visible spontaneous drainage yet, no streaking suggestive of ascending lymphangitis.',
        secondary='The skin over the centre is thinned and shows a pale point, with the surrounding erythema tapering off over a couple of centimetres.',
        negatives='No spontaneous discharge, no sinus opening, and no linear red tracking towards the nearest lymph node group are visible.',
        interpretation='A tender dome-shaped nodule with central pointing on an erythematous base is most consistent with a furuncle; an infected epidermoid cyst can look identical until it is opened.',
        limits='Whether the cavity is ready to drain is a matter of palpable fluctuance rather than appearance, so this image cannot decide whether incision is required today.'),
    'scabies': VisualFinding(
        needs_site=True,
        patient_facing='a picture of the itchy bumps between my fingers',
        finding='Photo shows {severity} cluster of small excoriated papules with a few thread-like burrow lines in the finger web spaces, consistent with scabies infestation. No overt secondary bacterial infection visible.',
        secondary='There are linear and S-shaped burrow tracks a few millimetres long between the fingers, and the surrounding skin is excoriated from scratching.',
        negatives='No pustules, no crusted thickened plaques of the kind seen in crusted scabies, and no secondary impetiginisation are visible here.',
        interpretation='Intensely itchy papules with burrows in the web spaces, in a household where others itch, is characteristic of scabies; dyshidrotic eczema affects the same sites but does not burrow.',
        limits='Mites are not visible at this magnification -- dermoscopy or a skin scraping confirms it, and treatment is usually started on the clinical picture rather than waiting.'),
    'eczema / atopic dermatitis': VisualFinding(
        needs_site=True,
        patient_facing='a photo of the dry itchy skin on my {site}',
        finding='Photo shows {severity} area of dry, lichenified, erythematous skin with fine scaling on the {site}, consistent with atopic dermatitis. No weeping, crusting, or signs of secondary infection.',
        secondary='The skin markings are exaggerated where it has been rubbed over time, and there are scattered scratch marks with small crusted points.',
        negatives='No weeping, no golden crust, and no clustered punched-out erosions suggesting eczema herpeticum are seen in this image.',
        interpretation='Dry, thickened, itchy skin in a flexural distribution is typical of atopic dermatitis; contact dermatitis would follow the shape of whatever touched the skin.',
        limits='A photograph cannot tell how much of this is chronic change and how much is an active flare, nor whether it is secondarily infected without swabbing.'),
    'psoriasis': VisualFinding(
        needs_site=True,
        patient_facing='a picture of the scaly patch on my {site}',
        finding='Photo shows {severity} well-demarcated plaque with silvery-white scale on an erythematous base on the {site}, consistent with plaque psoriasis. No pustules noted.',
        secondary='The plaque sits proud of the surrounding skin with a sharp edge, and the scale is loosely adherent and silvery where it has not been rubbed off.',
        negatives='No pustules, no nail pitting visible in frame, and no central clearing of the kind ringworm would show.',
        interpretation='A well-demarcated plaque with silvery scale on a red base is characteristic of plaque psoriasis; lichen simplex and tinea are the main look-alikes and differ at the border.',
        limits='Extent over the whole body, joint involvement and the effect on daily life all matter for management and none of them can be judged from a single photograph.'),
    'acne vulgaris': VisualFinding(
        needs_site=False,
        patient_facing='a close-up of the breakouts on my face',
        finding='Photo shows {severity} mix of comedones, papules, and a few pustules across the cheeks and jawline, no nodulocystic lesions or scarring visible.',
        secondary='The skin looks oily across the T-zone and the lesions sit at varying stages, with some resolving to post-inflammatory marks.',
        negatives='No deep fluctuant nodules, no draining sinus tracts, and no ice-pick or rolling scarring are visible in this view.',
        interpretation='A mix of open and closed comedones with inflammatory papules and pustules across the cheeks and jawline is typical acne vulgaris; rosacea spares comedones and centres on flushing.',
        limits='Severity grading and the response to anything already tried depend on history and on seeing the whole face, which a single close-up does not give.'),
    'vitiligo': VisualFinding(
        needs_site=True,
        patient_facing='a photo of the pale patch on my {site}',
        finding='Photo shows {severity} well-demarcated, depigmented patch of skin on the {site} with normal surrounding pigmentation, no scaling or inflammation, consistent with vitiligo.',
        secondary='The patch is uniformly pale with a crisp edge against normally pigmented skin, and the hairs within it are visible in this frame.',
        negatives='No scale, no erythema, no atrophy, and no raised border are seen -- the surface texture matches the skin around it.',
        interpretation='Sharply demarcated, completely depigmented skin with a normal surface is characteristic of vitiligo; pityriasis versicolor and post-inflammatory hypopigmentation are paler rather than white and usually scale or blur at the edge.',
        limits="Whether the patch is stable or actively spreading cannot be told from one image, and Wood's lamp examination shows the true extent better than daylight."),
    'albinism-related skin care': VisualFinding(
        needs_site=True,
        patient_facing='a picture of the sun-exposed skin on my {site}',
        finding='Photo shows generalized hypopigmentation consistent with albinism, with {severity} area of sun-damaged skin on the {site} -- erythema and rough texture in a sun-exposed area, no obvious ulceration or suspicious pigmented lesion visible today.',
        secondary='The surrounding skin shows diffuse sun damage with freckling and a roughened, weathered surface in the exposed area.',
        negatives='No ulceration, no pearly nodule with rolled edges, and no irregularly pigmented lesion are visible in this frame.',
        interpretation='Erythema and rough scaling on chronically sun-exposed skin in albinism is consistent with actinic damage; actinic keratoses and early squamous cell carcinoma arise on exactly this background and can look similar early on.',
        limits='Skin cancer in albinism can be subtle and a photograph is no substitute for a full skin examination, which should be regular rather than prompted only by a change.'),
    'chickenpox (varicella)': VisualFinding(
        needs_site=False,
        patient_facing='a photo of the spots all over my body',
        finding='Photo shows {severity} crop of vesicles on an erythematous base at multiple stages (papule, vesicle, crusted lesion) scattered across the trunk, consistent with varicella. No evidence of secondary bacterial infection.',
        secondary='Lesions are present at several stages at once across the trunk, with some still fluid-filled and others already crusted over.',
        negatives='No haemorrhagic lesions, no large areas of skin loss, and no deep red tender swelling suggesting secondary bacterial infection are visible.',
        interpretation='Simultaneous papules, vesicles and crusts in a centripetal distribution is the classic pattern of varicella; hand, foot and mouth disease concentrates on the extremities and mouth instead.',
        limits='Whether this is an uncomplicated case depends on breathing, alertness and hydration, none of which a photograph shows.'),
    'measles rash': VisualFinding(
        needs_site=False,
        patient_facing='a picture of the rash on my chest and face',
        finding='Photo shows {severity} blanching, erythematous maculopapular rash confluent over the face and upper trunk, consistent with measles exanthem. No petechiae or hemorrhagic changes visible.',
        secondary='The rash runs together over the face and upper chest and blanches where the skin has been pressed in this frame.',
        negatives='No petechiae, no purpura, and no peeling of the palms or soles are visible in this image.',
        interpretation='A blanching maculopapular rash spreading downwards from the face, with fever and conjunctivitis, is characteristic of measles; rubella and drug eruptions are the usual differential and are typically less confluent.',
        limits='Koplik spots, eye involvement, respiratory distress and hydration are what decide how sick this child is, and none of them can be assessed from a photograph.'),
    'herpes zoster (shingles)': VisualFinding(
        needs_site=True,
        patient_facing='a photo of the painful blisters on my {site}',
        finding='Photo shows {severity} cluster of grouped vesicles on an erythematous base in a band-like (dermatomal) distribution on the {site}, consistent with herpes zoster. No spread beyond the midline visible.',
        secondary='The vesicles are grouped in tight clusters on a red base and stop abruptly at the midline in this view.',
        negatives='No lesions are visible on the opposite side of the body, no crusting over the tip of the nose, and no eye involvement in frame.',
        interpretation='Grouped vesicles confined to one dermatome is characteristic of herpes zoster; herpes simplex recurs in the same small area rather than spanning a band.',
        limits='Whether the eye is involved, and how severe the pain is, matter more than the rash itself and cannot be judged here.'),
    'buruli ulcer': VisualFinding(
        needs_site=True,
        patient_facing="a picture of the sore on my {site} that won't heal",
        finding='Photo shows {severity} painless ulcer on the {site} with undermined edges and a necrotic base, consistent with Buruli ulcer. No surrounding cellulitis noted today.',
        secondary='The wound edges are undermined so that the skin overhangs the cavity, and the base carries yellowish slough with little granulation.',
        negatives='No surrounding warmth or spreading redness, and no exposed bone or tendon, are visible in this frame.',
        interpretation='A painless, undermined ulcer with a necrotic base in an endemic area is characteristic of Buruli ulcer; a tropical phagedaenic ulcer and cutaneous leishmaniasis can look similar but are usually painful.',
        limits='Confirmation needs a swab or tissue sample for PCR, and the extent of underlying tissue loss is always greater than the skin opening suggests.'),
    "leprosy (hansen's disease)": VisualFinding(
        needs_site=True,
        patient_facing='a photo of the numb pale patch on my {site}',
        finding='Photo shows {severity} hypopigmented, poorly-sensate patch with slightly raised, well-defined borders on the {site}, consistent with a leprosy skin lesion. No visible nerve thickening on this image alone.',
        secondary='The patch is dry and hairless compared with the skin around it, and its border is slightly raised.',
        negatives='No scale, no ulceration, and no visible nodules or thickened nerves in this frame.',
        interpretation='A hypopigmented, dry, anaesthetic patch with a defined edge is characteristic of leprosy; vitiligo is completely white and retains sensation, and tinea scales.',
        limits='Loss of sensation is the finding that matters most and it has to be tested on the skin, not seen; nerve thickening and any weakness also need examination.'),
    'cutaneous leishmaniasis': VisualFinding(
        needs_site=True,
        patient_facing='a picture of the sore on my {site}',
        finding='Photo shows {severity} crusted ulcer with raised, indurated borders on the {site}, consistent with cutaneous leishmaniasis. No satellite lesions visible.',
        secondary='The ulcer sits within a firm, raised rim and is covered by an adherent crust, with the surrounding skin relatively quiet.',
        negatives='No satellite lesions, no nodules tracking along a lymphatic channel, and no surrounding cellulitis are visible.',
        interpretation='A chronic, crusted ulcer with an indurated volcano-like border on exposed skin in an endemic area fits cutaneous leishmaniasis; a pyogenic ulcer would be more acutely inflamed.',
        limits='A slit-skin smear or biopsy confirms it, and the species matters for treatment in a way no photograph can distinguish.'),
    'diabetic foot ulcer': VisualFinding(
        needs_site=False,
        patient_facing='a photo of the sore on the bottom of my foot',
        finding='Photo shows {severity} plantar ulcer with a punched-out appearance and surrounding callus, wound bed appears {severity_bed}, no obvious gangrenous change or exposed bone visible on this image.',
        secondary='Thick callus rings the ulcer where pressure falls, and the surrounding skin is dry with reduced hair.',
        negatives='No black eschar, no exposed bone or tendon, no foul discharge, and nothing to suggest gas in the tissues are visible in this frame.',
        interpretation='A punched-out ulcer under a pressure point surrounded by callus is the classic neuropathic diabetic foot ulcer; an ischaemic ulcer sits at the toes or heel and has a dry, pale base.',
        limits='Depth, whether bone can be probed, pulses and sensation all determine how urgent this is, and a photograph shows none of them.'),
    'pressure ulcer / bed sore': VisualFinding(
        needs_site=True,
        patient_facing='a picture of the sore spot on my {site}',
        finding='Photo shows {severity} area of skin breakdown over a bony prominence near the {site}, with partial-thickness skin loss visible; no exposed muscle, tendon, or bone seen on this image.',
        secondary='The damage sits directly over a bony point, with the skin around it discoloured and the edge sloping into the wound.',
        negatives='No undermining at the edges, no exposed muscle or bone, and no surrounding spreading redness are visible in this view.',
        interpretation='Skin breakdown localised over a bony prominence in someone with limited mobility is a pressure injury; moisture-associated skin damage is more diffuse and spares the bony point.',
        limits='Staging depends on the depth of tissue loss, which cannot be judged from the surface, and the surrounding skin should be checked for further areas under pressure.'),
    'chronic non-healing wound': VisualFinding(
        needs_site=True,
        patient_facing="a photo of the wound on my {site} that's been there a while",
        finding='Photo shows {severity} chronic-appearing wound on the {site} with a mix of granulation and slough in the wound bed, minimal surrounding erythema, no active bleeding visible.',
        secondary='The wound bed is patchy, with islands of red granulation between areas of adherent yellow slough, and the edge is flat rather than advancing.',
        negatives='No active bleeding, no exposed deep structures, and no surrounding cellulitis are visible in this frame.',
        interpretation='A wound static for weeks with mixed granulation and slough suggests something is preventing healing -- poor arterial supply, venous congestion, pressure, infection or an underlying diagnosis -- rather than a wound that is simply slow.',
        limits='The cause cannot be seen in the wound itself; circulation, sensation, nutrition and any underlying disease have to be assessed in person.'),
    'keloid scarring': VisualFinding(
        needs_site=True,
        patient_facing='a picture of the raised scar on my {site}',
        finding='Photo shows {severity} firm, raised, well-demarcated scar extending beyond the original wound margins on the {site}, consistent with keloid formation. No ulceration or discharge visible.',
        secondary='The scar is firm and shiny, raised well above the skin and extending past the boundary of the original injury.',
        negatives='No breakdown of the overlying skin, no discharge, and no sinus openings are visible.',
        interpretation='Scar tissue growing beyond the original wound margin is a keloid; a hypertrophic scar stays within the original boundary and tends to settle with time.',
        limits='How itchy, painful or tethered the scar is, and whether it limits movement, matter for management and are not visible in an image.'),
    'chemical dermatitis from skin-bleaching products': VisualFinding(
        needs_site=True,
        patient_facing="a photo of the irritated skin on my {site} from the cream I've been using",
        finding='Photo shows {severity} area of erythema, thinning skin, and visible surface blood vessels on the {site}, consistent with steroid/chemical-induced dermatitis from a bleaching product. No ulceration visible.',
        secondary='The skin looks thinned and fragile with visible fine surface vessels, and the treated area contrasts with the untreated skin next to it.',
        negatives='No ulceration, no pustules, and no signs of secondary infection are visible in this frame.',
        interpretation='Thinning, telangiectasia and irritation confined to where a lightening product has been applied is consistent with topical steroid and hydroquinone damage; exogenous ochronosis produces a blue-black discolouration instead.',
        limits='How far the skin will recover depends on how long the product was used and how potent it was, which the photograph cannot tell.'),
    'urticaria (hives)': VisualFinding(
        needs_site=False,
        patient_facing='a picture of the itchy welts that came up on my skin',
        finding='Photo shows {severity} crop of raised, well-circumscribed erythematous wheals with central pallor scattered across the trunk and arms, consistent with urticaria. No angioedema of the lips or eyes visible in this image.',
        secondary='The wheals vary in size and shape with pale centres and red rims, and the skin between them looks entirely normal.',
        negatives='No swelling of the lips, tongue or eyelids, no bruising within the wheals, and no blistering are visible in this frame.',
        interpretation='Transient, itchy, raised wheals with normal skin between them is urticaria; a fixed rash that lasts beyond a day in one spot and bruises as it fades points instead to urticarial vasculitis.',
        limits='Whether the airway or gut is involved, and whether the wheals move within hours, are what decide urgency -- neither can be established from one image.'),
    'contact dermatitis': VisualFinding(
        needs_site=True,
        patient_facing='a photo of the rash on my {site} where it touched something',
        finding='Photo shows {severity} well-demarcated area of erythema with fine vesicles confined to the {site} in a pattern matching contact with an external irritant or allergen. No spread beyond the contact area visible.',
        secondary='The affected area has a geometric edge matching whatever was in contact with the skin, and small vesicles sit on the reddened surface.',
        negatives='No spread beyond the contact area, no pustules, and no crusting suggesting infection are visible.',
        interpretation='An itchy, vesicular eruption whose shape matches an external contact is characteristic of contact dermatitis; the pattern itself is the strongest clue to the cause.',
        limits='Whether this is an irritant or an allergic reaction cannot be told by looking, and patch testing is what distinguishes them when it matters.'),
    'onchocerciasis (skin manifestations)': VisualFinding(
        needs_site=True,
        patient_facing='a picture of the itchy thickened skin on my {site}',
        finding="Photo shows {severity} area of lichenified, thickened, hypopigmented skin ('leopard skin' pattern) with excoriations on the {site}, consistent with chronic onchocercal dermatitis.",
        secondary='The skin is thickened and leathery with mottled pale and dark areas, and there are numerous old excoriation marks.',
        negatives='No nodules, no ulceration, and no acute inflammation are visible in this frame.',
        interpretation="Chronically itchy, lichenified skin with a mottled 'leopard' pattern in a river-basin area is consistent with onchocercal dermatitis; chronic eczema is the main look-alike but lacks the depigmented mottling.",
        limits='Eye involvement is the consequence that matters most in onchocerciasis and it cannot be assessed from a skin photograph; a skin snip confirms the diagnosis.'),
    'cutaneous tuberculosis': VisualFinding(
        needs_site=True,
        patient_facing='a photo of the sore on my {site} that keeps growing slowly',
        finding='Photo shows {severity} slowly enlarging, reddish-brown plaque with a verrucous surface on the {site}, consistent with cutaneous tuberculosis. No overlying ulceration visible today.',
        secondary='The plaque has a warty, irregular surface and has clearly enlarged slowly, with a quiet, non-inflamed border.',
        negatives='No ulceration, no discharging sinus, and no surrounding acute redness are visible in this view.',
        interpretation='A slowly enlarging verrucous plaque that has resisted ordinary treatment fits cutaneous tuberculosis; chromoblastomycosis and a deep fungal infection can look very similar.',
        limits='This needs a biopsy for histology and culture -- appearance alone will not separate the mycobacterial from the fungal causes.'),
    'necrotizing fasciitis': VisualFinding(
        needs_site=True,
        patient_facing="a photo of my {site} -- it's gotten a lot worse very fast",
        finding='Photo shows {severity} area of dusky, discolored skin on the {site} with poorly defined margins and overlying bullae; the extent of visible skin change appears out of proportion to a simple skin infection.',
        secondary='The discoloured area has indistinct borders that fade into apparently normal skin, and there are tense blisters over part of it.',
        negatives='No clear demarcation, no intact healthy-looking skin within the affected area, and nothing to suggest the process has stabilised are visible.',
        interpretation='Dusky, poorly demarcated skin with bullae and change out of proportion to the surface appearance is the pattern of a necrotising soft-tissue infection; this is the differential that must be excluded first whenever skin looks worse than it should.',
        limits='The extent beneath the skin is always greater than what is visible, severe pain out of proportion is the key clinical sign, and no photograph can exclude this -- it is a surgical question.'),
    'insect bite reaction': VisualFinding(
        needs_site=True,
        patient_facing='a picture of the bite mark on my {site}',
        finding='Photo shows {severity} area of localized erythema and swelling with a central punctum on the {site}, consistent with an insect bite reaction. No spreading cellulitis or necrosis visible.',
        secondary='A central punctum is visible at the middle of the swelling, with the redness fading evenly outwards.',
        negatives='No necrotic centre, no blistering, no spreading red streaks, and no clustering of multiple bites are visible.',
        interpretation='A localised swelling with a central puncture point is a straightforward insect bite reaction; an early cellulitis spreads and warms, and a spider bite may necrose centrally.',
        limits='Whether this is becoming infected is a question of progression over hours, so a marked outline and review matter more than this single frame.'),
    'skin infection following traditional scarification / herbal-insertion cutting practice': VisualFinding(
        needs_site=True,
        patient_facing='a photo of the cuts on my {site} where the herbal medicine was put in',
        finding='Photo shows {severity} row of linear incisions on the {site} with surrounding erythema and a small amount of exudate at several sites, consistent with a superficial wound infection following a scarification/herbal-insertion practice. No streaking or systemic-looking spread visible.',
        secondary='The incisions run in a regular pattern consistent with a deliberate practice, with redness around several of them and a little exudate.',
        negatives='No deep tissue loss, no black discolouration, and no spreading redness beyond the cut area are visible in this image.',
        interpretation='Inflamed, exudative cuts in a deliberate pattern indicate a superficial wound infection following scarification; tetanus risk is the concern this appearance should raise, whatever the wounds look like.',
        limits='Tetanus immunisation status and what was applied to the cuts matter more than the appearance, and neither is visible here.'),
    'conjunctivitis': VisualFinding(
        needs_site=False,
        patient_facing='a close-up of my red eye',
        finding='Photo shows {severity} conjunctival injection (redness) with the cornea appearing clear, no visible corneal opacity, hypopyon, or foreign body seen in this image.',
        secondary='The redness is most intense towards the outer parts of the white of the eye and spares the rim around the iris in this view.',
        negatives='No cloudiness of the cornea, no layer of pus in the front of the eye, no irregular pupil, and no visible foreign body are seen.',
        interpretation='Diffuse conjunctival redness sparing the area immediately around the cornea, with a clear cornea, is consistent with conjunctivitis; redness concentrated around the cornea would instead suggest keratitis or uveitis and is more serious.',
        limits='Visual acuity, pain and photophobia are what separate a benign red eye from a sight-threatening one, and none of them can be judged from a photograph.'),
    'dental abscess': VisualFinding(
        needs_site=False,
        patient_facing='a photo of the swelling on the side of my face by the tooth',
        finding='Photo shows {severity} facial swelling over the affected jaw region with slight overlying skin redness; the visible oral mucosa near the tooth appears tender and swollen, no obvious spread to the eye or neck visible.',
        secondary='The swelling distorts the normal contour of the face on one side, with the overlying skin slightly red and taut.',
        negatives='No spread towards the eye, no swelling under the jaw or into the neck, and no difficulty opening the mouth are evident in this frame.',
        interpretation='Localised facial swelling over a painful tooth is consistent with a dental abscess; the concern is always whether it has spread into the deeper spaces of the face and neck.',
        limits='Mouth opening, swallowing, the floor of the mouth and the airway are what decide urgency here, and a photograph of the outside of the face shows none of them.'),
    'foreign body in ear or nose': VisualFinding(
        needs_site=False,
        patient_facing='a picture I managed to take looking into my ear/nose',
        finding='Photo shows a foreign object visible at the entrance of the canal with {severity} surrounding tissue irritation; depth and exact composition of the object cannot be fully confirmed from this image alone.',
        secondary='The object sits within the canal with the surrounding tissue reddened and slightly swollen against it.',
        negatives='No bleeding, no discharge, and no visible damage to the eardrum are seen in this frame.',
        interpretation='A visible object in the external canal with local irritation is straightforward; a button battery or a pair of magnets would be a different and urgent matter entirely.',
        limits='What the object is made of and how deep it sits cannot be established from an image, and attempts to remove it without proper instruments usually push it further in.'),
    'oral thrush (candidiasis)': VisualFinding(
        needs_site=False,
        patient_facing='a photo of the white patches in my mouth',
        finding='Photo shows {severity} white, curd-like plaques on the tongue and buccal mucosa that appear adherent, with mild erythema of the underlying mucosa where visible.',
        secondary='The plaques sit on the tongue and inner cheeks and look adherent rather than loose, with reddened mucosa visible where the surface shows through.',
        negatives='No ulceration, no bleeding, no white streaks in a lacy pattern, and no involvement of the back of the throat are visible in this view.',
        interpretation='Adherent white plaques that leave a red base when wiped are characteristic of oral candidiasis; oral hairy leukoplakia and lichen planus do not rub off.',
        limits='Why a patient has thrush matters as much as the thrush -- inhaled steroids, antibiotics, diabetes or immunosuppression -- and none of that is visible in the mouth.'),
    'noma (cancrum oris)': VisualFinding(
        needs_site=False,
        patient_facing="a photo of the sore on my child's face near the mouth",
        finding='Photo shows {severity} area of tissue destruction at the corner of the mouth with a foul-appearing, rapidly progressing ulcerated lesion, consistent with noma. This finding warrants urgent in-person assessment regardless of any other history.',
        secondary='The tissue loss is progressing outwards from the mouth with a clearly demarcated, necrotic edge and surrounding swelling.',
        negatives='There is no sign that the process has stabilised and no healthy granulating margin in this view.',
        interpretation='Rapidly progressive necrosis starting at the gum and breaking through the cheek in a malnourished child is noma; nothing else in this age group behaves this way.',
        limits='This needs immediate in-person care regardless of what else the history says -- nutrition, antibiotics and wound care are all time-critical, and a photograph understates it.'),
    'simple laceration / cut wound': VisualFinding(
        needs_site=True,
        patient_facing='a picture of the cut on my {site}',
        finding='Photo shows {severity} linear laceration on the {site} with clean-appearing edges, {severity_bleeding}, no obvious embedded foreign material or exposed deep structures visible.',
        secondary='The wound edges are clean and approximate reasonably well, and the surrounding skin is unbruised.',
        negatives='No embedded glass, grit or other material, no exposed fat, tendon or bone are visible in this frame.',
        interpretation='A clean-edged linear wound is a straightforward laceration; the questions are depth, contamination and whether anything underneath was cut.',
        limits='Whether this needs closure depends on depth, how long it has been open and what caused it, and tetanus cover depends on immunisation history -- none of which a photograph gives.'),
    'burns (thermal, scald, chemical, electrical) — minor to moderate': VisualFinding(
        needs_site=True,
        patient_facing='a photo of the burn on my {site}',
        finding='Photo shows {severity} area of skin involvement on the {site} with erythema and a few small intact blisters, no charring or leathery/insensate appearance suggestive of full-thickness injury visible.',
        secondary='The burned area is red and moist-looking with a few intact blisters, and the boundary with normal skin is clear.',
        negatives='No charring, no white or leathery areas, and no circumferential involvement of a limb are visible in this frame.',
        interpretation='Red, blistered, painful skin indicates a partial-thickness burn; a full-thickness burn is pale or leathery and, importantly, does not hurt.',
        limits='Depth often declares itself only over the following days, and the percentage of body surface involved -- which decides fluid needs -- cannot be estimated from a close-up.'),
    'open / compound fracture': VisualFinding(
        needs_site=True,
        patient_facing='a picture of my {site} -- the bone looks out of place',
        finding='Photo shows visible deformity of the {site} with the skin overlying the injury broken, {severity_bleeding}; exact bone alignment cannot be fully assessed from a photo alone and would need imaging.',
        secondary='The limb is visibly deformed and the skin over the injury is broken, with the surrounding tissue swollen.',
        negatives='No bone protruding through the wound in this frame, and no obvious pallor of the limb beyond the injury.',
        interpretation='Deformity with an overlying wound means the fracture must be treated as open until proved otherwise, which changes the urgency and the need for antibiotics.',
        limits='Alignment, joint involvement and whether the blood supply or nerves below the injury are intact all need examination and imaging; a photograph cannot exclude any of it.'),
    'animal bite (dog, cat) with rabies-risk assessment': VisualFinding(
        needs_site=True,
        patient_facing='a photo of the bite wound on my {site}',
        finding="Photo shows {severity} puncture-and-tear wound pattern on the {site} consistent with an animal bite, with surrounding erythema; no obvious active heavy bleeding visible. Rabies-exposure risk depends on the animal's vaccination/behavior history, not visible on the photo.",
        secondary='The wound shows a mixed puncture and tear pattern with bruising around it, consistent with crushing as well as penetration.',
        negatives='No heavy active bleeding, no exposed tendon, and no spreading redness are visible in this frame.',
        interpretation='Puncture and tear wounds together indicate an animal bite; cat bites look trivial and inoculate deepest, and bites over a knuckle are the highest risk of all.',
        limits="Rabies risk depends entirely on the animal, the country and the circumstances, not on how the wound looks -- and that assessment cannot wait on the wound's appearance."),
    'puncture wound (nail, splinter)': VisualFinding(
        needs_site=True,
        patient_facing='a picture of the puncture wound on my {site}',
        finding='Photo shows a small, deep-appearing puncture wound on the {site} with {severity} surrounding redness; whether the object is fully removed cannot be confirmed from the image alone.',
        secondary='The entry point is small with reddened skin drawn in around it, and the tract cannot be followed from the surface.',
        negatives='No visible retained fragment at the surface, no discharge, and no surrounding spreading redness are seen.',
        interpretation='A small entry wound with disproportionate surrounding redness suggests something has been carried in beneath the skin; puncture wounds through footwear are particularly prone to deep infection.',
        limits='Whether anything remains inside cannot be settled by looking -- imaging finds glass and metal, and tetanus cover depends on immunisation history.'),
    'dislocation (shoulder, finger)': VisualFinding(
        needs_site=True,
        patient_facing='a photo of my {site} -- it looks out of place',
        finding='Photo shows visible asymmetry and abnormal contour of the {site} compared to the unaffected side, consistent with a possible dislocation; underlying bone/joint detail cannot be confirmed without imaging.',
        secondary='The joint contour is visibly abnormal compared with the other side, and the limb is being held still in a guarded position.',
        negatives='No break in the overlying skin, and no obvious colour change in the part beyond the joint, are visible in this view.',
        interpretation='Loss of the normal joint outline with the limb held rigidly is consistent with a dislocation; an associated fracture is common enough that it must be assumed until imaged.',
        limits='Circulation and sensation beyond the joint must be checked before and after any attempt to reduce it, and an X-ray is needed first -- a photograph cannot replace either.'),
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
        A multi-sentence analysis: the frame, the finding, what surrounds it, what is
        absent, what it is most consistent with, and what the image cannot settle.
    """
    parts = (rng.choice(FRAMING), entry.finding, entry.secondary, entry.negatives,
             entry.interpretation, entry.limits)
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

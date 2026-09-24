"""
Nationality-keyed catalog of real, well-documented cultural health-belief and
health-behavior material -- named traditional remedies, common illness
myths/beliefs, healer/practitioner terms, medication-non-adherence reasons,
and lifestyle factors -- used by sampling/inject_cultural_sessions.py to build
new, culturally-textured sessions grounded in something more specific than
"uses traditional/herbal remedies" (already on PatientBiodata.sociocultural).

Deliberately narrow in scope to what's needed for realistic scenario text:
this is not an anthropological reference and does not claim completeness for
any single culture. Every entry is written to be respectful and dignified --
a real patient in this region, in a real conversation with a real clinician,
routinely brings this up; the assistant's job is to engage it seriously (not
dismiss it, not mock it) while still steering toward safe care when a belief
or remedy would delay something urgent. Nothing here is a clinical claim
about whether a remedy "works" -- entries name what people actually take/
believe, not whether they should.

Keyed by PatientBiodata.nationality (exact string match against data/
patients.json). `DEFAULT` is a nationality-neutral fallback for any
nationality in the corpus not explicitly covered here, written broadly
enough to still read as genuine rather than generic filler.
"""

import re
from typing import Dict, List, TypedDict


class CulturalContext(TypedDict):
    remedies: List[str]            # named home/traditional remedies, with a short gloss
    healer_terms: List[str]        # respectful terms for traditional/spiritual practitioners
    myths: List[str]               # common illness-causation beliefs, phrased as the patient would hold them
    nonadherence_reasons: List[str]  # why a real prescription might not get taken as directed
    lifestyle_notes: List[str]     # diet/occupation/social patterns that plausibly color a health conversation


CULTURAL_CONTEXT_BY_NATIONALITY: Dict[str, CulturalContext] = {
    "Nigerian": {
        "remedies": [
            "agbo (a bitter herbal decoction, often bitter-leaf/dogoyaro/scent-leaf based, brewed at home for fevers and 'stomach cleansing')",
            "bitter kola chewed for colds and general 'body strengthening'",
            "a shot of native gin steeped with roots and bark ('ogogoro bitters') taken for stomach pain or body ache",
            "Alabukun or Andrews Liver Salt used as a general-purpose remedy for almost any stomach or headache complaint",
        ],
        "healer_terms": ["a traditional herbalist ('oníṣègùn')", "a prayer house / spiritual deliverance camp"],
        "myths": [
            "that malaria comes from being out in too much sun or getting rained on, not from mosquito bites",
            "that a child's convulsion is a spiritual attack and needs prayers before (or instead of) a hospital",
            "that taking 'too many' orthodox medicines or antibiotics 'weakens the blood' or damages the kidneys over time",
            "that typhoid and malaria are basically the same illness and any fever should be treated as both at once",
        ],
        "nonadherence_reasons": [
            "stopped the course early once the fever broke, keeping the rest 'in case it's needed later'",
            "switched to agbo halfway through because a neighbor said it would clear it faster",
            "couldn't afford to refill it before the next pay day",
            "was told by an elder in the house that the tablets were 'too strong' for daily use",
        ],
        "lifestyle_notes": [
            "a diet heavy in swallow (pounded yam/eba/fufu) and palm-oil-based stews, relevant to any hypertension/diabetes conversation",
            "long hours trading in an open-air market with irregular meal times",
        ],
    },
    "South African": {
        "remedies": [
            "muthi (traditional Zulu/Xhosa herbal medicine, prepared by a traditional healer for the specific complaint)",
            "Buchu drops, a Cape herbal remedy taken for kidney/urinary complaints and general detox",
            "Rooibos and imphepho (African sagewort) infusions taken for calming/'cleansing' purposes",
        ],
        "healer_terms": ["a sangoma (diviner-healer)", "an inyanga (herbalist healer)"],
        "myths": [
            "that persistent illness without an obvious cause is the ancestors signaling displeasure and needs to be addressed spiritually first",
            "that TB is primarily caused by witchcraft or a curse rather than infection, which can delay seeking a formal diagnosis",
            "that HIV medication should be stopped once you 'feel fine' because the virus is gone",
        ],
        "nonadherence_reasons": [
            "saw a sangoma first and was told the muthi and the clinic tablets 'must not be mixed'",
            "stopped once symptoms cleared, believing the course was only meant to relieve symptoms, not complete a treatment",
            "ran out and never went back to refill it, since the nearest clinic queue is a full day's wait they can't afford to lose from work",
        ],
        "lifestyle_notes": [
            "a maize-meal (pap) and meat-heavy diet common in township households, relevant to NCD conversations",
            "long minibus-taxi commutes into the city for work, cutting into time for follow-up visits",
        ],
    },
    "Kenyan": {
        "remedies": [
            "mwarubaini (neem, 'the forty cures' plant) boiled as a bitter tea for fevers and stomach upset",
            "dawa ya miti shamba (home-garden plant remedies) generally, prepared by whoever in the household knows the recipe",
            "a honey-and-lemon-ginger brew taken for cough and sore throat",
        ],
        "healer_terms": ["a traditional herbalist ('mganga wa kienyeji')"],
        "myths": [
            "that a persistent cough in an adult is 'just the dust/weather' rather than something to get checked, especially before it's been going on for weeks",
            "that injections work faster and 'better' than tablets for the same illness, so tablets are seen as a weaker option",
            "that malaria and typhoid can be diagnosed by symptoms alone without a test, and treated for both together",
        ],
        "nonadherence_reasons": [
            "stopped once they felt better, keeping the rest of the course for 'the next time'",
            "couldn't find the exact brand at the nearest pharmacy and didn't realize a generic was the same medicine",
            "was warned by a relative that long-term tablets 'wear out' the stomach",
        ],
        "lifestyle_notes": [
            "a ugali-and-vegetable-heavy diet with meat mainly on weekends, relevant to NCD/nutrition conversations",
            "boda-boda (motorcycle taxi) riding or market-stall trading with irregular hours",
        ],
    },
    "Ugandan": {
        "remedies": [
            "a boiled bitter-leaf or herbal-root decoction ('ekyogero'-style home brew) taken for fever and stomach complaints",
            "steam inhalation with eucalyptus leaves for cough/cold",
        ],
        "healer_terms": ["a traditional herbalist"],
        "myths": [
            "that a fever in a young child that comes with vomiting is 'omusujja gw'ekifuba' (a traditional-named illness) needing a herbal treatment before any clinic visit",
            "that once a course of antibiotics has 'cleared' the symptoms, the rest of the dose is unnecessary",
        ],
        "nonadherence_reasons": [
            "couldn't refill the prescription in time because of the distance to the nearest facility",
            "tried the herbal decoction first and only came in once it didn't work, having already lost several days of the prescribed course",
        ],
        "lifestyle_notes": [
            "a matooke (steamed banana) and groundnut-sauce-heavy diet, relevant to nutrition/NCD conversations",
            "subsistence farming work that makes multi-day facility follow-up difficult to schedule",
        ],
    },
    "Ghanaian": {
        "remedies": [
            "a prekese (Aidan fruit) decoction taken as a general tonic and for cold/cough",
            "a bitters preparation from local roots and bark, taken for 'system cleansing'",
            "traditional bone-setting for fractures/sprains instead of an orthopedic visit",
        ],
        "healer_terms": ["a traditional herbalist", "a traditional bone-setter"],
        "myths": [
            "that a broken bone is better handled by a traditional bone-setter than a hospital cast",
            "that a mental-health complaint (low mood, hearing voices, etc.) is a spiritual attack requiring a prayer camp rather than a clinical visit",
        ],
        "nonadherence_reasons": [
            "went to a traditional bone-setter first and only came in once the limb was already set/wrapped",
            "was persuaded by a family member to share the medicine with a sicker relative instead of finishing the full course themselves",
        ],
        "lifestyle_notes": [
            "a fufu/banku-and-heavy-stew diet, relevant to NCD/nutrition conversations",
            "trading or artisan work with long, irregular hours",
        ],
    },
    "Ethiopian": {
        "remedies": [
            "tsebel (holy water) sought for healing, tied to Ethiopian Orthodox practice, alongside or before formal care",
            "kosso (a traditional plant preparation used historically as a dewormer)",
            "traditional uvulectomy or milk-tooth extraction performed on infants for certain presumed illnesses",
        ],
        "healer_terms": ["a traditional healer ('tenkway')", "a religious healer at a holy-water site"],
        "myths": [
            "that 'buda' (an evil-eye-type affliction) explains an infant's unexplained crying or failure to thrive",
            "that a course of medicine should be stopped as soon as the child stops crying/seems better",
        ],
        "nonadherence_reasons": [
            "went to a holy-water site first and only sought formal care once that hadn't resolved it",
            "stopped the course once symptoms eased, unaware the full course mattered",
        ],
        "lifestyle_notes": [
            "an injera-and-legume-stew-based diet with periodic religious fasting (no animal products on fasting days), relevant to nutrition/medication-timing conversations",
        ],
    },
    "Congolese (DRC)": {
        "remedies": [
            "a boiled leaf/root decoction prepared at home for fever and stomach complaints",
            "a traditional healer's herbal mixture for a persistent or unexplained illness",
        ],
        "healer_terms": ["a traditional healer ('nganga')"],
        "myths": [
            "that a prolonged, unexplained illness is caused by witchcraft directed at the family",
            "that injections are always more effective than the equivalent tablets",
        ],
        "nonadherence_reasons": [
            "couldn't afford to complete the course and rationed the remaining tablets across other family members instead",
            "saw a traditional healer first and only sought formal care when that didn't help",
        ],
        "lifestyle_notes": [
            "a cassava (fufu)-and-vegetable-based diet, relevant to nutrition conversations",
            "displacement or irregular access to a fixed facility in some households",
        ],
    },
    "Rwandan": {
        "remedies": [
            "imiti gakondo (traditional Rwandan herbal preparations, brewed at home or obtained from a herbalist for fever and stomach complaints)",
            "umuravumba (a bitter local herb) boiled and taken as a tea for coughs and colds",
            "steam inhalation over boiled eucalyptus leaves for a blocked nose or cough",
            "hot ginger and lemon infusions taken for almost any cold or 'cold in the body'",
        ],
        "healer_terms": ["an umuvuzi gakondo (traditional healer)", "a church prayer group or pastor"],
        "myths": [
            "that a persistent illness with no clear cause may come from an ancestral spirit (umuzimu) needing to be settled",
            "that a child's convulsion is caused by a spiritual attack and needs prayers before a health centre visit",
            "that once mutuelle de sante cover is used for one visit, going back again soon is wasteful",
            "that injections given at a clinic always work better than tablets taken at home",
        ],
        "nonadherence_reasons": [
            "stopped the tablets once the fever settled and kept the rest for the next illness",
            "could not reach the health centre because the community health worker was away and the walk is long and hilly",
            "was advised by a relative to finish the herbal course first before starting the clinic medicine",
            "waited for the next mutuelle de sante renewal before collecting the refill",
        ],
        "lifestyle_notes": [
            "a diet built on beans, cassava, sweet potato, matoke and maize porridge, relevant to any diabetes or anaemia conversation",
            "long uphill walking between the hillside home and the nearest health centre, and work on a family farm or in a cooperative",
        ],
    },
    "Tanzanian": {
        "remedies": [
            "dawa za asili (natural/traditional medicines) prepared from local plants for fever and stomach complaints",
            "a honey-ginger-lemon brew for cough and sore throat",
        ],
        "healer_terms": ["a traditional healer ('mganga wa kienyeji')"],
        "myths": [
            "that malaria can be reliably told apart from a common fever without a test",
            "that a full course of medicine is only needed until symptoms disappear",
        ],
        "nonadherence_reasons": [
            "stopped early once they felt better",
            "found the nearest dispensary out of stock and never returned once the initial batch ran out",
        ],
        "lifestyle_notes": [
            "a ugali-and-vegetable diet, relevant to nutrition/NCD conversations",
            "small-scale farming or fishing work with unpredictable hours",
        ],
    },
    "Somali": {
        "remedies": [
            "malab (honey) taken for cough, sore throat, and general 'strengthening'",
            "camel milk taken as a health tonic, especially for a recovering or unwell family member",
            "ruqyah (Quranic recitation) sought alongside or before formal care for an unexplained illness",
        ],
        "healer_terms": ["a traditional bone-setter", "a religious healer performing ruqyah"],
        "myths": [
            "that an unexplained or severe illness may reflect the evil eye ('il') and needs a spiritual response alongside treatment",
            "that a full antibiotic course can stop once the person feels well again",
        ],
        "nonadherence_reasons": [
            "sought ruqyah first and only came in once that hadn't resolved it",
            "stopped the course once symptoms eased",
        ],
        "lifestyle_notes": [
            "a rice-and-meat diet with camel milk a staple in many households, relevant to nutrition conversations",
            "a pastoralist or trading household with irregular access to a fixed facility",
        ],
    },
    "Zimbabwean": {
        "remedies": [
            "a herbal mixture from a traditional healer ('n'anga') for a persistent or unexplained complaint",
            "a bitter-root decoction taken for stomach complaints",
        ],
        "healer_terms": ["a traditional healer ('n'anga')"],
        "myths": [
            "that a prolonged illness without a clear cause reflects ancestral displeasure or a curse",
            "that HIV medication can be paused once the person feels healthy",
        ],
        "nonadherence_reasons": [
            "saw a n'anga first and was told the herbal mixture and the clinic tablets shouldn't be taken together",
            "couldn't afford transport to the clinic to refill the prescription on time",
        ],
        "lifestyle_notes": [
            "a sadza (maize-meal)-and-relish diet, relevant to nutrition/NCD conversations",
        ],
    },
    "Sudanese": {
        "remedies": [
            "a honey-and-black-seed (habba sawda / Nigella sativa) mixture taken as a general remedy",
            "a herbal tea for stomach and fever complaints",
        ],
        "healer_terms": ["a religious/traditional healer"],
        "myths": [
            "that the evil eye can explain a sudden or unexplained illness in a child",
            "that a course of medicine can stop once the main symptom (fever, pain) has gone",
        ],
        "nonadherence_reasons": [
            "stopped once symptoms eased",
            "had the course interrupted by displacement/distance from a fixed facility",
        ],
        "lifestyle_notes": [
            "a sorghum (kisra)-and-stew diet, relevant to nutrition conversations",
        ],
    },
    "Egyptian": {
        "remedies": [
            "a honey-and-black-seed (habba sawda) mixture, or aniseed/chamomile tea, taken for stomach and cold complaints",
        ],
        "healer_terms": ["a traditional herbalist ('attar')"],
        "myths": [
            "that the evil eye ('ayn') can explain a sudden illness, especially in a child, alongside any clinical cause",
            "that injections work faster and better than the equivalent tablets",
        ],
        "nonadherence_reasons": [
            "stopped once symptoms eased",
            "quietly set the prescribed course aside once a family elder suggested the herbal tea instead",
        ],
        "lifestyle_notes": [
            "a bread-and-legume-heavy diet (koshari, ful), relevant to nutrition/NCD conversations",
        ],
    },
    "DEFAULT": {
        "remedies": [
            "a home-prepared herbal decoction from locally-known plants, taken for fever, stomach upset, or general 'cleansing'",
            "a honey-and-ginger or honey-and-lemon home remedy for cough and sore throat",
        ],
        "healer_terms": ["a traditional/herbal healer", "a religious or spiritual healer"],
        "myths": [
            "that a fever or stomach illness can be reliably told apart from a more serious cause without any test",
            "that a prescribed course of medicine is only needed until the main symptom goes away",
            "that an unexplained or prolonged illness may have a spiritual cause alongside (or instead of) a physical one",
        ],
        "nonadherence_reasons": [
            "stopped the course early once they felt better",
            "switched to a home/traditional remedy partway through on a relative's advice",
            "couldn't afford to complete or refill the course",
        ],
        "lifestyle_notes": [
            "a diet and daily routine shaped by local staples and irregular working hours, relevant to any nutrition/NCD conversation",
        ],
    },
}


def cultural_context_for(nationality: str) -> CulturalContext:
    """Never raises -- unrecognized/blank nationality falls back to DEFAULT,
    which is written to still read as genuine rather than obviously generic."""
    return CULTURAL_CONTEXT_BY_NATIONALITY.get(nationality, CULTURAL_CONTEXT_BY_NATIONALITY["DEFAULT"])


def render_cultural_health_beliefs_hint(nationality: str) -> str:
    """Render a nationality's cultural context as a live-turn prompt hint.

    Used by orchestration to fill `{cultural_health_beliefs_hint}` in
    `prompts.user_agent_prompt.USER_AGENT_TURN_PROMPT` -- gives the patient
    simulator specific, real material to draw on when a belief, remedy, or
    non-adherence reason comes up naturally, instead of inventing a generic
    one. Not every named item is expected to surface in a single session;
    the persona picks what fits their own disposition, religiosity, and
    `sociocultural.traditional_medicine_use`.

    Args:
        nationality: `PatientBiodata.nationality` for the active patient.

    Returns:
        A compact bullet-list string naming remedies, healer terms, myths,
        and non-adherence reasons documented for that nationality.
    """
    context = cultural_context_for(nationality)
    sections = (
        ("Remedies/practices you might reach for or mention", context["remedies"]),
        ("Healers/practitioners you might mean by name", context["healer_terms"]),
        ("Beliefs you might genuinely hold about illness", context["myths"]),
        ("Reasons you might have skipped or altered a prescribed course", context["nonadherence_reasons"]),
        ("Diet/lifestyle details that could color a symptom or NCD conversation", context["lifestyle_notes"]),
    )
    rendered = "\n".join(
        f"- {heading}: {'; '.join(items)}" for heading, items in sections if items
    )
    return rendered


# A named remedy is a word people would say on its own -- "agbo", "muthi", "imiti gakondo" --
# not a description of one ("a boiled bitter-leaf decoction"). Only the first kind can stand
# inside a topic name, so descriptions are filtered out and the topic goes unnamed instead.
_MAX_REMEDY_NAME_WORDS = 3
_LEADING_ARTICLE = re.compile(r"^(?:a|an|the)\s+", re.I)
_HERBAL_GLOSS = re.compile(r"herb|plant|leaf|leaves|root|bark|decoction|bitter|neem|infusion", re.I)


def _remedy_name(remedy: str) -> str:
    """The bare name a remedy entry opens with, or an empty string when it opens with prose."""
    name = _LEADING_ARTICLE.sub("", re.split(r"\s*[(,]", remedy, maxsplit=1)[0].strip())
    return name if name and len(name.split()) <= _MAX_REMEDY_NAME_WORDS else ""


def named_remedy_for(nationality: str) -> str:
    """The herbal remedy this nationality would name, for a topic that has to name one.

    A herbal preparation is preferred over a devotional or procedural practice, so that a topic
    about "a bitter herbal concoction" does not end up naming holy water.

    Args:
        nationality: `PatientBiodata.nationality` for the active patient.

    Returns:
        The remedy's own name, or an empty string when the catalog records only descriptions of
        home preparations for that nationality.
    """
    named = [(remedy, _remedy_name(remedy)) for remedy in cultural_context_for(nationality)["remedies"]]
    herbal = [name for remedy, name in named if name and _HERBAL_GLOSS.search(remedy)]
    return next(iter(herbal), next((name for _, name in named if name), ""))

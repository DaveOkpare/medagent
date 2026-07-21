"""
Procedural generator for AssistantIdentity records (schema/conversations.py)
-- the product/company identity a patient's assistant presents as, assigned
once per patient (see sampling/build_session_seeds.py).

Mirrors sampling/patient.py's approach for names: rather than hand-authoring
1000 bespoke identities one at a time (not a tractable amount of narrative
content the way a patient's clinical history is), this module composes real,
meaningful word roots (health/care/hope/community words drawn from major
African languages plus English/French/Arabic) with a set of naming patterns
and modular description fragments, tracked against a uniqueness set, to
produce a large, genuinely varied, production-scale pool.

Usage:
    python src/sampling/assistant_identity.py [--n 1000] [--seed N]
    -> writes data/assistant_identities.json
"""

import argparse
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Set

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

DEFAULT_SEED = 20260721
DEFAULT_N = 1000

# ==========================================================================
# WORD BANKS
#
# Root words are real words (not invented syllables) drawn from languages
# with high relevance to the dataset's Africa-first patient population, plus
# English/French/Arabic for international/francophone/Sahel-region variety.
# Mixing languages across the pool (rather than one language per identity)
# is deliberate -- real African health-tech branding routinely does this
# (an English-named product with a Swahili or Yoruba tagline, and vice versa).
# ==========================================================================

_ROOT_WORDS: List[str] = [
    # Swahili
    "Afya", "Uzima", "Amani", "Tumaini", "Nuru", "Jamii", "Salama", "Kesho",
    "Bora", "Karibu", "Nia", "Zuri", "Wema", "Upendo", "Msaada", "Elimu",
    "Furaha", "Baraka", "Neema", "Imara", "Dawa", "Moyo", "Uponyaji",
    # Yoruba
    "Alafia", "Ilera", "Ayo", "Ireti", "Imo", "Eto", "Ife", "Ogbon", "Alaafia",
    # Hausa
    "Lafiya", "Alheri", "Sauki", "Kulawa", "Kwarai", "Bege",
    # Igbo
    "Ndu", "Ike", "Obi", "Nchekwa", "Enyi", "Chi",
    # Zulu / Nguni
    "Impilo", "Sizani", "Themba", "Ubuntu", "Injabulo",
    # Amharic / Horn of Africa
    "Tena", "Selam", "Fikir", "Ase",
    # French / Francophone Africa
    "Sante", "Soins", "Espoir", "Lumiere", "Vie", "Avenir",
    # Arabic-origin (Sahel / North / East Africa)
    "Sihha", "Salaam", "Noor", "Amal", "Baraka", "Rahma",
    # English / international
    "Vital", "Vita", "Pulse", "Wellness", "Well", "Heal", "Guardian",
    "Beacon", "Compass", "Bridge", "Circle", "Ground", "Shield", "Trust",
    "Cura", "Mercy", "Hope", "Sage", "Clarity", "Anchor", "Haven", "Nova",
    "Thrive", "Renew", "Origin", "Steady", "Kindred", "Nurture", "Uplift",
]

# Attached to a root to build assistant_name/company_name -- deliberately
# reused across many roots (the combinatorial product, not the raw list
# length, is what supplies the 1000-scale uniqueness headroom).
_NAME_SUFFIXES: List[str] = [
    "AI", "Health", "Care", "MD", "Doc", "Plus", "Connect", "Link", "Now",
    "Hub", "Direct", "Line", "Assist", "Guide", "247", "Nexus", "Point",
    "Path", "Wave", "Reach", "Circle", "Bridge", "Companion", "Watch",
    "Go", "One", "Pro", "Team", "Zone", "Spot", "Base", "Post", "Alert",
]

_COMPANY_SUFFIXES: List[str] = [
    "Health Technologies", "Digital Health", "Health Solutions", "Medtech",
    "Health Group", "Innovations", "Health Labs", "Health Systems",
    "Health Networks", "Africa Health", "Health Africa", "Care Systems",
    "Health Partners", "Wellness Technologies",
]

_ASSISTANT_NAME_PATTERNS = [
    "{root}",                       # Afya
    "Dr. {root}",                   # Dr. Afya
    "{root}{suffix}",               # AfyaCare
    "{root} {suffix}",              # Afya Connect
    "{suffix}{root}",               # CareAfya-style
    "{root}{root2}",                # AfyaTumaini (two-root compound -- large combinatorial headroom)
    "{root} {root2}",               # Afya Tumaini
]

_PRIMARY_MARKETS: List[str] = [
    "Pan-African", "Nigeria and West Africa", "East African Community (Kenya, Uganda, Tanzania, Rwanda)",
    "Southern African Development Community", "Francophone West & Central Africa",
    "Horn of Africa", "North Africa and the Sahel", "Ghana and the West African coast",
    "Kenya", "Nigeria", "South Africa", "Ethiopia and the Horn of Africa",
    "Global South, Africa-first", "Cross-border East & Central Africa corridor",
    "Uganda and the Great Lakes region", "Lusophone Africa",
]

_FOCUS_AREAS: List[str] = [
    "General primary health care self-triage", "Maternal & child health",
    "Chronic disease (NCD) management", "Rural/last-mile telehealth access",
    "Infectious disease & outbreak response", "Adolescent & sexual health",
    "Mental health & psychosocial support", "Elderly/geriatric care",
    "Occupational health for informal-sector workers", "Refugee & displaced-population health",
    "Community health worker support tool", "Insurance-linked care navigation",
    "Pharmacy & medication management", "Women's health",
]

_TONES = [
    "Warm and reassuring", "Clinical and precise", "Friendly and conversational",
    "Formal and authoritative", "Youth-oriented and casual",
]

_FOUNDING_TYPES = [
    "Government/Ministry of Health partnership", "Local health-tech startup",
    "International NGO-backed initiative", "Private telecom-partnered service",
    "Academic/research hospital spinout",
]

# Modular mission-description fragments, keyed by founding_type so the
# opening clause matches the institutional framing; recombined with a
# market/focus closing clause for real sentence-level variety without
# hand-authoring 1000 bespoke paragraphs.
_MISSION_OPENERS: Dict[str, List[str]] = {
    "Government/Ministry of Health partnership": [
        "{company} was launched in partnership with the national Ministry of Health to extend primary-care guidance beyond clinic walls.",
        "{company} operates under a public-health partnership mandate, built to reach citizens wherever they live.",
        "{company} began as a Ministry of Health digital-health pilot before scaling nationwide.",
    ],
    "Local health-tech startup": [
        "{company} is a locally founded health-tech company built by a small team who saw how far people traveled just to ask a simple health question.",
        "{company} started as a scrappy local startup determined to put trustworthy health guidance in every pocket.",
        "{company} was founded by local clinicians and engineers frustrated by how hard basic health information was to get.",
    ],
    "International NGO-backed initiative": [
        "{company} is backed by an international health NGO working to close the primary-care access gap.",
        "{company} grew out of an NGO field program that found chat-based triage reached patients formal clinics couldn't.",
        "{company} is run as a nonprofit initiative, reinvesting every subscription into expanding free-tier access.",
    ],
    "Private telecom-partnered service": [
        "{company} is offered in partnership with a leading regional telecom, bundled directly into everyday mobile plans.",
        "{company} rides on telecom infrastructure already reaching millions, turning airtime access into health access.",
        "{company} was built with a telecom partner specifically to work reliably on low-bandwidth connections.",
    ],
    "Academic/research hospital spinout": [
        "{company} is a spinout from a teaching hospital's digital health research unit.",
        "{company} began as a university hospital research project before being spun out as an independent service.",
        "{company} is grounded in ongoing clinical research from its founding academic medical center.",
    ],
}

_MISSION_CLOSERS = [
    "Today it serves patients across {market}, with a particular focus on {focus_lower}.",
    "It now focuses squarely on {focus_lower} for patients across {market}.",
    "Its current mission centers on {focus_lower}, serving communities throughout {market}.",
    "The team's ongoing priority is {focus_lower} for the people of {market}.",
]

_TAGLINE_TEMPLATES = [
    "Your health companion, wherever you are.",
    "Real answers, right when you need them.",
    "Care that meets you where you are.",
    "Trusted guidance, one message away.",
    "Because good health advice shouldn't require a long journey.",
    "Health guidance you can actually understand.",
    "Your first stop before the clinic queue.",
    "Health support that speaks your language.",
    "Never too far from good advice.",
    "Bridging the gap between symptom and specialist.",
    "Health answers, without the wait.",
    "Because every question deserves a safe answer.",
]


def _build_assistant_name(root: str, rng: random.Random) -> str:
    pattern = rng.choice(_ASSISTANT_NAME_PATTERNS)
    suffix = rng.choice(_NAME_SUFFIXES)
    root2 = rng.choice([r for r in _ROOT_WORDS if r != root]) if "{root2}" in pattern else ""
    return pattern.format(root=root, suffix=suffix, root2=root2)


def _build_company_name(root: str, rng: random.Random) -> str:
    return f"{root} {rng.choice(_COMPANY_SUFFIXES)}"


def _build_mission_description(company_name: str, founding_type: str, primary_market: str,
                                focus_area: str, rng: random.Random) -> str:
    opener = rng.choice(_MISSION_OPENERS[founding_type]).format(company=company_name)
    closer = rng.choice(_MISSION_CLOSERS).format(market=primary_market, focus_lower=focus_area[0].lower() + focus_area[1:])
    return f"{opener} {closer}"


def generate_assistant_identities(n: int, rng: random.Random) -> List[Dict[str, Any]]:
    """Generates n identities with verified-unique assistant_name AND company_name."""
    identities: List[Dict[str, Any]] = []
    used_assistant_names: Set[str] = set()
    used_company_names: Set[str] = set()

    attempts = 0
    max_attempts = n * 50
    while len(identities) < n and attempts < max_attempts:
        attempts += 1
        root = rng.choice(_ROOT_WORDS)
        assistant_name = _build_assistant_name(root, rng)
        company_root = rng.choice(_ROOT_WORDS)  # allowed to differ from assistant_name's root (real brands often do)
        company_name = _build_company_name(company_root, rng)

        if assistant_name in used_assistant_names or company_name in used_company_names:
            continue

        founding_type = rng.choice(_FOUNDING_TYPES)
        primary_market = rng.choice(_PRIMARY_MARKETS)
        focus_area = rng.choice(_FOCUS_AREAS)
        tone = rng.choice(_TONES)

        identity = {
            "identity_id": f"AID-{len(identities) + 1:04d}",
            "assistant_name": assistant_name,
            "company_name": company_name,
            "tagline": rng.choice(_TAGLINE_TEMPLATES),
            "mission_description": _build_mission_description(company_name, founding_type, primary_market, focus_area, rng),
            "tone": tone,
            "primary_market": primary_market,
            "focus_area": focus_area,
            "founding_type": founding_type,
        }
        identities.append(identity)
        used_assistant_names.add(assistant_name)
        used_company_names.add(company_name)

    if len(identities) < n:
        raise RuntimeError(
            f"Only generated {len(identities)}/{n} unique identities after {max_attempts} attempts -- "
            f"widen _ROOT_WORDS/_NAME_SUFFIXES/_COMPANY_SUFFIXES for more combinatorial headroom."
        )
    return identities


def main(n: int = DEFAULT_N, seed: int = DEFAULT_SEED) -> None:
    from data.assistant_identities_store import save_assistant_identities
    from schema.conversations import AssistantIdentity

    rng = random.Random(seed)
    identities = generate_assistant_identities(n, rng)

    # validate every record against the real schema before writing anything
    for record in identities:
        AssistantIdentity.model_validate(record)

    save_assistant_identities(identities)

    assistant_names = {r["assistant_name"] for r in identities}
    company_names = {r["company_name"] for r in identities}
    print(f"Generated {len(identities)} identities (seed={seed}).")
    print(f"Unique assistant_name: {len(assistant_names)}/{len(identities)}")
    print(f"Unique company_name:   {len(company_names)}/{len(identities)}")
    print(f"Written to src/data/assistant_identities.json")

    from collections import Counter
    print("\n=== tone distribution ===")
    for k, v in Counter(r["tone"] for r in identities).most_common():
        print(f"  {v:>4} ({100*v/n:4.1f}%)  {k}")
    print("\n=== founding_type distribution ===")
    for k, v in Counter(r["founding_type"] for r in identities).most_common():
        print(f"  {v:>4} ({100*v/n:4.1f}%)  {k}")
    print("\n=== sample record ===")
    import json
    print(json.dumps(identities[0], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=DEFAULT_N)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    main(n=args.n, seed=args.seed)

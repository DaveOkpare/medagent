"""Let a photo of sun-exposed skin show the skin its patient has.

The finding for an "albinism-related skin care" photo reads "uniformly pale skin throughout the frame with an
area of redness ... The reddened skin is pink and rough ..., scattered freckling ... skin that is pale but
smoother". It is the finding of a patient with albinism, and PT000459 has one. Four others were offered the
same photo with no albinism on their lists and skin that is not pale: a seven-year-old Togolese boy (PT000026
S-011), an 18-year-old Sierra Leonean (PT000077 S-011), a 30-year-old Somali woman (PT000087 S-011) and a
43-year-old Egyptian man (PT000068 S-013). The segment is a question about sun care, and an assistant
that analyses the photo is told it shows a pale, freckling, reddened skin.

The pass rewrites those four findings for the skin the patient has: dark brown for the Togolese, Sierra Leonean
and Somali patients and brown for the Egyptian one, where sun-exposed damage shows as darkening, an ashen,
rough surface and fine flaking rather than redness, pallor and freckles. The view and the quality of the
photograph, the extent, the severity word and the closing negatives are the template's and stay. The flat
mirror under `data/media_findings/` is rewritten from the JSON, which is its source. A second run changes
nothing, and the albinism patient's finding is left as it is.

Usage:
    python src/sampling/let_a_photo_show_the_skin_its_patient_has.py [--dry-run]
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from data.corpus_files import read, write
from sampling.backfill_media_findings import write_flat_files

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MEDIA_FILE = "media_findings.json"
# The photo to rewrite, by record number and file name, and the skin its patient has.
THE_SKIN_A_PHOTO_SHOWS: Dict[Tuple[str, str], str] = {
    ("PT000026", "PT000026_S_011_SEG_01.jpg"): "dark brown",
    ("PT000077", "PT000077_S_011_SEG_01.jpg"): "dark brown",
    ("PT000087", "PT000087_S_011_SEG_01.jpg"): "dark brown",
    ("PT000068", "PT000068_S_013_SEG_01.jpg"): "brown",
}


def finding_for_skin(finding: str, skin: str) -> str:
    """A sun-damage finding written for pale skin, written for the given skin.

    Args:
        finding: The finding as the template wrote it.
        skin: The skin tone to name, such as `dark brown`.

    Returns:
        The finding with its pallor, redness and freckling replaced; unchanged where it names none.
    """
    for was, now in (("uniformly pale skin", f"uniformly {skin} skin"),
                     (" area of redness on ", " darkened area on "),
                     ("The reddened skin is pink and rough", "The darkened skin is ashen and rough"),
                     ("scattered freckling", "scattered fine flaking"),
                     ("skin that is pale but smoother", f"skin that is {skin} but smoother")):
        finding = finding.replace(was, now)
    return finding


def photos_settled(media: Dict[str, List[Dict[str, Any]]]) -> Dict[str, List[Dict[str, Any]]]:
    """Rewrite the findings the roster names, in place.

    Args:
        media: The photos by record number, corrected in place.

    Returns:
        The photos that changed, by record number.
    """
    changed: Dict[str, List[Dict[str, Any]]] = {}
    for (mrn, filename), skin in THE_SKIN_A_PHOTO_SHOWS.items():
        photo = next(one for one in media[mrn] if one["filename"] == filename)
        settled = finding_for_skin(photo["image_analysis"], skin)
        if settled != photo["image_analysis"]:
            photo["image_analysis"] = settled
            changed.setdefault(mrn, []).append(photo)
    return changed


def settle(dry_run: bool) -> int:
    """Settle the four photos and their flat mirror.

    Args:
        dry_run: Report without writing.

    Returns:
        How many photos were rewritten.
    """
    media = read(DATA_DIR / MEDIA_FILE)
    changed = photos_settled(media)
    if changed and not dry_run:
        write(DATA_DIR / MEDIA_FILE, media)
        write_flat_files(changed)
    return sum(len(photos) for photos in changed.values())


def main() -> None:
    """Let every photo of sun-exposed skin show its patient's skin."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({"photos": settle(arguments.dry_run)}))


if __name__ == "__main__":
    main()

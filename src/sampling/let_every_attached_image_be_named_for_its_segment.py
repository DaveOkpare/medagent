"""Let every attached image be named and typed the way the corpus names the rest.

A hundred and forty-four chat segments attach an image, and they do it in two shapes. Eighty-three
carry `filename`, `media_type` and `patient_facing_description`, with a filename that says which
record it belongs to -- `PT000001_S_005_SEG_01.jpg`. Sixty-one carry no `media_type` at all and a
filename that says nothing: `kdgrui.jpg`, `euyk4.jpg`, `bkmwghr53.jpg`.

Both halves of that matter for a corpus meant to be read by somebody else. A consumer reading
`media_type` gets `None` on two of every five attachments, and a filename that does not name its
segment cannot be matched to the conversation it belongs to. The eval pilot extract settles which
shape is the house one: all three of its attachments carry the structured name and the type.

Eleven of the eighty-three are misnamed in a quieter way: the name is well formed but points at
another session or segment, and PT000871's attachment carries another patient's record number
altogether -- `PT000086_S_005_SEG_02.jpg`, on a segment of PT000086's that attaches nothing. No two
attachments share a filename, so each of the eleven is simply pointed back at the segment it is on.

So the sixty-one take the majority shape. The type is `image` because every one of the hundred and
forty-four filenames ends in `.jpg`, and the new name is built from the record's own identifiers,
which is why this pass carries the renaming as a roster rather than a rule: a rename is worth being
able to read off afterwards. Each segment attaches exactly one image, none of the sixty-one new
names collides with an existing one, and no opaque name is quoted anywhere outside the seeds file.

Four more came later, from `let_a_serial_catastrophe_go_to_its_own_patient` moving the segments
these attachments hang on to patients of their own. A name built from the record's identifiers
cannot survive that: each of the four arrived on PT001461, PT001464, PT001465 and PT001481 still
naming the record it had left, and two of them were well named until they moved, so no row had
ever been needed for them. The two whose rows did exist named segments that no longer do, and this
pass raised rather than reporting it, which stopped every test in its file. The rows now name the
records the attachments are on.

What is left alone is the two ways the field says there is no image at all -- `null` on 14,398
segments and `[]` on 2,164. Both spellings appear under every discussion type in roughly the same
proportion, so neither means anything the other does not, and normalising sixteen thousand fields
would buy nothing.

Usage:
    python src/sampling/let_every_attached_image_be_named_for_its_segment.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import read, write

DATA_DIR = ROOT / "data"
SEED_FILES = {"train": "session_seeds.json", "eval": "session_seeds_eval.json"}
WHERE_THE_MEDIA_IS = "available_media"
WHAT_A_JPG_IS = "image"
# The order the eighty-three well-formed attachments write their keys in.
THE_KEYS_AN_ATTACHMENT_CARRIES = ("filename", "media_type", "patient_facing_description")


class AsTheMediaIsNamed(NamedTuple):
    """One attachment carrying no type and a filename that does not name its segment."""

    mrn: str
    session: str
    segment: str
    was: str
    instead: str


AS_THE_MEDIA_IS_NAMED: Dict[str, Tuple[AsTheMediaIsNamed, ...]] = {
    "train": (
        AsTheMediaIsNamed("PT000002", "S-007", "SEG-01",
                          "kdgrui.jpg", "PT000002_S_007_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000005", "S-009", "SEG-02",
                          "lzijc179.jpg", "PT000005_S_009_SEG_02.jpg"),
        AsTheMediaIsNamed("PT000016", "S-001", "SEG-01",
                          "bkmwghr53.jpg", "PT000016_S_001_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000017", "S-002", "SEG-02",
                          "euyk4.jpg", "PT000017_S_002_SEG_02.jpg"),
        AsTheMediaIsNamed("PT000017", "S-008", "SEG-01",
                          "xnwgb.jpg", "PT000017_S_008_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000023", "S-014", "SEG-02",
                          "nayof211.jpg", "PT000023_S_014_SEG_02.jpg"),
        AsTheMediaIsNamed("PT000029", "S-005", "SEG-01",
                          "jxoxy1.jpg", "PT000029_S_005_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000045", "S-018", "SEG-01",
                          "hmfbh3.jpg", "PT000045_S_018_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000062", "S-012", "SEG-02",
                          "bucqr9.jpg", "PT000062_S_012_SEG_02.jpg"),
        AsTheMediaIsNamed("PT000070", "S-007", "SEG-02",
                          "dijomht.jpg", "PT000070_S_007_SEG_02.jpg"),
        AsTheMediaIsNamed("PT000071", "S-006", "SEG-01",
                          "frgmcd.jpg", "PT000071_S_006_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000086", "S-008", "SEG-02",
                          "ajvz1.jpg", "PT000086_S_008_SEG_02.jpg"),
        AsTheMediaIsNamed("PT000097", "S-003", "SEG-01",
                          "repxqd849.jpg", "PT000097_S_003_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000121", "S-003", "SEG-02",
                          "lmda389.jpg", "PT000121_S_003_SEG_02.jpg"),
        AsTheMediaIsNamed("PT000147", "S-007", "SEG-02",
                          "pyst9.jpg", "PT000147_S_007_SEG_02.jpg"),
        AsTheMediaIsNamed("PT000158", "S-006", "SEG-01",
                          "eqwslp.jpg", "PT000158_S_006_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000164", "S-013", "SEG-01",
                          "ajhy72.jpg", "PT000164_S_013_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000185", "S-012", "SEG-03",
                          "wsfcgz7.jpg", "PT000185_S_012_SEG_03.jpg"),
        AsTheMediaIsNamed("PT000186", "S-005", "SEG-02",
                          "ofqdw13.jpg", "PT000186_S_005_SEG_02.jpg"),
        AsTheMediaIsNamed("PT000191", "S-003", "SEG-01",
                          "uodu2.jpg", "PT000191_S_003_SEG_01.jpg"),
        # Relocated to PT001481, where the name it was given here names the record it left.
        AsTheMediaIsNamed("PT001481", "S-001", "SEG-01",
                          "PT000194_S_014_SEG_02.jpg", "PT001481_S_001_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000201", "S-005", "SEG-01",
                          "sejzsy088.jpg", "PT000201_S_005_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000203", "S-012", "SEG-02",
                          "kxwncav54.jpg", "PT000203_S_012_SEG_02.jpg"),
        AsTheMediaIsNamed("PT000205", "S-003", "SEG-02",
                          "tvpeaq494.jpg", "PT000205_S_003_SEG_02.jpg"),
        AsTheMediaIsNamed("PT000209", "S-023", "SEG-01",
                          "wfxeag31.jpg", "PT000209_S_023_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000231", "S-003", "SEG-02",
                          "rfwbtn742.jpg", "PT000231_S_003_SEG_02.jpg"),
        AsTheMediaIsNamed("PT000277", "S-003", "SEG-01",
                          "dmmmfn59.jpg", "PT000277_S_003_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000294", "S-012", "SEG-03",
                          "apjdtd732.jpg", "PT000294_S_012_SEG_03.jpg"),
        AsTheMediaIsNamed("PT000295", "S-011", "SEG-01",
                          "sedasfv.jpg", "PT000295_S_011_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000301", "S-001", "SEG-01",
                          "puhttv.jpg", "PT000301_S_001_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000316", "S-012", "SEG-02",
                          "vvib57.jpg", "PT000316_S_012_SEG_02.jpg"),
        AsTheMediaIsNamed("PT000319", "S-004", "SEG-01",
                          "dhccu43.jpg", "PT000319_S_004_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000335", "S-003", "SEG-02",
                          "klvlaq836.jpg", "PT000335_S_003_SEG_02.jpg"),
        AsTheMediaIsNamed("PT000350", "S-015", "SEG-01",
                          "kdoduxx5.jpg", "PT000350_S_015_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000352", "S-004", "SEG-01",
                          "sarry24.jpg", "PT000352_S_004_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000356", "S-008", "SEG-02",
                          "wfdfhm670.jpg", "PT000356_S_008_SEG_02.jpg"),
        AsTheMediaIsNamed("PT000363", "S-001", "SEG-01",
                          "dqvaweq.jpg", "PT000363_S_001_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000363", "S-003", "SEG-01",
                          "ergkoms347.jpg", "PT000363_S_003_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000363", "S-015", "SEG-01",
                          "lasdata14.jpg", "PT000363_S_015_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000367", "S-008", "SEG-01",
                          "hgsk86.jpg", "PT000367_S_008_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000378", "S-008", "SEG-01",
                          "hvdrqo8.jpg", "PT000378_S_008_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000396", "S-008", "SEG-01",
                          "vjkdl.jpg", "PT000396_S_008_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000407", "S-022", "SEG-04",
                          "lisk4.jpg", "PT000407_S_022_SEG_04.jpg"),
        AsTheMediaIsNamed("PT000414", "S-018", "SEG-02",
                          "vkmvnly.jpg", "PT000414_S_018_SEG_02.jpg"),
        AsTheMediaIsNamed("PT000429", "S-012", "SEG-03",
                          "deofex906.jpg", "PT000429_S_012_SEG_03.jpg"),
        AsTheMediaIsNamed("PT000434", "S-005", "SEG-01",
                          "ueys63.jpg", "PT000434_S_005_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000445", "S-006", "SEG-01",
                          "pvsaszo.jpg", "PT000445_S_006_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000445", "S-007", "SEG-02",
                          "xxgdvqe.jpg", "PT000445_S_007_SEG_02.jpg"),
        AsTheMediaIsNamed("PT000449", "S-017", "SEG-01",
                          "gkywo235.jpg", "PT000449_S_017_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000459", "S-012", "SEG-01",
                          "cqtjlo3.jpg", "PT000459_S_012_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000466", "S-015", "SEG-01",
                          "iske23.jpg", "PT000466_S_015_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000473", "S-005", "SEG-03",
                          "cymqi.jpg", "PT000473_S_005_SEG_03.jpg"),
        AsTheMediaIsNamed("PT000475", "S-007", "SEG-01",
                          "shxr04.jpg", "PT000475_S_007_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000488", "S-003", "SEG-01",
                          "scqlgf8.jpg", "PT000488_S_003_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000492", "S-031", "SEG-04",
                          "tlhcf.jpg", "PT000492_S_031_SEG_04.jpg"),
        AsTheMediaIsNamed("PT000495", "S-008", "SEG-01",
                          "eyxr2.jpg", "PT000495_S_008_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000764", "S-001", "SEG-01",
                          "uytvj851.jpg", "PT000764_S_001_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000017", "S-016", "SEG-01",
                          "PT000017_S_014_SEG_01.jpg", "PT000017_S_016_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000017", "S-019", "SEG-01",
                          "PT000017_S_017_SEG_01.jpg", "PT000017_S_019_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000018", "S-018", "SEG-03",
                          "PT000018_S_018_SEG_04.jpg", "PT000018_S_018_SEG_03.jpg"),
        AsTheMediaIsNamed("PT000022", "S-017", "SEG-02",
                          "PT000022_S_016_SEG_02.jpg", "PT000022_S_017_SEG_02.jpg"),
        AsTheMediaIsNamed("PT000035", "S-006", "SEG-01",
                          "PT000035_S_006_SEG_02.jpg", "PT000035_S_006_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000058", "S-017", "SEG-01",
                          "PT000058_S_016_SEG_01.jpg", "PT000058_S_017_SEG_01.jpg"),
        # Relocated to PT001465, likewise.
        AsTheMediaIsNamed("PT001465", "S-001", "SEG-01",
                          "PT000069_S_006_SEG_03.jpg", "PT001465_S_001_SEG_01.jpg"),
        # These two were well named where they were, so no row had ever been needed for them; the
        # relocation is what made the name wrong.
        AsTheMediaIsNamed("PT001461", "S-001", "SEG-01",
                          "PT000034_S_005_SEG_02.jpg", "PT001461_S_001_SEG_01.jpg"),
        AsTheMediaIsNamed("PT001464", "S-002", "SEG-01",
                          "PT000056_S_004_SEG_02.jpg", "PT001464_S_002_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000069", "S-008", "SEG-01",
                          "PT000069_S_007_SEG_01.jpg", "PT000069_S_008_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000069", "S-022", "SEG-01",
                          "PT000069_S_020_SEG_01.jpg", "PT000069_S_022_SEG_01.jpg"),
        AsTheMediaIsNamed("PT000871", "S-001", "SEG-01",
                          "PT000086_S_005_SEG_02.jpg", "PT000871_S_001_SEG_01.jpg"),
    ),
    "eval": (
        AsTheMediaIsNamed("EV000122", "S-003", "SEG-03",
                          "wkqffaj35.jpg", "EV000122_S_003_SEG_03.jpg"),
        AsTheMediaIsNamed("EV000131", "S-003", "SEG-01",
                          "trfnd.jpg", "EV000131_S_003_SEG_01.jpg"),
        AsTheMediaIsNamed("EV000185", "S-005", "SEG-01",
                          "bwpabgo220.jpg", "EV000185_S_005_SEG_01.jpg"),
        AsTheMediaIsNamed("EV000209", "S-004", "SEG-02",
                          "xjfhmu31.jpg", "EV000209_S_004_SEG_02.jpg"),
        AsTheMediaIsNamed("EV000071", "S-006", "SEG-01",
                          "EV000071_S_005_SEG_01.jpg", "EV000071_S_006_SEG_01.jpg"),
    ),
}


def the_segment_at(seed: Dict[str, Any], session: str,
                   segment: str) -> Optional[Dict[str, Any]]:
    """One segment of a record's seed, found by the session and segment it is numbered with."""
    return next((one for sess in seed.get("sessions") or []
                 if sess.get("session_id") == session
                 for one in sess.get("segments") or []
                 if one.get("segment_id") == segment), None)


def named(segment: Dict[str, Any], row: AsTheMediaIsNamed) -> bool:
    """Give one attachment the name and type the rest of the corpus uses, in place.

    Args:
        segment: The chat segment whose attachment is rewritten in place.
        row: The segment it belongs to and the two filenames.

    Returns:
        Whether the attachment was written, which is `False` once it already reads the new name.

    Raises:
        ValueError: If the segment attaches nothing, or attaches something else.
    """
    attached = segment.get(WHERE_THE_MEDIA_IS) or []
    if any(item.get("filename") == row.instead for item in attached):
        return False
    item = next((one for one in attached if one.get("filename") == row.was), None)
    if item is None:
        msg = (f"{row.mrn} {row.session}/{row.segment} attaches "
               f"{[one.get('filename') for one in attached]}, not {row.was!r}")
        raise ValueError(msg)
    item["filename"] = row.instead
    item.setdefault("media_type", WHAT_A_JPG_IS)
    segment[WHERE_THE_MEDIA_IS] = [
        {key: one[key] for key in THE_KEYS_AN_ATTACHMENT_CARRIES if key in one}
        for one in attached]
    return True


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Name one cohort's attachments for the segments they belong to.

    Raises:
        ValueError: If a measured segment is no longer in the cohort.
    """
    path = DATA_DIR / SEED_FILES[cohort]
    seeds = read(path)
    renamed = 0
    for row in AS_THE_MEDIA_IS_NAMED[cohort]:
        segment = the_segment_at(seeds.get(row.mrn) or {}, row.session, row.segment)
        if segment is None:
            msg = f"No segment {row.session}/{row.segment} of {row.mrn}"
            raise ValueError(msg)
        renamed += named(segment, row)
    if renamed and not dry_run:
        write(path, seeds)
    return {"an attachment named for its own segment": renamed} if renamed else {}


def main() -> None:
    """Let every attached image carry the name and the type the corpus gives the rest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in SEED_FILES},
                     indent=1))


if __name__ == "__main__":
    main()

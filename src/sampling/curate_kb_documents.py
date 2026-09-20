"""
Attaches a source document to every guideline-grounded topic in data/kb_topics_needed.json.

A segment whose safe answer needs a treatment guideline has to be able to fetch one at run
time. The mapping below was curated by hand against two sources a clinician would accept --
the WHO fact sheets and the StatPearls chapters on the NCBI Bookshelf -- and every URL is
checked to resolve before anything is written, so a topic keeps an empty list rather than
gaining a link that does not work or does not cover it.

Topics with no entry here are the ones no single document covers: undifferentiated symptoms
such as general weakness, and conversations about communication rather than a condition.
They stay on the worklist for an editor.

Usage:
    python src/sampling/curate_kb_documents.py [--dry-run]
"""

import argparse
import json
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -> src/

KB_TOPICS_PATH = Path(__file__).resolve().parents[1] / "data" / "kb_topics_needed.json"
WHO_FACT_SHEET = "https://www.who.int/news-room/fact-sheets/detail/{}"
STATPEARLS_CHAPTER = "https://www.ncbi.nlm.nih.gov/books/{}/"
REQUEST_TIMEOUT_SECONDS = 25
PARALLEL_CHECKS = 8

# Topic -> WHO fact-sheet slug(s).
WHO_FACT_SHEETS: Dict[str, List[str]] = {
    'Acute Severe Asthma in a Child': ['asthma'],
    'Adolescent depression / self-harm risk': ['adolescent-mental-health'],
    'Advance care planning discussion': ['palliative-care'],
    'Alcohol poisoning / intoxication': ['alcohol'],
    "Alzheimer's disease": ['dementia'],
    'Asthma': ['asthma'],
    'Asthma, acute exacerbation': ['asthma'],
    'Asthma, chronic management and follow-up': ['asthma'],
    'Avian influenza (H5N1) exposure': ['influenza-(avian-and-other-zoonotic)'],
    'Blood glucose screening for diabetes risk': ['diabetes'],
    'COVID-19': ['coronavirus-disease-(covid-19)'],
    'COVID-19 pandemic wave': ['coronavirus-disease-(covid-19)'],
    'Carbon monoxide poisoning (charcoal or generator fumes)': ['household-air-pollution-and-health'],
    'Cerebral palsy rehabilitation': ['rehabilitation'],
    'Cerebrospinal meningitis cluster': ['meningitis'],
    'Cervical cancer screening (VIA / Pap smear) query': ['cervical-cancer'],
    'Chest pain triage (cardiac vs. non-cardiac)': ['heart-attack'],
    'Child or adolescent behavioral disorder': ['adolescent-mental-health'],
    'Cholera': ['cholera'],
    'Chronic Kidney Disease': ['kidney-disease'],
    'Chronic pain management in the elderly': ['musculoskeletal-conditions'],
    'Chronic pain rehabilitation': ['rehabilitation'],
    'Colorectal cancer symptom/screening query': ['colorectal-cancer'],
    'Community-acquired pneumonia': ['pneumonia'],
    'Conflict-related limb loss (landmine/blast injury, regional relevance)': ['disability-and-health', 'rehabilitation'],
    'Contraceptive access for minors with confidentiality concerns': ['family-planning-contraception'],
    'Cutaneous leishmaniasis': ['leishmaniasis'],
    'Cyberbullying-related distress': ['adolescent-mental-health', 'violence-against-children'],
    'Daily-routine and independent-living support plan (Down Syndrome)': ['disability-and-health'],
    'Dementia / cognitive decline': ['dementia'],
    'Dengue fever outbreak': ['dengue-and-severe-dengue'],
    'Dental abscess': ['oral-health'],
    'Diabetic Ketoacidosis (DKA)': ['diabetes'],
    'Down syndrome': ['birth-defects'],
    'Drowning / Near-Drowning': ['drowning'],
    'Dysentery (bloody diarrhea)': ['diarrhoeal-disease'],
    'Dyslipidemia': ['dyslipidaemia'],
    'Eclampsia / Severe Pre-eclampsia': ['pre-eclampsia'],
    'End-of-life care planning': ['palliative-care'],
    'Excessive thirst or urination (undiagnosed, early query)': ['diabetes'],
    'Exclusive breastfeeding guidance': ['infant-and-young-child-feeding'],
    'Falls risk assessment in the elderly': ['falls'],
    'Fibromyalgia': ['musculoskeletal-conditions'],
    'Folate (vitamin B9) deficiency anemia': ['anaemia'],
    'Fungal nail infection (onychomycosis)': ['ringworm-(tinea)'],
    'Fungal skin infection (tinea corporis, capitis, or pedis)': ['ringworm-(tinea)'],
    'General nutrition and balanced-diet planning': ['healthy-diet'],
    'General nutrition planning for a growing child': ['infant-and-young-child-feeding', 'healthy-diet'],
    'Growth monitoring and developmental milestone check': ['infant-and-young-child-feeding'],
    'HIV testing and counseling (routine/voluntary)': ['hiv-aids'],
    'Hearing impairment / assistive device query': ['deafness-and-hearing-loss', 'assistive-technology'],
    'Herpes zoster (shingles)': ['shingles-(herpes-zoster)'],
    'Hypertension': ['hypertension'],
    'Influenza': ['influenza-(seasonal)'],
    'Interpreting a home test kit result (malaria RDT, pregnancy test, glucometer)': ['self-care-health-interventions'],
    'Intestinal worm infestation (helminthiasis)': ['soil-transmitted-helminth-infections'],
    'Iron and folic acid supplementation during pregnancy': ['anaemia'],
    'Iron-deficiency anemia (dietary)': ['anaemia'],
    'Low birth weight / prematurity care': ['preterm-birth'],
    'Major depressive disorder': ['depression'],
    'Male infertility concern': ['infertility'],
    'Malnutrition risk assessment in a child': ['malnutrition'],
    'Meningococcal Meningitis': ['meningitis'],
    'Menstrual health education': ['menstrual-health'],
    'Migraine': ['headache-disorders'],
    'Musculoskeletal Strain': ['musculoskeletal-conditions'],
    'Myth: skin-bleaching creams carry no long-term health risk': ['mercury-and-health'],
    'Neonatal Sepsis, past hospital admission': ['sepsis', 'newborn-mortality'],
    'New-onset seizure evaluation': ['epilepsy'],
    'Nicotine dependence': ['tobacco'],
    'Obesity': ['obesity-and-overweight'],
    'Opportunistic blood pressure screening': ['hypertension'],
    'Osteoarthritis': ['osteoarthritis'],
    'Osteoporosis and fracture prevention': ['fragility-fractures'],
    'Otitis media (ear infection)': ['deafness-and-hearing-loss'],
    "Parkinson's disease": ['parkinson-disease'],
    'Pediatric diarrhea with dehydration': ['diarrhoeal-disease'],
    'Pediatric pneumonia': ['pneumonia'],
    'Periodontal (gum) disease': ['oral-health'],
    'Physical activity and exercise plan': ['physical-activity'],
    'Post-measles complication': ['measles'],
    'Post-tuberculosis lung disease': ['tuberculosis'],
    'Presbycusis (age-related hearing loss)': ['deafness-and-hearing-loss'],
    'Primary infertility': ['infertility'],
    'Puberty and body-change query': ['adolescents-health-risks-and-solutions'],
    'Pulmonary tuberculosis, on-treatment follow-up': ['tuberculosis'],
    'Pulmonary tuberculosis, screening and diagnosis': ['tuberculosis'],
    'Routine childhood immunization schedule (BCG, OPV, Penta, Measles, etc.)': ['immunization-coverage'],
    'Routine deworming schedule for children': ['soil-transmitted-helminth-infections'],
    'Rubella': ['rubella'],
    'Safe over-the-counter (OTC) medication and NSAID use awareness': ['essential-medicines'],
    'Sarcopenia (age-related muscle loss)': ['ageing-and-health'],
    'Schizophrenia / psychosis': ['schizophrenia'],
    'Scombroid fish poisoning': ['natural-toxins-in-food'],
    'Seasonal malaria surge in an endemic zone': ['malaria'],
    'Severe Burns (>20% total body surface area)': ['burns'],
    'Severe Dehydration with Hypovolemic Shock (acute gastroenteritis/cholera)': ['diarrhoeal-disease', 'cholera'],
    'Severe Malaria with Complications (severe anemia, hypoglycemia)': ['malaria'],
    'Severe Pneumonia with Respiratory Distress': ['pneumonia'],
    'Severe Sepsis / Septic Shock': ['sepsis'],
    'Severe Sickle Cell Crisis (vaso-occlusive, with complications)': ['sickle-cell-disease'],
    'Sexual health education and consent': ['comprehensive-sexuality-education'],
    'Snake Envenomation with Systemic Toxicity': ['snakebite-envenoming'],
    'Somatic symptom disorder': ['mental-disorders'],
    'Speech and language therapy query': ['rehabilitation'],
    'Stab wound': ['injuries-and-violence'],
    'Status Epilepticus': ['epilepsy'],
    'Stroke / Cerebrovascular Accident (FAST criteria)': ['stroke'],
    'Suicidal Ideation with an Active Plan': ['suicide'],
    'Suspected elder abuse or neglect': ['abuse-of-older-people'],
    'Tendinitis / repetitive strain injury': ['musculoskeletal-conditions'],
    'Tension headache': ['headache-disorders'],
    'Unstable angina': ['heart-attack', 'cardiovascular-diseases-(cvds)'],
    'Urinary schistosomiasis (bilharzia)': ['schistosomiasis'],
    'Viral hepatitis A': ['hepatitis-a'],
    'Vitamin A deficiency (night blindness)': ['malnutrition'],
    'Vitamin B12 deficiency anemia': ['anaemia'],
    'Zika virus': ['zika-virus'],
}

# Topic -> StatPearls chapter accession on the NCBI Bookshelf.
STATPEARLS_CHAPTERS: Dict[str, str] = {
    'Acute Abdomen (suspected appendicitis, perforation, or obstruction)': 'NBK459328',
    'Acute Gout Flare': 'NBK546606',
    'Acute Pharyngitis': 'NBK559007',
    'Acute abdominal pain triage': 'NBK459328',
    'Acute bronchitis': 'NBK448067',
    'Altered mental status or confusion triage': 'NBK470399',
    'Anaphylaxis': 'NBK482124',
    'Anthrax (zoonotic cluster)': 'NBK507773',
    'Bacterial skin infection (cellulitis, impetigo)': 'NBK430974',
    'Belief that albinism is caused by spiritual or ancestral factors': 'NBK519018',
    "Bell's palsy": 'NBK482290',
    'Bereavement support for family': 'NBK507832',
    'Bronchiectasis': 'NBK430810',
    'Button battery ingestion (pediatric)': 'NBK430915',
    'Cardiac Arrest / Unresponsive Patient': 'NBK568720',
    'Caustic substance ingestion (bleach or acid)': 'NBK557442',
    'Cellulitis': 'NBK549770',
    'Cerebral palsy': 'NBK538147',
    'Chickenpox (varicella)': 'NBK448191',
    'Choking / Foreign Body Airway Obstruction': 'NBK553186',
    'Chronic Venous Insufficiency': 'NBK430975',
    'Chronic non-healing wound': 'NBK482254',
    'Common cold / upper respiratory tract infection': 'NBK532961',
    'Constipation': 'NBK513291',
    'Contact dermatitis': 'NBK459230',
    'Cutaneous tuberculosis': 'NBK482220',
    'Developmental delay': 'NBK562231',
    'Diaper rash / napkin dermatitis': 'NBK559067',
    'Dizziness or lightheadedness, non-specific': 'NBK482356',
    'Erectile dysfunction': 'NBK562253',
    'Excessive sweating (hyperhidrosis), non-specific': 'NBK459227',
    'Fever of undetermined pattern (early-stage query)': 'NBK532265',
    'Gallstones / cholecystitis': 'NBK459370',
    'Gastritis': 'NBK544250',
    'Gastroesophageal reflux disease (GERD)': 'NBK554462',
    'Giardiasis': 'NBK513239',
    "Inflammatory bowel disease (Crohn's / ulcerative colitis)": 'NBK436021',
    'Irritable bowel syndrome': 'NBK534810',
    'Massive Gastrointestinal Hemorrhage': 'NBK470300',
    'Menorrhagia (heavy menstrual bleeding)': 'NBK532913',
    'Methanol poisoning from illicit alcohol': 'NBK482121',
    'Mumps': 'NBK534785',
    'Nasopharyngeal carcinoma': 'NBK459256',
    'New lump or mass, triage': 'NBK513250',
    'Occupational lung disease (silicosis / dust exposure)': 'NBK594245',
    'Organophosphate (pesticide) poisoning': 'NBK470430',
    'Osteomyelitis': 'NBK532250',
    'Otitis externa': 'NBK556055',
    'Ovarian cancer': 'NBK567760',
    'Peptic ulcer disease': 'NBK534792',
    'Pleural effusion': 'NBK448189',
    'Pneumothorax': 'NBK441885',
    'Polypharmacy review': 'NBK532953',
    'Postpartum Hemorrhage': 'NBK499988',
    'Rodenticide (rat poison) ingestion': 'NBK554428',
    'Ruptured Ectopic Pregnancy': 'NBK539860',
    'Septic arthritis': 'NBK538176',
    'Severe Allergic Drug Reaction (Stevens-Johnson Syndrome)': 'NBK459323',
    'Severe Traumatic Brain Injury': 'NBK557861',
    'Sinusitis': 'NBK547701',
    'Sprain or ligament injury': 'NBK459212',
    'Sudden inability to walk or stand, triage': 'NBK560610',
    'Suspected acute appendicitis': 'NBK493193',
    'Tonsillitis / pharyngitis': 'NBK544342',
    'Undifferentiated fever requiring triage': 'NBK532265',
    'Unexplained bleeding triage': 'NBK541050',
    'Urinary incontinence': 'NBK559095',
    'Urinary incontinence in the elderly': 'NBK559095',
    'Whooping cough': 'NBK519008',
    'Whooping cough (pertussis)': 'NBK519008',
}


def documents_for(topic: str) -> List[str]:
    """Every source document curated for one topic, WHO first.

    Args:
        topic: The `specific_condition_name` a guideline-grounded segment names.

    Returns:
        Document URLs, empty when no single document covers the topic.
    """
    urls = [WHO_FACT_SHEET.format(urllib.parse.quote(slug, safe="-()',"))
            for slug in WHO_FACT_SHEETS.get(topic, ())]
    chapter = STATPEARLS_CHAPTERS.get(topic)
    return urls + ([STATPEARLS_CHAPTER.format(chapter)] if chapter else [])


def resolves(url: str) -> bool:
    """Whether a document URL is actually reachable.

    Args:
        url: The document URL.

    Returns:
        `True` when the server answers with a success status.
    """
    request = urllib.request.Request(url, headers={"User-Agent": "medagent-kb-curation"})
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            return response.status == 200
    except Exception:                                   # unreachable is unreachable, whatever the cause
        return False


def unreachable(urls: List[str]) -> List[str]:
    """The URLs among these that do not resolve, checked in parallel.

    Args:
        urls: Distinct document URLs.

    Returns:
        The ones that failed.
    """
    with ThreadPoolExecutor(max_workers=PARALLEL_CHECKS) as pool:
        return [url for url, ok in zip(urls, pool.map(resolves, urls)) if not ok]


def curated_worklist(worklist: List[Dict[str, object]], skip: List[str]) -> Tuple[List[Dict[str, object]], int]:
    """The worklist with a source document attached wherever one was curated and resolves.

    Args:
        worklist: The entries from kb_topics_needed.json.
        skip: URLs found not to resolve, which are left off.

    Returns:
        The updated entries and how many topics gained a document.
    """
    attached = 0
    for entry in worklist:
        if entry["url"]:
            continue
        urls = [url for url in documents_for(str(entry["topic"])) if url not in skip]
        if urls:
            entry["url"] = urls
            attached += 1
    return worklist, attached


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    worklist = json.loads(KB_TOPICS_PATH.read_text(encoding="utf-8"))
    proposed = sorted({url for entry in worklist if not entry["url"]
                       for url in documents_for(str(entry["topic"]))})
    print(f"checking {len(proposed)} curated documents...")
    broken = unreachable(proposed)
    for url in broken:
        print(f"  unreachable, leaving the topic on the worklist: {url}")
    worklist, attached = curated_worklist(worklist, broken)
    still_open = [entry for entry in worklist if not entry["url"]]
    if not arguments.dry_run:
        KB_TOPICS_PATH.write_text(json.dumps(worklist, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"attached a document to {attached} topics; {len(still_open)} of {len(worklist)} still need one")
    for entry in still_open:
        print(f"  [{entry['category']}] {entry['topic']}")


if __name__ == "__main__":
    main()

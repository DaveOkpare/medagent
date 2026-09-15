"""
Building blocks shared by the authored encounter templates: presenting durations, the
investigation panels many conditions order, imaging shorthands, and common drug orders.

Each panel metric is (name, usual result, severe-case result, reference range); a
trailing `*` marks an abnormal result. Drug orders carry the adult dose with a per-kg
child dose rounded to a measurable amount where children are treated.
"""

from typing import Optional, Tuple

from data.encounter_clinical_library import DrugOrder, ImagingStudy, LabPanel, lab

HOURS = ("a few hours", "about 6 hours", "since this morning")
MINUTES = ("about 10 minutes", "about 20 minutes", "under an hour")
SHORT = ("1 day", "2 days", "3 days")
DAYS = ("2 days", "3 days", "4 days", "5 days")
WEEK = ("5 days", "1 week", "10 days")
WEEKS = ("2 weeks", "3 weeks", "4 weeks")
MONTHS = ("6 weeks", "2 months", "3 months")
LONG = ("4 months", "6 months", "about a year")
YEARS = ("about 2 years", "3 years", "several years")
LAST_REVIEW = ("1 month", "6 weeks", "3 months")


def fbc(hemoglobin: Tuple[str, str] = ("13.1 g/dL", "12.4 g/dL"),
        white_cells: Tuple[str, str] = ("7.4 x10^9/L", "8.9 x10^9/L"),
        platelets: Tuple[str, str] = ("265 x10^9/L", "240 x10^9/L")) -> LabPanel:
    """A full blood count with usual and severe-case results.

    Args:
        hemoglobin: Usual and severe hemoglobin.
        white_cells: Usual and severe white cell count.
        platelets: Usual and severe platelet count.

    Returns:
        The lab panel.
    """
    return lab("Full Blood Count", "blood",
               ("Hemoglobin", *hemoglobin, "11.5-16.5 g/dL"),
               ("White Blood Cell Count", *white_cells, "4.0-11.0 x10^9/L"),
               ("Platelet Count", *platelets, "150-400 x10^9/L"))


def chest_xray(finding: str, impression: str, severe_finding: Optional[str] = None) -> ImagingStudy:
    """A PA chest radiograph.

    Args:
        finding: Usual description.
        impression: Radiological impression.
        severe_finding: Description when the encounter was severe.

    Returns:
        The imaging study.
    """
    return ImagingStudy("xray", "Chest", "PA", finding, impression, severe_finding)


def ultrasound(site: str, finding: str, impression: str) -> ImagingStudy:
    """An ultrasound study.

    Args:
        site: Anatomical site.
        finding: Description.
        impression: Radiological impression.

    Returns:
        The imaging study.
    """
    return ImagingStudy("us", site, "Transverse and longitudinal", finding, impression)


def xray(site: str, view: str, finding: str) -> ImagingStudy:
    """A plain radiograph whose impression is its finding.

    Args:
        site: Anatomical site.
        view: Projection, e.g. 'AP and lateral'.
        finding: Description, also used as the impression.

    Returns:
        The imaging study.
    """
    return ImagingStudy("xray", site, view, finding, finding)


def ct(site: str, finding: str, impression: str) -> ImagingStudy:
    """A CT study ordered only when the encounter was severe.

    Args:
        site: Anatomical site.
        finding: Description.
        impression: Radiological impression.

    Returns:
        The imaging study.
    """
    return ImagingStudy("ct", site, "Axial", finding, impression, only_when_severe=True)


INFECTION_FBC = fbc(white_cells=("12.8 x10^9/L*", "18.6 x10^9/L*"))
ANEMIA_FBC = fbc(hemoglobin=("9.6 g/dL*", "6.4 g/dL*"))
MALARIA_RDT_POSITIVE = lab("Malaria Rapid Diagnostic Test", "blood",
                           ("P. falciparum HRP2 antigen", "Positive*", "Positive*", "Negative"))
MALARIA_RDT_NEGATIVE = lab("Malaria Rapid Diagnostic Test", "blood",
                           ("P. falciparum HRP2 antigen", "Negative", "Negative", "Negative"))
MALARIA_SMEAR = lab("Blood Film for Malaria Parasites", "blood",
                    ("Parasite density", "12,400 parasites/uL*", "260,000 parasites/uL*", "None seen"),
                    ("Species", "P. falciparum*", "P. falciparum*", "None seen"))
URINE_INFECTION = lab("Urinalysis (Dipstick and Microscopy)", "urine",
                      ("Leukocyte esterase", "2+*", "3+*", "Negative"), ("Nitrites", "Positive*", "Positive*", "Negative"),
                      ("White cells", "25-50/hpf*", ">100/hpf*", "0-5/hpf"))
URINE_NORMAL = lab("Urinalysis (Dipstick)", "urine",
                   ("Protein", "Negative", "Negative", "Negative"), ("Glucose", "Negative", "Negative", "Negative"),
                   ("Blood", "Negative", "Negative", "Negative"))
URINE_CULTURE = lab("Urine Culture and Sensitivity", "urine",
                    ("Growth", "E. coli >10^5 CFU/mL*", "E. coli >10^5 CFU/mL*", "No significant growth"),
                    ("Sensitive to", "Nitrofurantoin, ceftriaxone", "Ceftriaxone, gentamicin", "Not applicable"))
RENAL = lab("Renal Function Panel", "blood",
            ("Creatinine", "82 umol/L", "96 umol/L", "53-106 umol/L"), ("Urea", "4.6 mmol/L", "6.1 mmol/L", "2.5-7.8 mmol/L"),
            ("Potassium", "4.1 mmol/L", "4.4 mmol/L", "3.5-5.1 mmol/L"), ("Sodium", "138 mmol/L", "136 mmol/L", "135-145 mmol/L"))
RENAL_IMPAIRED = lab("Renal Function Panel", "blood",
                     ("Creatinine", "168 umol/L*", "486 umol/L*", "53-106 umol/L"),
                     ("Urea", "11.2 mmol/L*", "28.4 mmol/L*", "2.5-7.8 mmol/L"),
                     ("Potassium", "5.2 mmol/L*", "6.3 mmol/L*", "3.5-5.1 mmol/L"),
                     ("eGFR", "42 mL/min/1.73m2*", "11 mL/min/1.73m2*", ">90 mL/min/1.73m2"))
DEHYDRATION_CHEMISTRY = lab("Electrolytes and Renal Function", "blood",
                            ("Sodium", "134 mmol/L*", "129 mmol/L*", "135-145 mmol/L"),
                            ("Potassium", "3.3 mmol/L*", "2.8 mmol/L*", "3.5-5.1 mmol/L"),
                            ("Urea", "8.4 mmol/L*", "15.8 mmol/L*", "2.5-7.8 mmol/L"),
                            ("Creatinine", "104 umol/L", "188 umol/L*", "53-106 umol/L"))
ELECTROLYTES = lab("Serum Electrolytes", "blood",
                   ("Sodium", "139 mmol/L", "137 mmol/L", "135-145 mmol/L"), ("Potassium", "4.0 mmol/L", "4.2 mmol/L", "3.5-5.1 mmol/L"))
LIVER = lab("Liver Function Tests", "blood",
            ("ALT", "38 U/L", "44 U/L", "7-56 U/L"), ("Total bilirubin", "14 umol/L", "18 umol/L", "5-21 umol/L"),
            ("Albumin", "40 g/L", "38 g/L", "35-50 g/L"))
HEPATITIS_LIVER = lab("Liver Function Tests", "blood",
                      ("ALT", "640 U/L*", "2,150 U/L*", "7-56 U/L"), ("Total bilirubin", "58 umol/L*", "164 umol/L*", "5-21 umol/L"),
                      ("INR", "1.1", "1.9*", "0.8-1.2"))
CIRRHOSIS_LIVER = lab("Liver Function Tests", "blood",
                      ("Albumin", "31 g/L*", "24 g/L*", "35-50 g/L"), ("Total bilirubin", "34 umol/L*", "88 umol/L*", "5-21 umol/L"),
                      ("INR", "1.4*", "2.1*", "0.8-1.2"), ("Platelet Count", "96 x10^9/L*", "62 x10^9/L*", "150-400 x10^9/L"))
GLUCOSE_NORMAL = lab("Random Blood Glucose", "blood", ("Glucose", "5.4 mmol/L", "5.9 mmol/L", "3.9-7.8 mmol/L"))
GLUCOSE_HIGH = lab("Blood Glucose and HbA1c", "blood",
                   ("Random glucose", "13.8 mmol/L*", "24.6 mmol/L*", "3.9-7.8 mmol/L"), ("HbA1c", "8.6 %*", "11.4 %*", "<6.5 %"))
LIPIDS = lab("Fasting Lipid Profile", "blood",
             ("Total cholesterol", "6.4 mmol/L*", "7.6 mmol/L*", "<5.2 mmol/L"),
             ("LDL cholesterol", "4.3 mmol/L*", "5.4 mmol/L*", "<3.0 mmol/L"),
             ("HDL cholesterol", "0.9 mmol/L*", "0.8 mmol/L*", ">1.0 mmol/L"),
             ("Triglycerides", "2.3 mmol/L*", "3.8 mmol/L*", "<1.7 mmol/L"))
CRP_RAISED = lab("C-Reactive Protein", "blood", ("CRP", "46 mg/L*", "184 mg/L*", "<5 mg/L"))
BLOOD_CULTURE = lab("Blood Culture", "blood", ("Growth at 48 hours", "No growth", "Gram-negative bacilli*", "No growth"))
HIV_NEGATIVE = lab("HIV Rapid Test", "blood", ("HIV-1/2 antibody", "Non-reactive", "Non-reactive", "Non-reactive"))
HIV_MONITORING = lab("HIV Treatment Monitoring", "blood",
                     ("CD4 count", "486 cells/uL", "142 cells/uL*", ">500 cells/uL"),
                     ("HIV-1 viral load", "<50 copies/mL", "86,000 copies/mL*", "<50 copies/mL"))
THYROID_LOW = lab("Thyroid Function Tests", "blood",
                  ("TSH", "14.6 mIU/L*", "48.2 mIU/L*", "0.4-4.0 mIU/L"), ("Free T4", "8.1 pmol/L*", "4.2 pmol/L*", "12-22 pmol/L"))
THYROID_HIGH = lab("Thyroid Function Tests", "blood",
                   ("TSH", "<0.01 mIU/L*", "<0.01 mIU/L*", "0.4-4.0 mIU/L"), ("Free T4", "38 pmol/L*", "71 pmol/L*", "12-22 pmol/L"))
THYROID_NORMAL = lab("Thyroid Function Tests", "blood",
                     ("TSH", "1.8 mIU/L", "2.1 mIU/L", "0.4-4.0 mIU/L"), ("Free T4", "15 pmol/L", "14 pmol/L", "12-22 pmol/L"))
PREGNANCY_NEGATIVE = lab("Urine Pregnancy Test", "urine", ("beta-hCG", "Negative", "Negative", "Negative"))
GENEXPERT_POSITIVE = lab("Sputum GeneXpert MTB/RIF", "sputum",
                         ("M. tuberculosis", "Detected*", "Detected*", "Not detected"),
                         ("Rifampicin resistance", "Not detected", "Not detected", "Not detected"))
GENEXPERT_NEGATIVE = lab("Sputum GeneXpert MTB/RIF", "sputum",
                         ("M. tuberculosis", "Not detected", "Not detected", "Not detected"))
STOOL_PARASITES = lab("Stool Microscopy", "stool", ("Ova and parasites", "Seen*", "Heavy load seen*", "None seen"))
STOOL_BLOODY = lab("Stool Microscopy", "stool", ("Red blood cells", "Many*", "Many*", "None"), ("Pus cells", "Numerous*", "Numerous*", "None"))
TROPONIN_RAISED = lab("Cardiac Troponin I", "blood", ("Troponin I", "0.8 ng/mL*", "12.6 ng/mL*", "<0.04 ng/mL"))
TROPONIN_NORMAL = lab("Cardiac Troponin I", "blood", ("Troponin I", "<0.01 ng/mL", "<0.01 ng/mL", "<0.04 ng/mL"))
COAGULATION = lab("Coagulation Screen", "blood",
                  ("INR", "1.0", "1.6*", "0.8-1.2"), ("Activated partial thromboplastin time", "31 s", "48 s*", "25-35 s"))
GROUP_AND_CROSSMATCH = lab("Blood Group and Crossmatch", "blood", ("ABO/Rh group", "O Rh positive", "O Rh positive", "Not applicable"))
VITAMIN_D_LOW = lab("25-Hydroxy Vitamin D", "blood", ("25-OH vitamin D", "32 nmol/L*", "18 nmol/L*", "75-250 nmol/L"))
FERRITIN_LOW = lab("Iron Studies", "blood", ("Ferritin", "8 ug/L*", "4 ug/L*", "15-150 ug/L"), ("MCV", "68 fL*", "59 fL*", "80-100 fL"))
HBSAG_POSITIVE = lab("Hepatitis B Serology", "blood", ("HBsAg", "Positive*", "Positive*", "Negative"),
                     ("HBeAg", "Negative", "Positive*", "Negative"), ("HBV DNA", "1,800 IU/mL*", "2.4 x10^6 IU/mL*", "Not detected"))
PSA = lab("Prostate-Specific Antigen", "blood", ("Total PSA", "2.9 ng/mL", "3.6 ng/mL", "<4.0 ng/mL"))
PSA_RAISED = lab("Prostate-Specific Antigen", "blood", ("Total PSA", "18.4 ng/mL*", "96 ng/mL*", "<4.0 ng/mL"))
ABG_ACIDOSIS = lab("Arterial Blood Gas", "blood", ("pH", "7.28*", "7.08*", "7.35-7.45"), ("Bicarbonate", "14 mmol/L*", "6 mmol/L*", "22-26 mmol/L"),
                   ("Lactate", "2.8 mmol/L*", "6.4 mmol/L*", "<2.0 mmol/L"))

PARACETAMOL = DrugOrder("paracetamol", 1000, "mg", "oral", "four times daily", "3 days", per_kg=15, dose_step=60)
PARACETAMOL_PRN = DrugOrder("paracetamol", 1000, "mg", "oral", "as needed", "2 weeks", per_kg=15, dose_step=60)
PARACETAMOL_IV = DrugOrder("paracetamol", 1000, "mg", "intravenous", "every 6 hours", "48 hours", per_kg=15, dose_step=10)
IBUPROFEN = DrugOrder("ibuprofen", 400, "mg", "oral", "three times daily", "5 days", per_kg=10, dose_step=50)
ORS = DrugOrder("oral rehydration salts", 200, "mL", "oral", "as needed", "until diarrhoea stops", child_dose=100)
ZINC = DrugOrder("zinc sulfate", 20, "mg", "oral", "once daily", "10 days", pediatric_only=True)
AMOXICILLIN = DrugOrder("amoxicillin", 1000, "mg", "oral", "three times daily", "5 days", per_kg=30, dose_step=125)
CEFTRIAXONE = DrugOrder("ceftriaxone", 2, "g", "intravenous", "once daily", "7 days", per_kg=0.08, dose_step=0.05)
ARTEMETHER_LUMEFANTRINE = DrugOrder("artemether/lumefantrine", 80, "mg", "oral", "twice daily", "3 days", per_kg=2, dose_step=20)
ARTESUNATE_IV = DrugOrder("artesunate", 144, "mg", "intravenous", "every 12 hours", "at 0, 12 and 24 hours then daily until oral ACT",
                          per_kg=2.4, dose_step=6)
OMEPRAZOLE = DrugOrder("omeprazole", 20, "mg", "oral", "once daily", "8 weeks", per_kg=1, dose_step=10)
CETIRIZINE = DrugOrder("cetirizine", 10, "mg", "oral", "once daily", "2 weeks", per_kg=0.25, dose_step=2.5)
HYDROCORTISONE_CREAM = DrugOrder("hydrocortisone", 1, "%", "topical", "twice daily", "7 days")
MORPHINE_IV = DrugOrder("morphine", 5, "mg", "intravenous", "every 6 hours", "48 hours", per_kg=0.1, dose_step=0.5)
NORMAL_SALINE_BOLUS = DrugOrder("sodium chloride 0.9%", 1000, "mL", "intravenous", "every 24 hours", "bolus then reassess",
                                per_kg=20, dose_step=10)
RINGERS_LACTATE = DrugOrder("Ringer's lactate", 1000, "mL", "intravenous", "every 8 hours", "until rehydrated", per_kg=30, dose_step=10)
TETANUS_TOXOID = DrugOrder("tetanus-diphtheria toxoid", 0.5, "mL", "intramuscular", "every 24 hours", "single dose")
FERROUS_SULFATE = DrugOrder("ferrous sulfate", 200, "mg", "oral", "twice daily", "3 months", per_kg=3, dose_step=25)
FOLIC_ACID = DrugOrder("folic acid", 5, "mg", "oral", "once daily", "indefinite", child_dose=2.5)
ALBENDAZOLE = DrugOrder("albendazole", 400, "mg", "oral", "every 24 hours", "single dose")
PRAZIQUANTEL = DrugOrder("praziquantel", 2400, "mg", "oral", "every 24 hours", "single dose", per_kg=40, dose_step=150)

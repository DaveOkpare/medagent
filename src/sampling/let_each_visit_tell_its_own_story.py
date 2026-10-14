"""
Gives seventy-eight visits a summary of their own, instead of the one copied from an earlier visit.

Three hundred and seventy-six visits across the two cohorts share an `encounter_summary` with
another visit of the same patient, word for word. None of them is a false record: the clinical note
underneath every single one differs, and most are genuine recurrences -- a second episode of tinea
pedis, a third asthma review, a malaria that comes back each rainy season.

It costs the benchmark something only where two of the cloned visits are each cited by a
conversation, because then two different chats quote the same words about two different visits and
nothing in the data can tell them apart. That is seventy of the groups, and seventy-eight visits
inside them. The earliest cited visit in each group keeps the summary it has; the rest are written
here from the note that was always underneath them.

Nothing is invented. Each summary below is a condensation of its own visit's subjective, objective,
assessment and plan -- Hanna's sixth-month review has a peak flow of 78 per cent of predicted and a
weight of 73.1 kg where her earlier one has neither, and her note already says she "returns for her
scheduled asthma review, six months after the previous visit". The summaries were written by hand
because a rule that condenses a note writes the same sentence every time, which is the fault being
corrected rather than a way out of it.

The briefs quote the summary, so they follow.

Usage:
    python src/sampling/let_each_visit_tell_its_own_story.py [--dry-run]
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.corpus_files import write
from sampling.let_an_illness_had_once_be_had_once import (
    said_everywhere,
    the_entry_for,
    the_event_index_of,
)

DATA_DIR = ROOT / "data"
COHORT_FILES = {"train": ("patients.json", "emr.json", "session_seeds.json"),
                "eval": ("patient_eval.json", "emr_eval.json", "session_seeds_eval.json")}

AS_ITS_OWN_NOTE_READS: Dict[Any, str] = {
    ("PT000012", 19):
        "Eric returned to the emergency department because the vomiting of blood, black tarry "
        "stools and confusion that began after his last discharge had worsened and the bleeding "
        "had not stopped. Blood pressure 87/53 mmHg, drowsy, albumin low. Diagnosed with "
        "decompensated cirrhosis with active variceal haemorrhage (Child-Pugh C) and grade II-III "
        "hepatic encephalopathy; admitted to high dependency, transfused to a haemoglobin of "
        "7-8 g/dL and started on an octreotide infusion.",
    ("PT000017", 17):
        "Brian was seen in clinic with four weeks of intensely itchy, expanding ring-shaped "
        "lesions on his torso and upper thighs, erythematous with a scaly border and a clear "
        "centre, with no scalp or nail involvement. KOH microscopy positive. Diagnosed with "
        "moderate tinea corporis; clotrimazole 1 % cream twice daily for 4 weeks, keeping the "
        "areas clean and dry and avoiding occlusive dressings.",
    ("PT000018", 16):
        "Wanjiru attended clinic alone with four weeks of gnawing epigastric pain that woke her at "
        "night and eased with eating, with bloating and no melaena or haematemesis. H. pylori "
        "stool antigen positive. Diagnosed with a moderate exacerbation of chronic peptic ulcer "
        "disease, her alcohol use contributing to the mucosal injury; 14 days of omeprazole, "
        "amoxicillin and clarithromycin.",
    ("PT000022", 13):
        "Claudine was seen in clinic with four weeks of flat, rice-like segments passed in the "
        "stool, mild abdominal discomfort and an increased appetite, with no headache, seizures or "
        "subcutaneous nodules; abdomen soft and neurological examination normal. Diagnosed with "
        "moderate intestinal taeniasis; a single 600 mg dose of praziquantel given, with advice on "
        "hand hygiene, thorough cooking of pork and beef, and screening of the household.",
    ("PT000022", 20):
        "Claudine was seen in clinic again with four weeks of whitish segments in her stool, mild "
        "abdominal discomfort and an increased appetite, and no seizures, skin nodules or "
        "headache; her chief worry was passing it to her three children. Diagnosed with mild "
        "intestinal taeniasis with no features of cysticercosis; a single 600 mg dose of "
        "praziquantel given and safe food practices reinforced.",
    ("PT000024", 7):
        "Eric was seen in clinic with six weeks of intense itching, peeling and cracking between "
        "the toes of both feet, worse in closed shoes and after football, with no spreading "
        "redness or ulceration. Macerated, fissured skin in the web spaces. Diagnosed with "
        "moderate tinea pedis; terbinafine 1 % twice daily for 4 weeks, drying the toe webs after "
        "washing, changing socks daily and not sharing footwear or towels.",
    ("PT000040", 14):
        "Innocent was seen in clinic with two weeks of worsening ocular irritation, redness and "
        "mucopurulent discharge, several of his children having the same symptoms, and the disease "
        "worse than the mild classification four months earlier. More than five follicles on the "
        "upper tarsal conjunctiva. Diagnosed with active trachoma, trachomatous "
        "inflammation-follicular, of moderate severity; a single 1000 mg dose of azithromycin "
        "given, with the same dose for the whole household under the SAFE strategy.",
    ("PT000041", 15):
        "Ogechi was brought to the emergency department with 24 hours of relentless vomiting, "
        "diffuse abdominal discomfort and deep rapid breathing, having missed her basal insulin "
        "the day before because she could not keep food down. Dehydrated with Kussmaul "
        "respirations, respiratory rate 26/min and ketotic breath. Diagnosed with diabetic "
        "ketoacidosis; a litre of 0.9 % sodium chloride over the first hour and a continuous "
        "intravenous insulin infusion.",
    ("PT000050", 6):
        "Chantal was seen in clinic with two weeks of whitish, noodle-like fragments in her stool, "
        "mild abdominal discomfort and an increased appetite, which she recognised as the episode "
        "she had been treated for five months earlier. Stool microscopy again showed Taenia eggs. "
        "Diagnosed with recurrent intestinal taeniasis persisting despite the previous course, "
        "with no features of cysticercosis; a single 600 mg dose of praziquantel given and food "
        "and hand hygiene reinforced.",
    ("PT000058", 16):
        "Ibrahim was seen in clinic with a cough that had started the day before, breathlessness "
        "and poor appetite, with no haemoptysis, chest pain or confusion. Temperature 37.6 °C, "
        "respiratory rate 24/min, saturations 96 % on air, reduced air entry at the bases with "
        "bilateral infiltrates and a leucocytosis. Diagnosed with moderate community-acquired "
        "pneumonia; intramuscular gentamicin for 2 days with oral amoxicillin, and daily clinic "
        "review.",
    ("PT000060", 19):
        "Josiane was seen in clinic with four weeks of itchy, expanding ring-shaped scaly patches "
        "on her trunk and inner thighs, red with a clearer centre and a raised scaly border, with "
        "no scalp or nail involvement and no fever. Comfortable and well hydrated with normal "
        "observations. Diagnosed with mild tinea corporis limited to the trunk and thighs; "
        "clotrimazole 1 % cream twice daily for 4 weeks, applied to clean dry skin.",
    ("PT000061", 24):
        "Chiamaka was brought to the emergency department at 34 weeks' gestation with a sudden "
        "severe frontal headache, blurred vision and upper abdominal pain followed by a "
        "generalised tonic-clonic seizure, with no previous seizure disorder. Blood pressure "
        "186/118 mmHg with marked proteinuria, thrombocytopenia, raised transaminases and "
        "coagulopathy. Diagnosed with severe eclampsia on her known chronic hypertension; placed "
        "in the left lateral position, airway secured, two large-bore cannulas sited and a loading "
        "dose of magnesium sulphate given.",
    ("PT000072", 10):
        "Aisha was seen at the primary health centre for a refill of her antiviral and analgesia, "
        "three months after an emergency admission with acute decompensated heart failure. Grouped "
        "vesicles on an erythematous base confined to one dermatome, now healing, with a "
        "non-reactive HIV test at the initial visit. Herpes zoster of moderate severity in the "
        "healing phase; valaciclovir continued to complete the 7-day course and paracetamol for a "
        "further 3 days.",
    ("PT000073", 13):
        "Comfort's daughter brought her to the emergency department after a prolonged series of "
        "seizures lasting some six hours with no full recovery between them, without fever, head "
        "injury or recent infection. Blood pressure 136/86 mmHg, saturations 96 %. Diagnosed with "
        "a seizure cluster, a life-threatening decompensation of her epilepsy on a background of "
        "HIV on antiretroviral therapy and chronic kidney disease; intravenous diazepam for any "
        "seizure lasting over five minutes, repeatable once, and carbamazepine continued.",
    ("PT000081", 3):
        "Purity was brought to the emergency department with 48 hours of nausea, vomiting and "
        "diffuse abdominal discomfort, having missed two days of her rapid-acting insulin during a "
        "busy work shift, with deep rapid breathing and a fruity-smelling breath. Dehydrated with "
        "dry mucous membranes, marked Kussmaul respirations and a respiratory rate of 26/min. "
        "Diagnosed with diabetic ketoacidosis from missed insulin; 0.9 % sodium chloride and a "
        "soluble insulin infusion at 7 units an hour, titrated hourly against the glucose.",
    ("PT000082", 14):
        "Chantal was seen in clinic with three days of sore throat, fever and painful swallowing, "
        "without cough, rhinorrhoea, hoarseness or rash, and still able to teach though limited in "
        "speaking. Temperature 38.4 °C with erythematous tonsils, white exudate and tender "
        "anterior cervical nodes. Diagnosed with mild group A streptococcal pharyngitis; "
        "phenoxymethylpenicillin four times daily for 10 days, paracetamol for 3 days, and "
        "fluids, warm saline gargles and rest.",
    ("PT000086", 23):
        "Adama was seen in clinic with two weeks of intense night-time itching, the rash having "
        "begun between the fingers, on the wrists and around the waist and spread to other members "
        "of the household, without fever or crusted plaques. Excoriated papules with classic "
        "linear burrows in the finger webs. Diagnosed with mild scabies alongside her hypertension, "
        "type 2 diabetes, chronic liver disease and cervical cancer; permethrin 5 % from neck to "
        "toes overnight repeated after 7 days, cetirizine for 2 weeks, and the household treated "
        "at the same time.",
    ("PT000096", 21):
        "Kouadio was seen in the outpatient clinic reporting that the burning and numbness in both "
        "feet had intensified over recent weeks and now reached the lower calves, with pins and "
        "needles worst at night and disturbing his sleep. Length-dependent sensory loss, slightly "
        "progressed since the previous visit. Diagnosed with a non-diabetic length-dependent "
        "sensory neuropathy, nutritional deficiency among the differentials; amitriptyline 25 mg "
        "at night continued with titration over three months, and vitamin B12 started.",
    ("PT000121", 13):
        "Monica, a retired bank clerk from Ndola, was seen at the primary health centre with four "
        "weeks of flat white segments in her stool, mild intermittent abdominal discomfort and an "
        "increased appetite, denying seizures. Weight 47.9 kg with normal observations. Diagnosed "
        "with moderate intestinal taeniasis and no evidence of disseminated cysticercosis; a "
        "single 600 mg dose of praziquantel given, with counselling on hand-washing after the "
        "toilet and before preparing food.",
    ("PT000130", 12):
        "Aissatou was seen in clinic with two weeks of itchy red eyes and watery discharge much "
        "like a previous episode, several of her children similarly affected and washing water "
        "limited; she asked about the side-effects of the treatment. Five or more follicles on the "
        "upper tarsal conjunctiva of each eye. Diagnosed with active trachoma meeting the WHO "
        "grading for moderate disease; a single 1000 mg dose of azithromycin, the SAFE strategy "
        "explained, and the cost and transport barriers noted.",
    ("PT000143", 15):
        "Morenike was seen in the outpatient clinic with three days of fever and chills, "
        "right-sided flank pain, nausea and dysuria, and fatigue she feared would keep her from "
        "helping with her husband's trading. Temperature 38.9 °C, tachycardic, with right renal "
        "angle tenderness, pyuria and nitrites, a raised white count and E. coli grown from both "
        "urine and blood. Diagnosed with moderate acute pyelonephritis; the ciprofloxacin course "
        "completed, paracetamol as needed and fluids maintained.",
    ("PT000151", 3):
        "Musa, a textile trader, was seen at the primary health centre with a recurrence of his "
        "itchy flexural rash, begun about four weeks earlier, intensely itchy and disturbing his "
        "sleep, mirroring the flare six months before. Ill-defined erythematous plaques in the "
        "flexures on a background of stable non-segmental vitiligo, with no secondary infection. "
        "Diagnosed with a moderate flare of atopic dermatitis; hydrocortisone 1 % twice daily for "
        "7 days and cetirizine for 2 weeks, both continued as prescribed.",
    ("PT000154", 9):
        "Peter was seen in clinic two months after an emergency admission with a foreign body "
        "airway obstruction, reporting that for about two weeks he had been hearing voices nobody "
        "else could hear and was convinced he was being attacked spiritually. Restless but "
        "oriented to person, place and time, with an unremarkable physical examination. Diagnosed "
        "with a moderate acute psychotic episode presenting as a belief of spiritual attack; full "
        "blood count, glucose, electrolytes, thyroid function, HIV, syphilis serology and a "
        "malaria test all done and unremarkable.",
    ("PT000159", 17):
        "Chantal was seen in clinic with the burning and numbness in both feet persisting since "
        "her visit two months earlier, still in a stocking distribution, worse at night and "
        "aggravated by contact with the bedsheets, with amitriptyline 25 mg at night giving "
        "partial relief. Stocking-distribution loss of pin-prick and vibration to mid-shin. "
        "Diagnosed with a moderate non-diabetic sensory neuropathy alongside her epilepsy and "
        "post-poliomyelitis residual paralysis, a low vitamin B12 the likely contributor; "
        "amitriptyline titrated towards 50 mg and cyanocobalamin replacement started.",
    ("PT000163", 22):
        "Ryan attended the primary health centre for his routine rheumatoid arthritis review, "
        "seven months after the last rheumatology visit, with joint pain and stiffness unchanged, "
        "no new swelling, mouth ulcers, cough or breathlessness, and a gradually enlarging left "
        "scrotal swelling. Mild ulnar deviation, weight 115 kg, inflammatory markers modestly "
        "raised. Rheumatoid arthritis in low disease activity on methotrexate with an "
        "uncomplicated left hydrocele; methotrexate and folic acid continued weekly and a scrotal "
        "ultrasound arranged.",
    ("PT000178", 13):
        "Betty was seen in clinic with three weeks of burning upper abdominal discomfort worse "
        "after meals, with nausea and early fullness, no haematemesis, melaena or weight loss, and "
        "17 weeks pregnant by dates. Well nourished with normal observations. Diagnosed with "
        "moderate gastritis on her known chronic peptic ulcer disease, precipitated by irregular "
        "meals and recent anti-inflammatory use; a repeat H. pylori stool antigen ordered and "
        "omeprazole 20 mg daily for four weeks started.",
    ("PT000180", 8):
        "Friday returned to clinic to review the investigations taken a week earlier, the throat "
        "pain having begun about a week before with fever and painful swallowing and no cough, "
        "runny nose or rash, and asking what the results meant. Temperature 38.4 °C with "
        "erythematous exudative tonsils, a raised ASO titre and a raised white count. Confirmed "
        "group A streptococcal pharyngitis rather than a viral sore throat; "
        "phenoxymethylpenicillin four times daily for 10 days with paracetamol, and the "
        "importance of completing the course to prevent rheumatic fever explained.",
    ("PT000183", 21):
        "Gift was seen in clinic reporting that over two months her legs had grown progressively "
        "more rigid, with a dull ache around both knees worse on walking that was making her work "
        "as a hairdresser increasingly difficult, and no new weakness or bladder change. Spastic "
        "diplegia on examination, weight 85.0 kg. Spastic diplegic cerebral palsy with worsening "
        "lower-limb spasticity and musculoskeletal pain on a background of hypertension, obesity, "
        "chronic kidney disease and type 2 diabetes; baclofen 10 mg three times daily continued, "
        "paracetamol for three days and the physiotherapy schedule maintained.",
    ("PT000185", 10):
        "Refilwe was seen at the primary health centre with four weeks of flat white proglottids in "
        "her stool, mild intermittent abdominal discomfort and an increased appetite, denying "
        "headaches, seizures, skin nodules, nausea or vomiting. Well-appearing with a soft "
        "non-tender abdomen, and stool microscopy showing Taenia eggs. Diagnosed with mild "
        "intestinal taeniasis and no evidence of cysticercosis; a single 600 mg dose of "
        "praziquantel, with the stool to be repeated in 2 weeks if symptoms persist.",
    ("PT000198", 8):
        "Faridah came to the emergency department with a recurrence of fever to 39 °C, chills, a "
        "throbbing headache and reduced appetite, the first pack of artemether-lumefantrine three "
        "months earlier having run out after two days because of the cost. Temperature 39.3 °C "
        "with mild anaemia. Diagnosed with uncomplicated falciparum malaria, the re-presentation "
        "owing to incomplete treatment; a full three-day course of artemether-lumefantrine taken "
        "with a fatty meal, and the importance of finishing it explained.",
    ("PT000199", 21):
        "Chipo was seen in clinic two months after an emergency admission with an acute severe "
        "asthma exacerbation, reporting a gradual increase in leg stiffness over two months with "
        "knee pain and more difficulty walking. Spastic diplegia with weight up from 85 to 92 kg. "
        "Spastic diplegic cerebral palsy, neurologically stable but with progressing lower-limb "
        "contractures limiting function, alongside hypertension, type 2 diabetes, dyslipidaemia "
        "and obesity; baclofen continued, paracetamol for three days and a physiotherapy referral.",
    ("PT000209", 19):
        "Rahel came to the emergency department saying it felt like the same severe headache and "
        "blurred vision she had when she ran out of her blood pressure tablets before, constant "
        "for two days, with no chest pain, breathlessness or weakness. Blood pressure 186/122 mmHg "
        "with no focal neurological deficit. Diagnosed with hypertensive urgency on her chronic "
        "hypertension, stage 5 chronic kidney disease and chronic heart failure; admitted for "
        "controlled reduction with oral antihypertensives over 24 to 48 hours, watching for "
        "end-organ injury.",
    ("PT000212", 8):
        "Blessing's mother brought her to clinic with two days of fever, general weakness, diffuse "
        "body aches and fatigue that had kept her from school, with no cough, urinary symptoms, "
        "rash or neck stiffness. Temperature 38.6 °C, pulse 98/min, weight 32.7 kg. Diagnosed with "
        "a moderate acute undifferentiated febrile illness, most consistent with a self-limiting "
        "viral infection; paracetamol 480 mg four times daily for three days, plenty of fluids and "
        "a return if the fever persists.",
    ("PT000223", 13):
        "Yakubu attended for interval review 21 months after his emergency admission with "
        "HIV-related illness, reporting a gradual decline in appetite over recent weeks and about "
        "2 kg of weight loss, with no fever, cough, diarrhoea or oral lesions. CD4 145 cells/µL "
        "and a viral load of 82,000 copies/mL. Assessed as HIV with suspected antiretroviral "
        "treatment failure, virological failure and opportunistic infection among the "
        "differentials for the weight loss; switched to tenofovir alafenamide, lamivudine and "
        "dolutegravir.",
    ("PT000237", 13):
        "Winnie came to the emergency department with four days of fever and chills, headache, "
        "muscle aches and reduced appetite, denying vomiting, dark urine, confusion or respiratory "
        "distress, and asking about her laboratory results. Temperature 39.1 °C with mild anaemia "
        "and no danger signs. Diagnosed with uncomplicated Plasmodium falciparum malaria; "
        "artemether-lumefantrine twice daily for three days with each dose taken with a fatty "
        "meal, fluids maintained and paracetamol for the fever.",
    ("PT000239", 17):
        "Nthabiseng came to the emergency department, speaking through an interpreter, with three "
        "days of high fever and rigours, sharp right-sided back pain, nausea, repeated vomiting "
        "and burning on passing urine, unable to keep fluids down. Blood pressure 76/49 mmHg, "
        "temperature 39.4 °C, with pyuria and a heavy growth of E. coli from urine and blood. "
        "Diagnosed with acute pyelonephritis complicated by sepsis; admitted for intravenous "
        "ceftriaxone 2 g daily for seven days with fluid resuscitation and close monitoring.",
    ("PT000243", 10):
        "Eden came to the emergency department with a sudden high temperature and chills, "
        "right-sided flank pain, nausea, one episode of vomiting and burning on passing urine "
        "beginning the day before, the pain constant and worse on movement, with her husband and "
        "mother urging her to stay for observation. Blood pressure 74/49 mmHg, temperature "
        "39.2 °C, marked right renal angle tenderness, and E. coli from urine and blood. Diagnosed "
        "with right-sided acute pyelonephritis with sepsis; ceftriaxone 2 g daily for 7 days with "
        "intravenous paracetamol and saline.",
    ("PT000248", 8):
        "Josephine attended clinic for her scheduled follow-up reporting three weeks of feeling "
        "persistently low, having lost interest in her usual activities, sleeping excessively and "
        "feeling fatigued, with her movements and thoughts slowed but no suicidal thoughts. Normal "
        "observations, weight 70.0 kg. Assessed as a moderate depressive episode of her known "
        "bipolar affective disorder; quetiapine 300 mg daily continued after titration from 50 mg, "
        "with lamotrigine 25 mg daily titrating slowly towards 200 mg.",
    ("PT000255", 16):
        "Kofi's daughter brought him to clinic reporting that for six weeks he had been unable to "
        "achieve or sustain an erection adequate for intercourse, with fewer early morning "
        "erections, no chest pain or breathlessness and no nitrate medication. Normal "
        "observations, weight 69.3 kg. Diagnosed with moderate erectile dysfunction on "
        "long-standing hypertension, chronic kidney disease, chronic heart failure, osteoarthritis "
        "and chronic liver disease; sildenafil 50 mg as needed an hour before activity, at most "
        "once a day, with cardiovascular risk reduction reinforced.",
    ("PT000257", 13):
        "Kelly was seen in clinic reporting that over the past year her periods had become "
        "infrequent, now every two to three months and lighter, with nothing to suggest pregnancy, "
        "galactorrhoea, vasomotor symptoms, weight loss, intense exercise or visual change. "
        "Afebrile with normal observations, and an ultrasound morphology and raised LH/FSH ratio. "
        "Diagnosed with oligomenorrhoea secondary to probable polycystic ovarian syndrome, thyroid "
        "function and prolactin normal; lifestyle counselling on weight, diet and regular moderate "
        "exercise.",
    ("PT000258", 10):
        "Uche was seen in clinic with the left-sided nasal blockage and occasional blood-tinged "
        "discharge persisting since the last assessment, along with constant fullness in the left "
        "ear and a neck swelling unchanged in size, denying fever, night sweats, weight loss or "
        "visual change. Weight 77.1 kg. Nasopharyngeal carcinoma now staged as locally advanced "
        "with parapharyngeal extension, skull-base erosion and bilateral cervical nodal "
        "involvement; urgent oncology referral for definitive chemoradiotherapy and presentation "
        "at the multidisciplinary tumour board.",
    ("PT000261", 20):
        "Grace was seen in clinic, speaking through an interpreter, reporting a month of reduced "
        "appetite and about 2 kg of unintentional weight loss, denying chest pain, breathlessness, "
        "leg pain, muscle aches or new skin changes, and continuing her medicines and a low-fat "
        "diet. Weight 70.0 kg, BMI 27.0 kg/m². Mixed dyslipidaemia of moderate severity with total "
        "cholesterol, LDL and triglycerides still raised and HDL low despite confirmed adherence "
        "to atorvastatin 20 mg; atorvastatin continued and the advice on saturated fat and refined "
        "carbohydrate reinforced.",
    ("PT000265", 10):
        "Andre was seen in clinic with six weeks of persistent aching in both feet, worse after "
        "dark, with tingling and patches of reduced feeling, denying open sores, leg weakness or "
        "bladder and bowel change, and noting a modest fall in appetite. Stocking-distribution "
        "loss of vibration. Diagnosed with moderate diabetic peripheral neuropathy from "
        "suboptimally controlled type 1 diabetes, a random glucose of 19.1 mmol/L and HbA1c 9.8 %, "
        "with no B12 deficiency or renal contribution; amitriptyline 10 mg at night titrating to "
        "25 mg over 4 weeks, and insulin glargine 10 units daily with dose-adjustment teaching.",
    ("PT000265", 15):
        "Andre attended with his partner, who reported that they had kept trying to conceive since "
        "the visit 12 months earlier with regular unprotected intercourse and no pregnancy, and he "
        "denied new pelvic pain, testicular swelling, urinary symptoms or recent sexually "
        "transmitted infection. Weight 80.0 kg, BMI 24. Infertility under evaluation beyond 12 "
        "months in a couple whose male partner has type 1 diabetes and chronic kidney disease, "
        "with no new genital pathology; a semen analysis arranged with FSH, LH and testosterone, "
        "to be repeated in 4 weeks if abnormal.",
    ("PT000281", 19):
        "Mercy was brought to the emergency department about six hours after a sudden loss of "
        "strength down her right side with facial droop and slurred speech, denying head injury, "
        "falls or anticoagulant use. GCS 9 with a dense right-sided deficit. Diagnosed with an "
        "acute large-territory ischaemic stroke of the left middle cerebral artery with "
        "significant cerebral oedema, needing close monitoring and possible neurosurgery, "
        "alongside marked dyslipidaemia; aspirin 300 mg daily for 14 days then clopidogrel "
        "long-term, with atorvastatin 40 mg.",
    ("PT000298", 5):
        "Faith was seen in clinic four weeks after an emergency admission with tuberculous "
        "lymphadenitis, reporting persistent repetitions and blocks in her speech that had led her "
        "to avoid speaking in lectures and at her part-time work for the past three years. Normal "
        "observations. Diagnosed with a mild childhood-onset fluency disorder still causing "
        "functional limitation in her education, on a background of chronic hepatitis C and HIV; "
        "referred to speech and language therapy for fluency-shaping techniques, with classroom "
        "and workplace adjustments advised to reduce time pressure.",
    ("PT000301", 23):
        "Hassan's son brought him to clinic reporting a week of cloudy, foul-smelling urine and "
        "burning during catheterisation, with faint reddening over the sacrum, and no fever, "
        "chills, new arm weakness or headache. Normal observations, weight 68.0 kg. Chronic "
        "traumatic paraplegia with new laboratory evidence of a urinary tract infection and mild "
        "sacral skin irritation, on a background of chronic heart failure and atrial fibrillation; "
        "baclofen continued and the clean intermittent catheterisation schedule maintained every "
        "four to six hours with sterile technique emphasised.",
    ("PT000320", 8):
        "Adewale's mother brought him to clinic concerned that her 14-month-old son had been "
        "feverish for two days with a mild runny nose, still feeding well, drinking from the cup "
        "and nursing, with no vomiting, diarrhoea, seizures or reduced responsiveness. Temperature "
        "38.4 °C, alert and playful, weight 10.4 kg and stable, malaria test negative. Fever in a "
        "young child with no IMCI danger signs and no identifiable bacterial focus; paracetamol "
        "160 mg four times daily for 3 days, breastfeeding continued with extra fluids, and the "
        "danger signs explained to his mother.",
    ("PT000321", 22):
        "Zaituni's younger sibling brought her to clinic reporting about six weeks of "
        "light-headedness and unsteadiness on standing, worst in the mornings and after meals, "
        "with two near-falls but no chest pain or melaena. Blood pressure 106/69 mmHg with the "
        "orthostatic drop reproduced and dizziness on standing, dry mucous membranes, weight "
        "85.0 kg. Mild orthostatic hypotension on long-standing hypertension treated with multiple "
        "agents, type 2 diabetes, dyslipidaemia and obesity; fludrocortisone 100 µg daily "
        "continued, with liberal salt and fluids, rising slowly and compression stockings.",
    ("PT000329", 12):
        "Blessing, a hairdresser, was seen in clinic with four weeks of intensely itchy "
        "ring-shaped erythematous patches on her trunk and inner thighs, denying fever, nail "
        "changes or scalp involvement, and mentioning that the clinic is about five kilometres "
        "from her home. Weight 67.8 kg with normal observations. Diagnosed with moderate tinea "
        "corporis on a background of stable chronic heart failure; clotrimazole 1 % cream twice "
        "daily for four weeks, applied after bathing to clean dry skin.",
    ("PT000329", 13):
        "Blessing was seen in clinic with two days of runny nose, sore throat, frequent sneezing "
        "and a mild cough with low-grade fever, which she said felt like a cold she had some "
        "months earlier, and she denied breathlessness. Temperature 37.9 °C with a congested nasal "
        "mucosa and clear discharge. Diagnosed with a moderate acute viral upper respiratory tract "
        "infection on a background of chronic heart failure, with no danger signs; paracetamol "
        "six-hourly for 3 days, rest, extra fluids, warm saline nasal drops and honey for the "
        "cough.",
    ("PT000331", 4):
        "Rafiatou returned to clinic to review her right-hand symptoms once the laboratory "
        "investigations were back, reporting that the tingling and occasional numbness in the "
        "thumb, index and middle fingers persisted, especially at night, and that shaking the hand "
        "still gave temporary relief. Positive provocation tests with a median nerve sensory "
        "pattern. Diagnosed with mild carpal tunnel syndrome of the right hand, stable alongside "
        "her known epilepsy; ibuprofen 400 mg three times daily for 10 days, a neutral night-wrist "
        "splint for six weeks, and advice on hand posture and avoiding repetitive strain.",
    ("PT000344", 11):
        "Adaugo attended for follow-up once the requested investigations were back, reporting "
        "persistent cravings for tramadol with restlessness, sweating and yawning whenever she "
        "tried to cut down, and denying seizures or injecting. Anxious but alert and oriented, "
        "with mildly dilated pupils. Tramadol use disorder, a moderate chronic disorder with acute "
        "decompensation showing as withdrawal, liver function normal and HIV non-reactive with "
        "urine tramadol positive; the findings were reviewed with her and pharmacological support "
        "started.",
    ("PT000363", 13):
        "Femi presented again with about six weeks of recurrent painless visible haematuria with "
        "clots, increased urinary frequency and dull pelvic discomfort, denying weight loss, fever "
        "or dysuria, and confirming he had taken the single dose of praziquantel prescribed at the "
        "last visit. Pale, with a mobile mass again palpable on the posterior bladder wall. "
        "Persistent schistosomiasis-associated squamous cell carcinoma of the bladder, with "
        "anaemia of chronic disease at 9.0 g/dL and mild hyponatraemia; investigations repeated to "
        "assess progression and optimise him before surgery.",
    ("PT000370", 17):
        "Winnie's mother brought her to clinic with three days of frequent cough, high temperature "
        "and faster breathing, saying she was still drinking, had had no convulsions and stayed "
        "awake and interactive. Temperature 38.6 °C, respiratory rate 41/min above the IMCI "
        "cut-off with no lower chest indrawing, weight 12.3 kg, malaria test negative. Diagnosed "
        "with moderate pneumonia in a child; amoxicillin twice daily for 5 days with paracetamol "
        "for 3 days, normal feeding continued and the breathing to be watched.",
    ("PT000410", 9):
        "Oladipo, a retired civil servant, was seen in clinic with about two months of recurrent "
        "light-headedness on rising from sitting or lying, worst in the early morning and after "
        "meals, and two near-falls. Seated blood pressure 101/64 mmHg with the postural fall "
        "reproducing his symptoms, weight 68 kg. Diagnosed with moderate orthostatic hypotension "
        "on a background of glaucoma, type 2 diabetes and hypertension; fludrocortisone 100 µg "
        "daily continued and reviewed at each visit, with the evening antihypertensive dose to be "
        "reduced.",
    ("PT000411", 12):
        "Yonas returned to clinic to review the investigations done after his recent low-grade "
        "fever, reporting that the temperature spikes had settled over two days and that he felt "
        "only mild fatigue, denying cough, dysuria, night sweats, weight loss or rash. Temperature "
        "37.9 °C with no lymphadenopathy or rash and a clear chest. Fever of unestablished cause, "
        "apparently self-limited with normal investigations and malaria excluded, and no red-flag "
        "features; paracetamol completed, the temperature to be recorded twice daily and prompt "
        "review if any red flag appears.",
    ("PT000417", 18):
        "Peter's adult son brought him to clinic reporting continued light-headedness and "
        "unsteadiness on standing, particularly in the mornings and after meals, with two recent "
        "near-falls and no chest pain, fever, loss of consciousness, vomiting, diarrhoea or "
        "melaena, and asked about obtaining a prosthesis. Sitting blood pressure 107/69 mmHg with "
        "the orthostatic measurement reproducing it, weight 73 kg. Mild orthostatic hypotension on "
        "hypertension and chronic kidney disease, with volume depletion, the antihypertensives and "
        "possible diabetic autonomic neuropathy contributing; fludrocortisone continued and the "
        "evening antihypertensive dose to be reduced where feasible.",
    ("PT000420", 10):
        "Victoria, on dialysis for chronic kidney disease and with type 2 diabetes and "
        "hypertension, came to the emergency department with 24 hours of severe nausea, vomiting "
        "and abdominal pain, excessive thirst, polyuria and deep rapid breathing. Dehydrated and "
        "drowsy but arousable, respiratory rate 25/min, pH 7.12 with a bicarbonate of 6 mmol/L, "
        "glucose 38.2 mmol/L and β-hydroxybutyrate 7.8 mmol/L. Severe diabetic ketoacidosis "
        "precipitated by a missed insulin dose; hourly capillary glucose and ketones, with the "
        "blood gas repeated after each fluid bolus and insulin titration.",
    ("PT000420", 9):
        "Victoria came to the emergency department with two days of markedly reduced urine output, "
        "progressive leg and abdominal oedema, nausea and poor appetite, feeling weaker and eating "
        "little, denying chest pain, breathlessness or fever, and recognising the episode from "
        "before. Weight 62.1 kg, creatinine 1176 µmol/L and urea 16 mmol/L. Severe acute kidney "
        "injury requiring dialysis, with hyperkalaemia, uraemia and fluid overload on her chronic "
        "kidney disease, likely precipitated by volume depletion and anti-inflammatory use; "
        "calcium gluconate given, with insulin and dextrose to shift the potassium.",
    ("PT000424", 14):
        "Success explained, through a translation from Pidgin, that over the past three months she "
        "had been drinking alcohol and smoking cannabis with friends at weekend gatherings because "
        "she felt pressed to belong, describing the use as occasional rather than daily and "
        "reporting no cravings. Normal observations. Assessed as moderate adolescent substance "
        "experimentation under peer influence, still experimental with no evidence of dependence "
        "and her concurrent use of bitter-leaf tea noted; a confidential brief intervention on "
        "refusal skills, alternative social activities and school attendance.",
    ("PT000437", 11):
        "Grace was brought in by her husband with breathlessness now present even at rest, "
        "constant fatigue, a markedly reduced appetite, increasing abdominal distension and "
        "swelling of both legs. Marked muscle wasting with a raised jugular venous pressure, "
        "weight 92 kg, BMI 40.2 kg/m², and renal function and electrolytes stable since the last "
        "visit. Advanced heart failure, NYHA class IV, under palliative symptom management with a "
        "moderate decompensation, her recurrent depressive disorder stable; furosemide 80 mg twice "
        "daily and morphine continued, with comfort, nutrition and avoiding admission the aims.",
    ("PT000456", 9):
        "James attended for follow-up of the cholera diagnosed eight months earlier, reporting a "
        "week of continuing diarrhoea at four to five watery stools a day, less profuse than at "
        "first, with mild leg cramps, no blood in the stool or fever, and adequate urine output. "
        "Restless with sunken eyes, a slow skin pinch and a weak radial pulse. Ongoing cholera "
        "with moderate dehydration alongside his post-stroke disability and hypertension, with "
        "mild hyponatraemia, hypokalaemia and hypochloraemia; oral rehydration salts continued, "
        "electrolytes monitored daily and potassium supplementation considered.",
    ("PT000463", 13):
        "Naomi was seen in clinic with four weeks of persistent low mood, anhedonia, longer sleep "
        "and reduced energy, describing herself as withdrawn, and reporting past episodes of "
        "elevated mood with a reduced need for sleep but no current manic or psychotic symptoms. "
        "Subdued with mild psychomotor slowing, weight 57.3 kg. Bipolar affective disorder, "
        "current episode depressed, of moderate severity, with satisfactory adherence to "
        "quetiapine and levetiracetam and no metabolic or haematological abnormality; quetiapine "
        "300 mg daily continued as maintenance, with a regular sleep-wake schedule, activity "
        "pacing and a relapse-prevention plan.",
    ("PT000473", 9):
        "Tobi was seen in clinic reporting that his bilateral hearing difficulty and constant "
        "tinnitus had persisted for three years after prolonged exposure to loud machinery at "
        "work, and that it still interfered with hearing client feedback and the music he designs "
        "to. Clear external canals with intact tympanic membranes and a positive Rinne test. "
        "Stable noise-induced sensorineural hearing loss with his chronic plaque psoriasis also "
        "stable, presbyacusis unlikely at 30 and no ototoxic exposure reported; pure-tone "
        "audiometry and speech-in-noise testing arranged within two weeks to decide the hearing "
        "aid and earmould.",
    ("PT000485", 11):
        "Victor came unscheduled to clinic reporting that his night-time cough had risen to three "
        "or four nights a week and that he had used his salbutamol reliever almost daily for a "
        "fortnight, denying fever, chest pain or recent infection, and feeling his inhaler "
        "technique was still poor. Chest clear at rest with a peak expiratory flow of 78 % of "
        "predicted. Persistent asthma, partly controlled, with a moderate exacerbation from poor "
        "inhaler technique and more frequent symptoms; beclometasone and salbutamol continued, "
        "with the technique demonstrated and rehearsed through a spacer.",
    ("PT000487", 11):
        "Etienne was seen in clinic reporting that over recent weeks his difficulty swallowing had "
        "become more marked, even soft foods now provoking coughing and occasional choking, and "
        "that he believed he had lost further weight, denying haematemesis. Weight 77 kg with "
        "normal observations. Locally advanced oesophageal squamous cell carcinoma that is "
        "progressing, shown by worsening dysphagia and further weight loss, with anaemia of "
        "chronic disease and a bereavement he is working through; a high-energy liquid diet "
        "advised with solids avoided and the head kept elevated, and an oncology referral "
        "arranged.",
    ("PT000492", 11):
        "Blessing was seen in clinic with four days of intermittent fever and chills, a frontal "
        "headache, generalised body aches and reduced appetite, denying convulsions, confusion, "
        "dark urine, breathlessness or inability to drink, and she asked how to use an "
        "insecticide-treated bed net. Temperature 38.4 °C, mildly pale conjunctivae, fully alert "
        "and oriented. Uncomplicated Plasmodium falciparum malaria on a positive rapid test with "
        "no danger signs, with mild anaemia at 10.0 g/dL; artemether-lumefantrine twice daily for "
        "3 days with paracetamol, and the bed net explained.",
    ("PT000494", 10):
        "Roseline, a retired teacher, returned for routine review of her bipolar disorder "
        "reporting two weeks of feeling unusually sad, having lost interest in her usual "
        "activities, sleeping more and feeling fatigued, with no period of elevated mood. Weight "
        "65 kg with normal observations and investigations unchanged from prior visits. A moderate "
        "depressive phase of her known bipolar disorder with no new medical contributor; quetiapine "
        "300 mg and lamotrigine 25 mg daily maintained with the slow titration already under way, "
        "and thyroid function monitored.",
    ("PT000499", 6):
        "Abigail's parent brought her to the emergency department with about six hours of crampy "
        "lower abdominal pain and nausea, no vomiting or haematemesis, and no fever or dysuria, "
        "the pain unchanged since onset. Pulse 110/min with marked lower quadrant tenderness and "
        "guarding, unable to lie still; haemoglobin 12.0 g/dL, white count 8.9, urinalysis and "
        "abdominal-pelvic ultrasound unremarkable. Severe acute abdominal pain under evaluation "
        "with appendicitis, gynaecological and urological causes among the differentials and no "
        "red-flag findings, on a background of a congenital venous malformation.",
    ("PT000681", 3):
        "Hanna returned for her scheduled asthma review six months after the previous visit, "
        "reporting a similar pattern of nocturnal cough and frequent reliever use. Chest clear at "
        "rest with a peak expiratory flow of 78 % of predicted, weight up to 73.1 kg (BMI "
        "29.2 kg/m²) and inhaler technique still poorly coordinated. Persistent asthma, partly "
        "controlled, the partial control owing to inadequate inhaler technique and continuing "
        "exposure to dust and occasional smoke; beclometasone and salbutamol continued, with the "
        "technique re-taught through a spacer and a return demonstration arranged.",
    ("EV000168", 8):
        "Udo was seen in clinic with five days of intermittent fever, chills, headache, "
        "generalised body aches and reduced appetite, which he said mirrored a malaria episode "
        "about 12 months earlier that oral antimalarials had cleared, and he denied convulsions or "
        "confusion. Temperature 38.7 °C, mildly pale, fully alert and not jaundiced. Moderate "
        "uncomplicated falciparum malaria on a positive rapid test with no danger signs; "
        "artemether-lumefantrine twice daily for 3 days with paracetamol, taken with a fatty meal "
        "and fluids maintained.",
    ("EV000168", 10):
        "Udo presented again with a five-day history of fever and chills, headache, generalised "
        "aches and reduced appetite, denying seizures, altered mental state, dark urine or "
        "breathlessness, and continuing to drink a locally prepared bitter-leaf decoction for "
        "relief. Temperature 38.6 °C, mildly pale, weight 75.7 kg. Moderate uncomplicated "
        "falciparum malaria on a positive rapid test with mild anaemia at 11.6 g/dL; "
        "artemether-lumefantrine continued twice daily for 3 days with paracetamol, and the "
        "bitter-leaf decoction discussed with him.",
    ("EV000172", 14):
        "Adhiambo's adult daughter brought her to clinic reporting six weeks of burning, prickling "
        "and numbness in both feet in a stocking distribution, worse at night and interfering with "
        "walking and standing to prepare meals. Weight 83.2 kg with the foot examination "
        "confirming the sensory pattern, and a raised random glucose and HbA1c. Mild diabetic "
        "peripheral neuropathy on a background of type 2 diabetes, recurrent depressive disorder, "
        "obesity and chronic pancreatitis, with suboptimal glycaemic control; amitriptyline 10 mg "
        "at night titrating to 25 mg over four weeks, metformin 1000 mg twice daily with adherence "
        "emphasised, and daily foot care taught.",
    ("EV000299", 2):
        "Hirut, a mechanic, came to the emergency department after a road traffic crash earlier "
        "that day with sharp pain in the left lower leg and a piece of bone protruding through a "
        "wound on the anterior shin, the wound contaminated with dust and small stones. "
        "Observations stable with palpable distal pulses and intact sensation, and soft-tissue gas "
        "on imaging. Gustilo type II open tibial shaft fracture with no significant vascular "
        "injury; the wound irrigated copiously with saline, covered and splinted, and theatre "
        "arranged for formal debridement and definitive fixation.",
    ("EV000310", 2):
        "Marie-Claire was seen in clinic two months after delivery with persistent crying spells, "
        "low mood and a sense of being overwhelmed caring for her newborn, her sleep fragmented "
        "even when the infant slept and a constant anxiety present for about six weeks since the "
        "birth, with no thoughts of harm. Tearful with a depressed affect, cooperative and fully "
        "oriented, weight 48.9 kg. Mild postpartum depression without psychosis, the baseline full "
        "blood count and thyroid function excluding another cause; sertraline 50 mg daily started, "
        "to continue at least six months after remission, with review in 7 days.",
    ("EV000335", 5):
        "Kiplangat came to the emergency department about 30 minutes after a knife stab to the "
        "left chest, with sharp left-sided chest pain and mild breathlessness, and worried about "
        "the cost of the antibiotics and analgesia he would need. Blood pressure 101/64 mmHg, "
        "saturations 94 % on air, with a 2 cm wound at the left fifth intercostal space. "
        "Penetrating chest wound with a haemopneumothorax, haemodynamically stable but needing "
        "drainage, on a background of hypertension and type 2 diabetes; a left intercostal chest "
        "drain inserted with a repeat chest X-ray at 12 hours, and ceftriaxone 2 g daily for "
        "7 days.",
    ("EV000336", 2):
        "Zanele came to the emergency department reporting two days in which she had become unable "
        "to bear weight on either leg, from an initial unsteadiness to being unable to stand "
        "without help, denying head injury, fever, back pain, bladder or bowel dysfunction, facial "
        "weakness or slurred speech. Symmetric reduced power in both lower limbs with absent ankle "
        "reflexes. Acute inability to walk under evaluation, a neurological emergency pending "
        "further work-up; admitted for urgent neurological assessment, lumbar puncture and spinal "
        "imaging, with serial vital capacity and swallow checks.",
}


def settled(patient: Dict[str, Any], encounters: List[Dict[str, Any]],
            record: Dict[str, Any]) -> Dict[str, int]:
    """Give one record's copied summaries their own visits' stories, in place.

    Args:
        patient: The patient, whose timeline is corrected in place.
        encounters: Their visits, read for which event each one is.
        record: Their conversations, which quote the summaries.

    Returns:
        How many summaries were written.
    """
    counted: Dict[str, int] = {}
    for encounter in encounters:
        reads = AS_ITS_OWN_NOTE_READS.get((patient["mrn_no"], the_event_index_of(encounter)))
        if not reads:
            continue
        entry = the_entry_for(patient, the_event_index_of(encounter))
        was = str(entry.get("encounter_summary") or "")
        if not was or was == reads:
            continue
        entry["encounter_summary"] = reads
        said_everywhere(record, ((was, reads),))
        counted["a visit telling its own story"] = counted.get(
            "a visit telling its own story", 0) + 1
    return counted


def _cohort(cohort: str, dry_run: bool) -> Dict[str, int]:
    """Give one cohort's copied summaries their own visits' stories."""
    patients_file, emr_file, seed_file = COHORT_FILES[cohort]
    patients = json.loads((DATA_DIR / patients_file).read_text(encoding="utf-8"))
    emr = json.loads((DATA_DIR / emr_file).read_text(encoding="utf-8"))
    seeds = json.loads((DATA_DIR / seed_file).read_text(encoding="utf-8"))
    counted: Dict[str, int] = {}
    for patient in patients:
        mrn = patient["mrn_no"]
        for correction, how_many in settled(patient, emr.get(mrn) or [],
                                            seeds.get(mrn) or {}).items():
            counted[correction] = counted.get(correction, 0) + how_many
    if not dry_run:
        for path, held in ((patients_file, patients), (seed_file, seeds)):
            write(DATA_DIR / path, held)
    return counted


def main() -> None:
    """Let each visit tell its own story."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    arguments = parser.parse_args()
    print(json.dumps({cohort: _cohort(cohort, arguments.dry_run) for cohort in COHORT_FILES},
                     indent=1))


if __name__ == "__main__":
    main()

"""Event definitions as groups of MedDRA preferred terms (PTs), as reported in FAERS.

The four OMOP reference-set outcomes are defined narrowly, close to the corresponding MedDRA
Standardised MedDRA Queries (narrow scope), using only PTs that occur in the extracted data.
MedDRA itself is licensed; FAERS publishes the PT text of each report, which is what is used here.
"""

# OMOP reference set (Ryan et al. 2013) outcome name -> outcome key used in this repository.
REFERENCE_OUTCOMES = {
    "OMOP Acute Liver Failure 1": "acute_liver_injury",
    "OMOP Acute Renal Failure 1": "acute_kidney_injury",
    "OMOP Acute myocardial Infarction  1": "acute_myocardial_infarction",
    "HOI Upper GI #3": "upper_gi_bleeding",
}

OUTCOME_PTS: dict[str, list[str]] = {
    "acute_liver_injury": [
        "Acute hepatic failure", "Hepatic failure", "Acute on chronic liver failure",
        "Drug-induced liver injury", "Liver injury", "Hepatotoxicity", "Hepatocellular injury",
        "Mixed liver injury", "Cholestatic liver injury", "Hepatitis acute", "Hepatitis fulminant",
        "Hepatic necrosis",
    ],
    "acute_kidney_injury": [
        "Acute kidney injury", "Renal failure", "Renal injury", "Renal tubular necrosis",
        "Renal tubular injury", "Nephropathy toxic", "Prerenal failure", "Anuria", "Oliguria",
    ],
    "acute_myocardial_infarction": [
        "Acute myocardial infarction", "Myocardial infarction", "Silent myocardial infarction",
    ],
    "upper_gi_bleeding": [
        "Upper gastrointestinal haemorrhage", "Gastric haemorrhage", "Gastric ulcer haemorrhage",
        "Duodenal ulcer haemorrhage", "Peptic ulcer haemorrhage", "Oesophageal haemorrhage",
        "Gastrooesophageal haemorrhage", "Gastritis haemorrhagic", "Haematemesis", "Melaena",
    ],
    # GLP-1 receptor agonist case study: events named in labels, regulatory reviews or
    # recent safety communications.
    "pancreatitis": ["Pancreatitis", "Pancreatitis acute", "Pancreatitis necrotising"],
    "impaired_gastric_emptying": ["Impaired gastric emptying", "Diabetic gastroparesis"],
    "intestinal_obstruction": [
        "Intestinal obstruction", "Small intestinal obstruction", "Large intestinal obstruction",
        "Ileus", "Ileus paralytic", "Subileus",
    ],
    "gallbladder_disease": ["Cholelithiasis", "Cholecystitis", "Cholecystitis acute"],
    "optic_ischaemic_neuropathy": ["Optic ischaemic neuropathy"],
    "suicidality": ["Suicidal ideation", "Suicide attempt", "Completed suicide"],
    "thyroid_cancer": ["Thyroid cancer", "Medullary thyroid cancer", "Papillary thyroid cancer"],
}

OUTCOME_LABELS = {
    "acute_liver_injury": "Acute liver injury",
    "acute_kidney_injury": "Acute kidney injury",
    "acute_myocardial_infarction": "Acute myocardial infarction",
    "upper_gi_bleeding": "Upper GI bleeding",
    "pancreatitis": "Pancreatitis",
    "impaired_gastric_emptying": "Impaired gastric emptying",
    "intestinal_obstruction": "Intestinal obstruction / ileus",
    "gallbladder_disease": "Gallbladder disease",
    "optic_ischaemic_neuropathy": "Optic ischaemic neuropathy (NAION)",
    "suicidality": "Suicidal ideation / behaviour",
    "thyroid_cancer": "Thyroid cancer",
}

GLP1_RAS = ["semaglutide", "tirzepatide", "liraglutide", "dulaglutide", "exenatide"]
GLP1_OUTCOMES = ["pancreatitis", "impaired_gastric_emptying", "intestinal_obstruction",
                 "gallbladder_disease", "optic_ischaemic_neuropathy", "suicidality",
                 "thyroid_cancer"]


def outcome_pt_rows() -> list[tuple[str, str]]:
    return [(outcome, pt) for outcome, pts in OUTCOME_PTS.items() for pt in pts]

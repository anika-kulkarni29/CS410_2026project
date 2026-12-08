from index import tokenize

EXPANSION_WEIGHT = 0.5

SYNONYM_GROUPS = [
    # cardiovascular
    ["high blood pressure", "hypertension"],
    ["low blood pressure", "hypotension"],
    ["heart attack", "myocardial infarction"],
    ["stroke", "brain attack", "cerebrovascular"],
    ["chest pain", "angina"],
    ["irregular heartbeat", "arrhythmia", "atrial fibrillation"],
    ["heart failure", "congestive heart failure", "weak heart"],
    ["blood clot", "thrombosis", "embolism"],
    ["high cholesterol", "hyperlipidemia", "hypercholesterolemia", "lipids"],
    # metabolic / endocrine
    ["blood sugar", "sugar", "glucose"],
    ["sugar in urine", "glucose in urine", "glucosuria", "glycosuria"],
    ["blood in urine", "hematuria"],
    ["high blood sugar", "hyperglycemia"],
    ["low blood sugar", "hypoglycemia"],
    ["a1c", "hba1c", "hemoglobin a1c", "glycated hemoglobin"],
    ["underactive thyroid", "hypothyroidism"],
    ["overactive thyroid", "hyperthyroidism"],
    ["overweight", "obesity"],
    # kidney / urinary
    ["kidney", "renal"],
    ["kidney stones", "nephrolithiasis"],
    ["kidney function", "gfr", "glomerular filtration rate", "creatinine"],
    ["protein in urine", "proteinuria", "albuminuria"],
    ["bladder infection", "urinary tract infection", "uti", "cystitis"],
    # blood
    ["anemia", "low iron", "low hemoglobin", "low red blood cells"],
    ["white blood cells", "leukocytes", "wbc"],
    ["red blood cells", "erythrocytes", "rbc"],
    ["platelets", "thrombocytes"],
    ["blood test", "blood work", "lab test"],
    # digestive / liver
    ["heartburn", "acid reflux", "gerd", "gastroesophageal reflux"],
    ["stomach", "gastric"],
    ["stomach ache", "belly pain", "abdominal pain"],
    ["liver", "hepatic"],
    ["liver inflammation", "hepatitis"],
    ["gallstones", "cholelithiasis"],
    ["ibs", "irritable bowel syndrome"],
    ["ibd", "inflammatory bowel disease", "crohn", "ulcerative colitis"],
    ["celiac", "gluten intolerance"],
    ["loose stools", "diarrhea"],
    ["colon", "colorectal", "bowel"],
    # lungs
    ["lung", "pulmonary"],
    ["shortness of breath", "dyspnea", "breathlessness"],
    ["copd", "emphysema", "chronic bronchitis"],
    ["lung infection", "pneumonia"],
    ["flu", "influenza"],
    ["sleep apnea", "snoring"],
    # nervous system / mental health
    ["fainting", "syncope"],
    ["dizziness", "vertigo"],
    ["memory loss", "dementia", "alzheimer"],
    ["seizure", "epilepsy", "convulsion"],
    ["numbness", "tingling", "neuropathy"],
    ["trouble sleeping", "insomnia"],
    ["tiredness", "fatigue", "exhaustion"],
    # cancer
    ["cancer", "tumor", "malignancy", "neoplasm", "carcinoma"],
    ["lump", "mass", "nodule"],
    ["noncancerous", "benign"],
    ["spread", "metastasis", "metastatic"],
    ["mammogram", "breast cancer screening"],
    ["pap smear", "pap test", "cervical cancer screening"],
    ["psa", "prostate specific antigen"],
    # musculoskeletal / skin / senses
    ["bone loss", "thinning bones", "osteoporosis"],
    ["joint pain", "arthritis", "arthralgia"],
    ["gout", "uric acid"],
    ["swelling", "edema"],
    ["itching", "pruritus"],
    ["rash", "dermatitis"],
    ["shingles", "herpes zoster"],
    ["pink eye", "conjunctivitis"],
    ["hearing loss", "deafness"],
    ["cloudy lens", "cataract"],
    ["eye pressure", "glaucoma"],
    # genetics / general
    ["inherited", "hereditary", "runs in family", "genetic"],
    ["birth defect", "congenital"],
    ["outlook", "prognosis"],
    ["side effects", "adverse effects", "complications"],
]

# Pre-tokenise every phrase once.
_GROUPS = [[(p, tokenize(p)) for p in group] for group in SYNONYM_GROUPS]


def _contains(query_tokens: list[str], phrase_tokens: list[str]) -> bool:
    n = len(phrase_tokens)
    if n == 0:
        return False
    return any(query_tokens[i:i + n] == phrase_tokens for i in range(len(query_tokens) - n + 1))


def expand_query(query: str, weight: float = EXPANSION_WEIGHT):
    q_tokens = tokenize(query)
    terms: dict[str, float] = {}
    for t in q_tokens:
        terms[t] = terms.get(t, 0.0) + 1.0
    added = []
    for group in _GROUPS:
        if any(_contains(q_tokens, toks) for _, toks in group):
            for phrase, toks in group:
                if _contains(q_tokens, toks):
                    continue
                added.append(phrase)
                for t in toks:
                    if t not in terms:
                        terms[t] = weight
    return terms, added


def plain_terms(query: str) -> dict[str, float]:
    terms: dict[str, float] = {}
    for t in tokenize(query):
        terms[t] = terms.get(t, 0.0) + 1.0
    return terms

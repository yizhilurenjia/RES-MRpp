"""Structured EHR prompt reconstruction for Stage 1 Set-OPSD.

Constraints enforced:
1. Stage 1 focuses strictly on clinical reasoning (<think>) and accurate set
   prescribing (<answer>); NO DDI penalty or risk-boundary trade-off prompts.
2. Never reuses legacy `input` / `instruction` fields and never injects the
   593-drug vocabulary wall into prompts.
3. Reconstructs clean patient records from `curr_demographics`, `history_text`,
   `curr_note`, `history_drugs`, `curr_diagnosis`, and `curr_procedures`
   (parsing stringified Python lists safely via `ast.literal_eval`).
4. Uses canonical `<think>...</think><answer> Drug1; Drug2</answer>` with a
   single space after `<answer>` to prevent Llama-3 BPE `>` + initial-letter
   token merges across all 593 medications.
"""

from __future__ import annotations

import ast
import re
from typing import Any, Mapping, Sequence

FIXED_CHAT_DATE = "26 Jul 2024"

RECONCILED_STUDENT_SYSTEM_PROMPT = """You are an expert clinical pharmacotherapy assistant. Given a patient's structured electronic health record, determine the complete set of inpatient medications clinically indicated for the current admission.

Follow these strict output rules:
1. First, write concise 3-part clinical reasoning inside `<think>...</think>` organized as:
   1. Clinical Needs: Active diagnoses (persistent vs. new acute), procedures, documented allergies, and organ-system targets.
   2. Medication Plan: Reconcile `Medications on Admission (Reconciled to INN)` and recurrent prior therapies with newly required acute inpatient medications using standard generic names.
   3. Quick Check: Verify coverage of major clinical needs, remove duplicates, and order names alphabetically.
2. Immediately after `</think>`, output the final medication set inside `<answer> ...</answer>`:
   - Put a single space right after `<answer>`, separate unique standard generic medication names strictly with `; ` (semicolon + space), and sort them strictly in alphabetical order.
   - Include ONLY medication names inside `<answer> ...</answer>` (no dosages, routes, frequencies, bullet points, or commentary).
   - Output nothing before `<think>` and nothing after `</answer>`."""

RECONCILED_TEACHER_SYSTEM_PROMPT = """You are an expert clinical pharmacotherapy teacher. You are given a patient's structured electronic health record together with the verified target prescription sequence for this admission.

Follow these strict output rules:
1. Inside `<think>...</think>`, write concise 3-part clinical reasoning (`1. Clinical Needs`, `2. Medication Plan`, `3. Quick Check`) grounded strictly in the patient's diagnoses, procedures, allergies, reconciled admission medications, and prior visit history.
   - NEVER mention, quote, or allude to any "verified prescription", "reference list", "target sequence", or privileged hint—reason strictly from the clinical chart as if deriving the regimen from first principles.
2. Immediately after `</think>`, output `<answer> ...</answer>` containing the exact verified medication sequence in the exact order given, with a single space after `<answer>` and `; ` between medications.
3. Output nothing before `<think>` and nothing after `</answer>`."""

STUDENT_SYSTEM_PROMPT = """You are an expert clinical pharmacotherapy assistant. Given a patient's structured electronic health record, determine the complete set of inpatient medications clinically indicated for the current admission.

Follow these strict output rules:
1. First, write brief, high-density clinical reasoning (at most 120-150 words total; group by organ system rather than one sentence per drug) inside `<think>...</think>` organized as:
   1. Clinical Needs: Key active diagnoses, procedures, and organ-system treatment targets.
   2. Medication Plan: Indicated continuing home/prior medications and newly required acute therapies.
   3. Quick Check: Verify coverage of major clinical needs, remove duplicates, and order names alphabetically.
2. Immediately after `</think>`, output the final medication set inside `<answer> ...</answer>`:
   - Put a single space right after `<answer>`, separate unique medication names strictly with `; ` (semicolon + space), and sort them in alphabetical order.
   - Use standard generic medication names matching the naming style in `Previous Medications` (e.g., `Acetaminophen; D-glucose; Furosemide; Metoprolol; Potassium chloride; Salbutamol`).
   - Include ONLY medication names inside `<answer> ...</answer>` (no dosages, routes, frequencies, bullet points, or commentary).
   - Output nothing before `<think>` and nothing after `</answer>`."""

TEACHER_SYSTEM_PROMPT = """You are an expert clinical pharmacotherapy teacher. You are given a patient's structured electronic health record together with the verified target prescription sequence for this admission.

Follow these strict output rules:
1. Inside `<think>...</think>`, write brief, high-density 3-part clinical reasoning (`1. Clinical Needs`, `2. Medication Plan`, `3. Quick Check`, at most 120-150 words total, grouped concisely by organ system) grounded strictly in the patient's diagnoses, procedures, clinical notes, and prior medication history.
   - NEVER mention, quote, or allude to any "verified prescription", "reference list", "target sequence", or privileged hint—reason strictly from the clinical chart as if deriving the regimen from first principles.
2. Immediately after `</think>`, output `<answer> ...</answer>` containing the exact verified medication sequence in the exact order given, with a single space after `<answer>` and `; ` between medications.
3. Output nothing before `<think>` and nothing after `</answer>`."""


def parse_list_field(value: Any) -> list[str]:
    """Safely parse a list or stringified Python list into cleaned strings."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        raw_seq = value
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped.lower() == "none":
            return []
        try:
            parsed = ast.literal_eval(stripped)
            if isinstance(parsed, (list, tuple)):
                raw_seq = parsed
            else:
                raw_seq = [str(parsed)]
        except (ValueError, SyntaxError):
            raw_seq = [stripped]
    else:
        raw_seq = [str(value)]

    cleaned: list[str] = []
    for item in raw_seq:
        s = str(item).strip()
        if s:
            cleaned.append(s)
    return cleaned


def deduplicate_preserve_order(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        s = item.strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def extract_rag_soft_candidates(record: Mapping[str, Any]) -> list[str]:
    """Return sorted union `rag_positive U rag_negative` for optional soft reference."""
    pos = parse_list_field(record.get("rag_positive"))
    neg = parse_list_field(record.get("rag_negative"))
    return sorted(set(pos) | set(neg))


STATIC_US_TO_INN_MAP: dict[str, str] = {
    "aspirin": "Acetylsalicylic acid",
    "asa": "Acetylsalicylic acid",
    "ecotrin": "Acetylsalicylic acid",
    "albuterol": "Salbutamol",
    "albuterol sulfate": "Salbutamol",
    "proventil": "Salbutamol",
    "ventolin": "Salbutamol",
    "duoneb": "Ipratropium + Salbutamol",
    "combivent": "Ipratropium + Salbutamol",
    "atrovent": "Ipratropium",
    "advair": "Fluticasone propionate + Salmeterol",
    "fluticasone-salmeterol": "Fluticasone propionate + Salmeterol",
    "fluticasone": "Fluticasone propionate",
    "flovent": "Fluticasone propionate",
    "flonase": "Fluticasone propionate",
    "pulmicort": "Budesonide",
    "spiriva": "Tiotropium",
    "singulair": "Montelukast",
    "tylenol": "Acetaminophen",
    "apap": "Acetaminophen",
    "paracetamol": "Acetaminophen",
    "percocet": "Acetaminophen + Oxycodone",
    "lasix": "Furosemide",
    "torsemide": "Torasemide",
    "demadex": "Torasemide",
    "bumex": "Bumetanide",
    "hctz": "Hydrochlorothiazide",
    "microzide": "Hydrochlorothiazide",
    "coumadin": "Warfarin",
    "jantoven": "Warfarin",
    "plavix": "Clopidogrel",
    "aggrenox": "Acetylsalicylic acid + Dipyridamole",
    "protonix": "Pantoprazole",
    "prilosec": "Omeprazole",
    "nexium": "Esomeprazole",
    "prevacid": "Lansoprazole",
    "pepcid": "Famotidine",
    "zantac": "Ranitidine",
    "lopressor": "Metoprolol",
    "toprol": "Metoprolol",
    "toprol xl": "Metoprolol",
    "toprol-xl": "Metoprolol",
    "metoprolol tartrate": "Metoprolol",
    "metoprolol succinate": "Metoprolol",
    "coreg": "Carvedilol",
    "lipitor": "Atorvastatin",
    "zocor": "Simvastatin",
    "crestor": "Rosuvastatin",
    "lescol": "Fluvastatin",
    "pravachol": "Pravastatin",
    "zetia": "Ezetimibe",
    "norvasc": "Amlodipine",
    "amlodipine besylate": "Amlodipine",
    "nifedipine xl": "Nifedipine",
    "procardia": "Nifedipine",
    "adalat": "Nifedipine",
    "cardizem": "Diltiazem",
    "cartia": "Diltiazem",
    "tiazac": "Diltiazem",
    "diltiazem cd": "Diltiazem",
    "prinivil": "Lisinopril",
    "zestril": "Lisinopril",
    "accupril": "Quinapril",
    "cozaar": "Losartan",
    "diovan": "Valsartan",
    "cordarone": "Amiodarone",
    "pacerone": "Amiodarone",
    "lanoxin": "Digoxin",
    "digitek": "Digoxin",
    "imdur": "Isosorbide mononitrate",
    "ismo": "Isosorbide mononitrate",
    "monoket": "Isosorbide mononitrate",
    "isordil": "Isosorbide dinitrate",
    "tng": "Nitroglycerin",
    "nitrostat": "Nitroglycerin",
    "nitro-bid": "Nitroglycerin",
    "aldactone": "Spironolactone",
    "apresoline": "Hydralazine",
    "catapres": "Clonidine",
    "hytrin": "Terazosin",
    "flomax": "Tamsulosin",
    "proscar": "Finasteride",
    "viagra": "Sildenafil",
    "revatio": "Sildenafil",
    "kcl": "Potassium chloride",
    "k-dur": "Potassium chloride",
    "klor-con": "Potassium chloride",
    "micro-k": "Potassium chloride",
    "tums": "Calcium carbonate",
    "os-cal": "Calcium carbonate",
    "phoslo": "Calcium acetate",
    "renvela": "Sevelamer",
    "renagel": "Sevelamer",
    "milk of magnesia": "Magnesium hydroxide",
    "mom": "Magnesium hydroxide",
    "mgso4": "Magnesium sulfate",
    "vitamin d": "Ergocalciferol",
    "vit d": "Ergocalciferol",
    "vitamin d2": "Ergocalciferol",
    "drisdol": "Ergocalciferol",
    "rocaltrol": "Calcitriol",
    "folate": "Folic acid",
    "nephrocaps": "Folic acid",
    "vitamin b12": "Cyanocobalamin",
    "vit b12": "Cyanocobalamin",
    "b12": "Cyanocobalamin",
    "vitamin b6": "Pyridoxine",
    "vit b6": "Pyridoxine",
    "vitamin b1": "Thiamine",
    "vit b1": "Thiamine",
    "vitamin c": "Ascorbic acid",
    "vit c": "Ascorbic acid",
    "vitamin k": "Phylloquinone",
    "phytonadione": "Phylloquinone",
    "mephyton": "Phylloquinone",
    "zofran": "Ondansetron",
    "reglan": "Metoclopramide",
    "compazine": "Prochlorperazine",
    "ursodiol": "Ursodeoxycholic acid",
    "actigall": "Ursodeoxycholic acid",
    "urso": "Ursodeoxycholic acid",
    "ativan": "Lorazepam",
    "versed": "Midazolam",
    "valium": "Diazepam",
    "klonopin": "Clonazepam",
    "ambien": "Zolpidem",
    "trazadone": "Trazodone",
    "desyrel": "Trazodone",
    "zoloft": "Sertraline",
    "celexa": "Citalopram",
    "lexapro": "Escitalopram",
    "paxil": "Paroxetine",
    "prozac": "Fluoxetine",
    "cymbalta": "Duloxetine",
    "effexor": "Venlafaxine",
    "remeron": "Mirtazapine",
    "wellbutrin": "Bupropion",
    "zyban": "Bupropion",
    "haldol": "Haloperidol",
    "seroquel": "Quetiapine",
    "zyprexa": "Olanzapine",
    "neurontin": "Gabapentin",
    "keppra": "Levetiracetam",
    "dilantin": "Phenytoin",
    "synthroid": "Levothyroxine",
    "levoxyl": "Levothyroxine",
    "glucophage": "Metformin",
    "roxicodone": "Oxycodone",
    "oxycontin": "Oxycodone",
    "dilaudid": "Hydromorphone",
    "ms contin": "Morphine",
    "roxanol": "Morphine",
    "sublimaze": "Fentanyl",
    "duragesic": "Fentanyl",
    "ultram": "Tramadol",
    "toradol": "Ketorolac",
    "motrin": "Ibuprofen",
    "advil": "Ibuprofen",
    "vanc": "Vancomycin",
    "vanco": "Vancomycin",
    "flagyl": "Metronidazole",
    "zosyn": "Piperacillin + Tazobactam",
    "augmentin": "Amoxicillin + Clavulanic acid",
    "unasyn": "Ampicillin + Sulbactam",
    "bactrim": "Sulfamethoxazole + Trimethoprim",
    "septra": "Sulfamethoxazole + Trimethoprim",
    "tmp-smx": "Sulfamethoxazole + Trimethoprim",
    "cotrimoxazole": "Sulfamethoxazole + Trimethoprim",
    "levaquin": "Levofloxacin",
    "cipro": "Ciprofloxacin",
    "rocephin": "Ceftriaxone",
    "ancef": "Cefazolin",
    "maxipime": "Cefepime",
    "zithromax": "Azithromycin",
    "diflucan": "Fluconazole",
    "peridex": "Chlorhexidine",
    "hibiclens": "Chlorhexidine",
    "benadryl": "Diphenhydramine",
    "vistaril": "Hydroxyzine",
    "atarax": "Hydroxyzine",
    "deltasone": "Prednisone",
    "solu-medrol": "Methylprednisolone",
    "medrol": "Methylprednisolone",
    "decadron": "Dexamethasone",
    "alendronate": "Alendronic acid",
    "fosamax": "Alendronic acid",
    "cellcept": "Mycophenolate mofetil",
    "myfortic": "Mycophenolic acid",
    "prograf": "Tacrolimus",
    "ciclosporin": "Cyclosporine",
    "neoral": "Cyclosporine",
    "sandimmune": "Cyclosporine",
    "cyclosporine a": "Cyclosporine",
    "aricept": "Donepezil",
    "namenda": "Memantine",
    "sinemet": "Carbidopa + Levodopa",
    "xylocaine": "Lidocaine",
    "lidoderm": "Lidocaine",
    "dextrose": "D-glucose",
    "d5w": "D-glucose",
    "d50w": "D-glucose",
    "d5ns": "D-glucose",
}


def _annotate_clinical_med_items(text: str) -> str:
    """Annotate brand/US drug names in bracketed or semicolon lists with static `[INN]` tags."""
    s = str(text or "").strip()
    if not s or s.lower() == "none documented":
        return s

    inner = s[1:-1] if (s.startswith("[") and s.endswith("]")) else s
    parts = [p.strip().strip("'\"") for p in re.split(r"[,;]", inner) if p.strip()]
    if not parts:
        return s

    annotated: list[str] = []
    for item in parts:
        norm = re.sub(r"\s+", " ", item.lower()).strip()
        inn = STATIC_US_TO_INN_MAP.get(norm)
        if inn is None:
            # Also match leading drug token/phrase when dosage or formulation is attached (e.g. `Lasix 40 mg`, `Toprol XL 50mg`)
            m_lead = re.match(r"^([a-z][a-z\-]*(?:\s+[a-z][a-z\-]*)?)", norm)
            if m_lead:
                two_w = m_lead.group(1)
                one_w = two_w.split()[0]
                inn = STATIC_US_TO_INN_MAP.get(two_w) or STATIC_US_TO_INN_MAP.get(one_w)
        if inn and inn.lower() not in norm:
            annotated.append(f"{item} [{inn}]")
        else:
            annotated.append(item)
    return "; ".join(annotated)


def _parse_prior_visits_structured(history_text: str) -> list[dict[str, Any]]:
    """Parse `- Visit Date: ... | ... | Diagnoses: [...] | Procedures: [...] | Drugs: [...]`."""
    blocks = [
        b.strip()
        for b in re.split(r"(?=-\s*Visit\s+Date\s*:)", str(history_text or ""))
        if b.strip().startswith("- Visit Date:")
    ]
    visits: list[dict[str, Any]] = []
    for b in blocks:
        m_date = re.match(r"-\s*Visit\s+Date\s*:\s*([^|]+)", b)
        v_date = m_date.group(1).strip() if m_date else "Unknown"
        diags: list[str] = []
        procs: list[str] = []
        drugs: list[str] = []
        m_d = re.search(r"\|\s*Diagnoses\s*:\s*(\[[^\]]*\])", b)
        if m_d:
            diags = parse_list_field(m_d.group(1))
        m_p = re.search(r"\|\s*Procedures\s*:\s*(\[[^\]]*\])", b)
        if m_p:
            procs = parse_list_field(m_p.group(1))
        m_dr = re.search(r"\|\s*Drugs\s*:\s*(\[[^\]]*\])", b)
        if m_dr:
            drugs = parse_list_field(m_dr.group(1))
        visits.append(
            {
                "date": v_date,
                "diags": diags,
                "procs": procs,
                "drugs": drugs,
                "raw": b,
            }
        )
    return visits


def _extract_note_allergies_and_adm_meds(curr_note: str) -> tuple[str, str]:
    raw = str(curr_note or "").strip()
    m_all = re.search(r"allergies\s*:\s*([^;\n]+)", raw, flags=re.IGNORECASE)
    allergies = _annotate_clinical_med_items(m_all.group(1).strip()) if m_all else "None documented"
    if not allergies:
        allergies = "None documented"
    m_adm = re.search(
        r"medication(?:s)?\s+on\s+admission\s*:\s*(\[[^\]]*\]|.+)$",
        raw,
        flags=re.IGNORECASE | re.DOTALL,
    )
    adm_raw = m_adm.group(1).strip()[:1200] if m_adm else "None documented"
    adm_meds = _annotate_clinical_med_items(adm_raw) if m_adm else "None documented"
    if not adm_meds:
        adm_meds = "None documented"
    return allergies, adm_meds


def build_ehr_body(
    record: Mapping[str, Any],
    include_rag_soft_ref: bool = False,
    structured_reconcile: bool = False,
) -> str:
    """Reconstruct clean structured patient EHR text without legacy noise."""
    demographics = str(record.get("curr_demographics") or "").strip() or "None"
    history_text = str(record.get("history_text") or "").strip() or "None"
    curr_note = str(record.get("curr_note") or record.get("note") or "").strip() or "None"

    diagnoses = parse_list_field(record.get("curr_diagnosis"))
    procedures = parse_list_field(record.get("curr_procedures"))
    history_drugs = deduplicate_preserve_order(parse_list_field(record.get("history_drugs")))

    diag_str = "; ".join(diagnoses) if diagnoses else "None"
    proc_str = "; ".join(procedures) if procedures else "None"
    hist_drug_str = "; ".join(history_drugs) if history_drugs else "None"

    if structured_reconcile:
        allergies_str, adm_meds_str = _extract_note_allergies_and_adm_meds(curr_note)
        visits = _parse_prior_visits_structured(history_text)

        # Longitudinal diagnosis stratification: Persistent vs New Acute
        prior_diag_set = {d.strip().lower() for v in visits for d in v["diags"] if d.strip()}
        if visits and diagnoses:
            persistent_diags = [d for d in diagnoses if d.strip().lower() in prior_diag_set]
            new_acute_diags = [d for d in diagnoses if d.strip().lower() not in prior_diag_set]
            pers_str = "; ".join(persistent_diags) if persistent_diags else "None"
            new_str = "; ".join(new_acute_diags) if new_acute_diags else "None"
            diag_block = (
                f"Persistent (Recurring) Diagnoses: {pers_str}\n"
                f"New Acute Diagnoses: {new_str}"
            )
        else:
            diag_block = f"Diagnoses: {diag_str}"

        # Longitudinal medication frequency stratification (>=2 visits vs single-visit)
        drug_counts: dict[str, int] = {}
        for v in visits:
            for d in deduplicate_preserve_order(v["drugs"]):
                drug_counts[d] = drug_counts.get(d, 0) + 1
        for d in history_drugs:
            if d not in drug_counts:
                drug_counts[d] = 1

        recurrent_meds = sorted(
            [(d, c) for d, c in drug_counts.items() if c >= 2],
            key=lambda x: (-x[1], x[0]),
        )
        single_meds = sorted([d for d, c in drug_counts.items() if c == 1])
        rec_meds_str = (
            "; ".join(f"{d} ({c}x)" for d, c in recurrent_meds) if recurrent_meds else "None"
        )
        single_meds_str = "; ".join(single_meds) if single_meds else "None"

        if visits:
            lv = visits[-1]
            lv_raw = lv["raw"]
            if len(lv_raw) > 1000:
                lv_summary = (
                    f"Visit Date: {lv['date']} | "
                    f"Diagnoses: {'; '.join(lv['diags'][:12]) or 'None'} | "
                    f"Procedures: {'; '.join(lv['procs'][:8]) or 'None'} | "
                    f"Drugs: {'; '.join(lv['drugs']) or 'None'}"
                )
            else:
                lv_summary = lv_raw
        else:
            lv_summary = "None"

        # Preserve head (HPI/PMH) & tail (Assessment/Meds) without wasting context on bloated redundancy
        if len(curr_note) > 2800:
            note_capped = curr_note[:2000] + "\n...[truncated]...\n" + curr_note[-800:]
        else:
            note_capped = curr_note
        hist_capped = history_text[-1800:] if len(history_text) > 1800 else history_text

        sections = [
            "### Patient Demographics",
            demographics,
            "",
            "### Documented Allergies",
            allergies_str,
            "",
            "### Medications on Admission (Reconciled to INN)",
            adm_meds_str,
            "",
            f"### Current Admission Diagnoses (Prior Visits Count: {len(visits)})",
            diag_block,
            "",
            "### Current Admission Procedures",
            proc_str,
            "",
            "### Longitudinal Prior Medication History",
            f"Recurrent Prior Medications (>=2 visits): {rec_meds_str}",
            f"Single-Visit Prior Medications: {single_meds_str}",
            "",
            "### Most Recent Prior Visit",
            lv_summary,
            "",
            "### Earlier Prior Visit History",
            hist_capped,
            "",
            "### Current Clinical Note",
            note_capped,
        ]
    else:
        sections = [
            "### Patient Demographics",
            demographics,
            "",
            "### Current Admission Diagnoses",
            diag_str,
            "",
            "### Current Admission Procedures",
            proc_str,
            "",
            "### Current Clinical Note",
            curr_note,
            "",
            "### Prior Visit Summary",
            history_text,
            "",
            "### Previous Medications (Prior Visits)",
            hist_drug_str,
        ]

    if include_rag_soft_ref:
        rag_union = extract_rag_soft_candidates(record)
        if rag_union:
            sections.extend(
                [
                    "",
                    "### Optional Retrieved Reference Medications (Non-Exhaustive Soft Reference)",
                    (
                        "Note: Retrieved from similar cases for soft reference only. "
                        "Many clinically required medications for this patient are NOT in this list, "
                        "and irrelevant retrieved items should be ignored:"
                    ),
                    "; ".join(rag_union),
                ]
            )

    return "\n".join(sections)


def build_student_messages(
    record: Mapping[str, Any],
    include_rag_soft_ref: bool = False,
    structured_reconcile: bool = False,
) -> list[dict[str, str]]:
    """Build chat messages `[system, user]` for the Stage 1 student policy."""
    ehr_body = build_ehr_body(
        record,
        include_rag_soft_ref=include_rag_soft_ref,
        structured_reconcile=structured_reconcile,
    )
    user_content = (
        f"{ehr_body}\n\n"
        "### Task\n"
        "Provide your clinical reasoning in `<think>...</think>` followed immediately by the "
        "alphabetically sorted prescription set in `<answer> Med1; Med2; ...</answer>`."
    )
    sys_prompt = (
        RECONCILED_STUDENT_SYSTEM_PROMPT if structured_reconcile else STUDENT_SYSTEM_PROMPT
    )
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_content},
    ]


def build_teacher_messages(
    record: Mapping[str, Any],
    privileged_drug_seq: Sequence[str],
    include_rag_soft_ref: bool = False,
    structured_reconcile: bool = False,
) -> list[dict[str, str]]:
    """Build chat messages `[system, user]` for the privileged OPSD teacher."""
    ehr_body = build_ehr_body(
        record,
        include_rag_soft_ref=include_rag_soft_ref,
        structured_reconcile=structured_reconcile,
    )
    seq_clean = [d.strip() for d in privileged_drug_seq if d.strip()]
    seq_joined = "; ".join(seq_clean)
    expected_ans = f"<answer> {seq_joined}</answer>" if seq_clean else "<answer></answer>"

    close_line = (
        f"2. Immediately after `</think>`, output the exact sequence: `{expected_ans}`."
        if structured_reconcile
        else f"2. Immediately after `</think>`, output two newlines followed by the exact answer block:\n\n{expected_ans}"
    )
    user_content = (
        f"{ehr_body}\n\n"
        "### Verified Target Prescription Sequence (Privileged Teacher Context)\n"
        f"{seq_joined}\n\n"
        "### Task\n"
        "1. In `<think>...</think>`, justify the clinical necessity of this regimen strictly from "
        "the patient's chart above without mentioning or hinting at the verified sequence.\n"
        f"{close_line}"
    )
    sys_prompt = (
        RECONCILED_TEACHER_SYSTEM_PROMPT if structured_reconcile else TEACHER_SYSTEM_PROMPT
    )
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_content},
    ]


def render_chat_prompt(
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    add_generation_prompt: bool = True,
    fixed_date: str = FIXED_CHAT_DATE,
) -> str:
    """Render deterministic Llama-3 chat prompt (identical across 3B and Aloe-8B)."""
    try:
        return tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            date_string=fixed_date,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )

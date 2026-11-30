import re
from pathlib import Path

import numpy as np
import pandas as pd

repoRoot = Path(__file__).resolve().parents[1]
modelTablePath = repoRoot / "data/raw/harris_felony_model_table_v2.csv"

target = "severity3"
classes = ("NONCUSTODIAL", "JAIL", "PRISON")

# first match wins
offenseRules = [
    ("HOMICIDE", r"MURDER|MANSLAUGHTER|CAPITAL|HOMICIDE"),
    ("SEX_OFFENSE", r"SEX|INDECENCY|PORN|PROST|TRAFFICK|SOLICITATION OF MINOR"
                    r"|INTIMATE VISUAL|INVASIVE VISUAL|IMPROPER RELAT"),
    ("DWI_TRAFFIC", r"\bDWI\b|INTOX|FSRA|DRIVING"),
    ("ROBBERY", r"ROBB"),
    ("ASSAULT_VIOLENT", r"ASSAULT|ASSLT|ASLT|INJURY|CONTINUOUS VIOL|KIDNAP|DEADLY COND"
                        r"|TERRORISTIC|STRANGL|IMPED|\bINJ\b|ENDANGER|ABAN|STALKING|CRUELTY"),
    ("BURGLARY", r"BURG"),
    ("THEFT_PROPERTY", r"THEFT|THFT|UNAUTH USE|MISCHIEF|STOLEN|ARSON"),
    ("DRUG_DELIVERY", r"INT DEL|INT/DEL|MAN/DEL|DELIVER|MANUF"),
    ("DRUG_POSSESSION", r"POSS CS|CS PG|MARIJ|CONT SUB|CONTROLLED SUB|DANGEROUS DRUG"),
    ("WEAPONS", r"WPN|WEAPON|FIREARM"),
    ("OBSTRUCTION", r"EVAD|RETALIAT|HARASSMENT|PROTECTIVE|PRO ORD|ESCAPE|BAIL JUMP|TAMP\w*.*EVID"),
    ("FRAUD", r"FRAUD|FORGERY|CREDIT|CRDIT|DEBIT|TAMPER|ID INFO|LAUNDER|COUNTERFEIT"),
]
compiledRules = [(group, re.compile(pattern)) for group, pattern in offenseRules]

ageMin, ageMax = 14, 90


def offenseGroup(desc):
    if not isinstance(desc, str):
        return "OTHER"
    text = desc.upper()
    for group, pattern in compiledRules:
        if pattern.search(text):
            return group
    return "OTHER"


def loadModelTable(path=modelTablePath):
    df = pd.read_csv(path, dtype={"case_id": str, "court": str, "zip": str})
    if not df["case_id"].is_unique:
        raise ValueError(f"case_id is not unique in {path}")
    # some bonds are text, not amounts
    df["bond"] = pd.to_numeric(df["bond"], errors="coerce")
    df["log_bond"] = np.log1p(df["bond"])
    # drop bad ages
    df["age_at_offense"] = df["age_at_offense"].where(df["age_at_offense"].between(ageMin, ageMax))
    df["offense_group"] = df["offense_desc"].map(offenseGroup)
    return df

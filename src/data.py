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
    ("HOMICIDE", r"MURDER|MANSLAUGHTER|MANSL|CAPITAL|HOMICIDE"),
    ("SEX_OFFENSE", r"SEX|INDECEN|PORN|PROST|PROSITUTION|TRAFFICK|TRAF CHILD"
                    r"|SOLICITATION OF MINOR|INTIMATE VIS|INVASIVE VIS"
                    r"|IMPROPER RELAT|ENTIC|VOYEUR|EXPLOITATION OF CHILD"),
    ("DWI_TRAFFIC", r"\bDWI\b|INTOX|FSRA|DRIVING|RACING|FUEL TAX"
                    r"|FAIL.*(STOP|RENDER)"),
    ("ROBBERY", r"ROBB"),
    ("ASSAULT_VIOLENT", r"ASSAULT|ASSLT|ASLT|INJURY|CONTINUOUS VIOL|KIDNAP"
                        r"|DEADLY COND|TERRORISTIC|STRANGL|IMPED|\bINJ\b"
                        r"|ENDANGER|ABAN|STALKING|CRUELTY|DISARM"
                        r"|UNLAW.? RESTRAINT|INTERFERE CHILD CUSTODY"),
    ("BURGLARY", r"BURG"),
    ("THEFT_PROPERTY", r"THEFT|THFT|UNAUTH USE|MISCH|STOLEN|ARSON|TRESPASS"
                       r"|GRAFFITI|CRIM INSTR|DUMPING|POLLUTION"),
    ("DRUG_DELIVERY", r"INT DEL|INT/DEL|MAN/DEL|DELIVER|MANUF|PRECURSOR"
                      r"|W/I TO DEL|W/INT TO DEL|INT TO DEL"),
    ("DRUG_POSSESSION", r"POSS CS|CS PG|POSS PG|POSS GP|\bPG [1-4IV]|\bGP [1-4IV]"
                        r"|MARIJ|CONT SUB|CONTROLLED SUB|DANGEROUS DRUG"
                        r"|PROH SUB|SYNTH"),
    ("WEAPONS", r"WPN|WEAPON|FIREARM|BODY ARMOR|B/FELON MET|MET/BOD|METAL/BODY"),
    ("OBSTRUCTION", r"EVAD|RETALIAT|HARASS|PROTECTIVE|PRO ORD|ESCAPE|BAIL JUMP"
                    r"|TAMP\w*.*EV(I)?D|HINDER|BRIBERY|UNAUTH ABSENCE"
                    r"|FABRICATE|PERJUR|CONTRABAND|RESIST"),
    ("FRAUD", r"FRAUD|FORG|CREDIT|CRDIT|DEBIT|TAMPER|ID INFO|LAUNDER"
              r"|COUNTERFEIT|IMPERSON|MONEY SERVICES|MISAPPL|MISAPP"
              r"|SNAP BENF|DECEPT|SEC EXEC DOC"),
    ("ORGANIZED_CRIME", r"ORG CRIM|ORG CRIME"),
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

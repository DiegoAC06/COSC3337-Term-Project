"""Map Harris County District Clerk offense descriptions to broad categories.

The clerk's `curr_off_lit` field is free text truncated to 30 characters, so the
same offense appears with several spellings ("INJURY TO A CHILD", "INJ TO CHILD
BI", "INJURY CHILD UNDER 15 B/INJURY"). The patterns below are written against
the abbreviations that actually occur in the 2020-2026 archive.

Rules are ordered and the first match wins. Order is load-bearing: "AGG
ROBBERY-DEADLY WPN" must land in VIOLENT rather than WEAPONS, and "BURG MOTOR
VEHICLE" must land in PROPERTY rather than DWI_TRAFFIC.
"""
import re

RULES = [
    # Sexual offences first: several also mention assault or a minor.
    ('SEX', r'(SEX|SEXUAL|INDECEN|PROST|PORNOGRAPH|CHILD PORN|VOYEUR|'
            r'IMPROPER RELAT|INVASIVE VIS|INTIMATE VIS|ENTIC|'
            r'TRAFFICK|COMP.*SEX|SOLICIT.*MINOR)'),

    ('HOMICIDE', r'(MURDER|MANSLAUGHTER|MANSL|NEG.*HOMICIDE|HOMICIDE)'),

    ('VIOLENT', r'(ASSAULT|ASSLT|ASLT|ROBBERY|ROBB|KIDNAP|TERRORISTIC|'
                r'DEADLY COND|STALKING|ARSON|HARASS|HAR-|STRANGL|DISARM|'
                r'IMPED BRTH|IMPED BREATH|CONTINUOUS VIOL|FAMILY VIOL|'
                r'INJ(URY)?( TO)?( A)? ?(CHILD|ELDERLY|DISABLED)|'
                r'ENDANGER|ENDANG|ABAN)'),

    ('WEAPONS', r'(WPN|WEAPON|FIREARM|F-ARM|UNL(AW)? CARRY|UCW|'
                r'PROHIBITED WEAPON|DISCHARGE FIREARM|FELON POSS)'),

    ('DRUG', r'(POSS.*CS|MAN/DEL|MANU|DELIV|CONTROLLED SUB|MARIJ|MARIHUANA|'
             r'DRUG|NARCOT|FENTANYL|METH|COCAINE|HEROIN|PCS|MDCS|PRECURSOR|'
             r'SYNTH|PG ?[1-4IV]+)'),

    ('PROPERTY', r'(THEFT|THFT|BURGLAR|BURG|CRIMINAL MISCHIEF|MISCH|'
                 r'SHOPLIFT|STOLEN|TRESPASS|GRAFFITI|CRIM INSTR|'
                 r'UNAUTH USE OF VEH|UUMV|CRUELTY|ANIM)'),

    ('DWI_TRAFFIC', r'(DWI|DUI|INTOX|BAC|EVAD|FLEE|RACING|FSRA|'
                    r'FAIL(URE)? TO STOP|ACCIDENT|DRIV(E|ING).*(SUSP|INVALID))'),

    ('FRAUD_FORGERY', r'(FRAUD|FORG|ID INFO|IDENTITY|CARD ABUSE|IMPERSON|'
                      r'CREDIT|DEBIT|COUNTERFEIT|DECEPT|EMBEZZL|MONEY LAUND|'
                      r'MONEY SERVICES|INSURANCE|EXPLOIT|MISAPPL|SNAP BENF|'
                      r'(FLSE|FALSE) ?(STMNT|STATEMENT|REPORT))'),

    ('JUSTICE', r'(BOND|BAIL|FAIL(URE)? TO APPEAR|ESCAPE|RESIST|TAMP|HINDER|'
                r'FABRICATE|RETALIAT|PERJUR|OBSTRUCT|BRIBERY|CONTRABAND|'
                r'CONTEMPT|ORG CRIM|UNAUTH ABSENCE|PAROLE|PROBATION|'
                r'PROH SUB|PROTECTIVE ORDER|VIOL.*ORDER)'),
]

COMPILED = [(name, re.compile(pat)) for name, pat in RULES]


def offense_category(desc):
    """Return a broad category for one offense description string."""
    if not desc or not desc.strip():
        return 'UNKNOWN'
    d = desc.upper()
    for name, rx in COMPILED:
        if rx.search(d):
            return name
    return 'OTHER'

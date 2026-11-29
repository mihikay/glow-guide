"""Parse Sephora ingredient lists and join each ingredient to the EU CosIng database.

Ingredient lists on product pages are messy: "Water (Aqua, Eau)", "Water/Aqua/Eau", "Sulfur 3%",
"1,2-Hexanediol", US color names, footnote stars. This module turns them into clean INCI names
(the standard ingredient naming system used on labels) and looks each one up in CosIng, which says
what the ingredient does (its official "function") and whether EU rules restrict it.
"""
from __future__ import annotations

import ast
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# Label spellings that differ from the CosIng INCI name.
ALIASES = {
    "WATER": "AQUA", "EAU": "AQUA", "PURIFIED WATER": "AQUA", "DEIONIZED WATER": "AQUA",
    "FRAGRANCE": "PARFUM", "PERFUME": "PARFUM",
    "ALCOHOL DENAT": "ALCOHOL DENAT.", "SD ALCOHOL 40-B": "ALCOHOL DENAT.", "SD ALCOHOL 40": "ALCOHOL DENAT.",
    "NATURAL FRAGRANCE": "PARFUM", "FLAVOR": "AROMA", "NATURAL FLAVOR": "AROMA",
    # US sunscreen filter names -> INCI
    "AVOBENZONE": "BUTYL METHOXYDIBENZOYLMETHANE", "OCTISALATE": "ETHYLHEXYL SALICYLATE",
    "OCTINOXATE": "ETHYLHEXYL METHOXYCINNAMATE", "OXYBENZONE": "BENZOPHENONE-3", "ENSULIZOLE": "PHENYLBENZIMIDAZOLE SULFONIC ACID",
    "MINERAL OIL": "PARAFFINUM LIQUIDUM", "TOCOPHEROL ACETATE": "TOCOPHERYL ACETATE",
    "CAPRYLIC/CAPRIC TRIGLYCERIDES": "CAPRYLIC/CAPRIC TRIGLYCERIDE", "BUTYROSPERMUM PARKII": "BUTYROSPERMUM PARKII BUTTER",
    "OLEA EUROPAEA OIL": "OLEA EUROPAEA FRUIT OIL", "COCO GLUCOSIDE": "COCO-GLUCOSIDE", "L LACTIC ACID": "LACTIC ACID",
    "VITAMIN E": "TOCOPHEROL", "VITAMIN C": "ASCORBIC ACID",
    "IRON OXIDES": "CI 77491", "TITANIUM DIOXIDE": "CI 77891", "MICA": "MICA",
    "RED 4": "CI 14700", "RED 40": "CI 16035", "YELLOW 5": "CI 19140", "YELLOW 6": "CI 15985",
    "RED 6": "CI 15850", "RED 7": "CI 15850", "RED 33": "CI 17200", "VIOLET 2": "CI 60725", "IRON OXIDE": "CI 77491",
    "BLUE 1": "CI 42090", "GREEN 3": "CI 42053", "GREEN 5": "CI 61570", "EXT. VIOLET 2": "CI 60730",
}

FRAGRANCE_NAMES = {"PARFUM", "AROMA", "FLAVOR"}
DRYING_ALCOHOLS = {"ALCOHOL DENAT.", "ALCOHOL", "ISOPROPYL ALCOHOL", "ETHANOL"}

_COMMA_IN_NUMBER = re.compile(r"(\d),(\d)")
_PAREN = re.compile(r"\([^()]*\)")
_PERCENT = re.compile(r"\b\d+(?:\.\d+)?\s*%")
_JUNK = re.compile(r"[*†‡+•®™]|\bmay contain\b|\bcontains\b|\bnew formula\b|\bingredients\b:?", re.I)
_SPACES = re.compile(r"\s+")


def _split_top_level(text: str) -> list[str]:
    """Split on commas that are not inside parentheses."""
    parts, depth, cur = [], 0, []
    for ch in text:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def label_entries(raw: str | float) -> list[str]:
    """The ingredient field is a Python-list string. Return the entries that look like full lists."""
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            entries = ast.literal_eval(raw)
        if isinstance(entries, str):
            entries = [entries]
    except (ValueError, SyntaxError):
        entries = [raw]
    full = [e for e in entries if isinstance(e, str) and e.count(",") >= 3]
    if not full and entries:
        full = [max((e for e in entries if isinstance(e, str)), key=len, default="")]
    return [e for e in full if e]


def clean_token(tok: str) -> str:
    t = tok.replace("<C>", ",")
    t = _JUNK.sub(" ", t)
    t = _PERCENT.sub(" ", t)
    t = _PAREN.sub(" ", t)
    t = t.replace("(", " ").replace(")", " ")
    t = _SPACES.sub(" ", t).strip(" .:;-").upper()
    t = re.sub(r"^1,2[- ]+", "1,2-", t)     # "1,2- Hexanediol", "1,2 Hexanediol"
    t = re.sub(r"\s*-\s*", "-", t) if re.match(r"^[A-Z]+\s*-\s*\d", t) else t   # "PEG - 8" -> "PEG-8"
    return t


def parse_ingredients(raw: str | float) -> list[str]:
    """Return the cleaned INCI tokens of a product, in label order, without duplicates."""
    out: list[str] = []
    seen = set()
    for entry in label_entries(raw):
        entry = _COMMA_IN_NUMBER.sub(r"\1<C>\2", entry.replace("\n", " "))
        for part in _split_top_level(entry):
            tok = clean_token(part)
            if 1 < len(tok) <= 90 and tok not in seen:
                seen.add(tok)
                out.append(tok)
    return out


@dataclass
class CosIng:
    """Lookup table from INCI name to CosIng record, plus Annex III / V conditions of use."""
    records: pd.DataFrame          # indexed by INCI name
    annex: dict[str, dict]         # "III/98" -> {"max": ..., "conditions": ...}

    @classmethod
    def load(cls, raw_dir: Path) -> "CosIng":
        inv = pd.read_csv(raw_dir / "COSING_Ingredients-Fragrance Inventory_v2.csv", dtype=str)
        inv = inv.rename(columns={"COSING Ref No": "ref", "INCI name": "inci", "Chem/IUPAC Name / Description": "description",
                                  "Restriction": "restriction", "Function": "function", "Update Date": "updated"})
        inv["inci"] = inv["inci"].str.strip().str.upper()
        inv = inv.dropna(subset=["inci"]).drop_duplicates("inci").set_index("inci")
        for c in ["description", "restriction", "function"]:
            inv[c] = inv[c].fillna("").str.replace(r"\s+", " ", regex=True).str.strip()
        annex = {}
        for roman, fname in [("III", "COSING_Annex_III_v2.xls"), ("V", "COSING_Annex_V_v2.xls")]:
            annex.update(_load_annex(raw_dir / fname, roman))
        return cls(inv, annex)

    def match(self, token: str) -> str | None:
        """Return the CosIng INCI name for a label token, or None."""
        cands = [token]
        if "/" in token or "\\" in token:
            cands += [p.strip() for p in re.split(r"[/\\]", token) if p.strip()]
        for c in list(cands):
            cands.append(ALIASES.get(c, c))
            cands.append(c + ".")
        for c in cands:
            if c in self.records.index:
                return c
        return None

    def fact(self, inci: str) -> dict:
        r = self.records.loc[inci]
        restrictions = re.findall(r"\b[IVX]+/\w+", r["restriction"]) if r["restriction"] else []
        rules = [dict(ref=x, **self.annex[x]) for x in restrictions if x in self.annex]
        return {"ref": str(r["ref"]), "inci": inci, "function": r["function"].title(),
                "description": r["description"], "restrictions": restrictions, "eu_rules": rules}


def _load_annex(path: Path, roman: str) -> dict[str, dict]:
    import xlrd  # .xls reader; the files have a harmless header quirk, hence ignore_workbook_corruption

    sheet = xlrd.open_workbook(str(path), ignore_workbook_corruption=True).sheet_by_index(0)
    out = {}
    for i in range(8, sheet.nrows):
        ref = str(sheet.cell_value(i, 0)).strip()
        if not ref:
            continue
        ref = ref[:-2] if ref.endswith(".0") else ref
        clean = lambda v: _SPACES.sub(" ", str(v)).strip()  # noqa: E731
        out[f"{roman}/{ref}"] = {
            "annex": roman,
            "substance": clean(sheet.cell_value(i, 1)),
            "product_types": clean(sheet.cell_value(i, 5)),
            "max_concentration": clean(sheet.cell_value(i, 6)),
            "other": clean(sheet.cell_value(i, 7)),
            "warnings": clean(sheet.cell_value(i, 8)),
        }
    return out

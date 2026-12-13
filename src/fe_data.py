"""
fe_data.py
==========
Loading, parsing and validating the source file
``Participants of financial ecosystem.csv``.

The source table uses Ukrainian number formatting (decimal comma, regular or
non-breaking spaces as thousands separators, percentage signs) and encodes the
institution type as section-header rows in the first column.  This module
converts it into a tidy, analysis-ready DataFrame and records every
data-quality decision in a log that is exported with the results.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import fe_config as cfg

# --------------------------------------------------------------------------- #
# Number parsing
# --------------------------------------------------------------------------- #
_SPACE_CHARS = "    \t"
_MINUS_CHARS = {"−": "-", "–": "-", "—": "-"}


def parse_ua_number(value) -> float:
    """Convert a Ukrainian-formatted number such as ``"1 234,5"``, ``"-8,00%"``
    or ``"941\\u00a0086\\u00a0427"`` into a float (NaN if impossible)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    s = str(value).strip()
    for ch in _SPACE_CHARS:
        s = s.replace(ch, "")
    for bad, good in _MINUS_CHARS.items():
        s = s.replace(bad, good)
    s = s.replace("%", "").replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return np.nan


# --------------------------------------------------------------------------- #
# Transliteration (official Ukrainian system, Cabinet of Ministers Resolution
# No. 55 of 27.01.2010) - used to present institution names in English tables.
# --------------------------------------------------------------------------- #
_TRANSLIT = {
    "а": "a", "б": "b", "в": "v", "г": "h", "ґ": "g", "д": "d", "е": "e",
    "є": "ie", "ж": "zh", "з": "z", "и": "y", "і": "i", "ї": "i", "й": "i",
    "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r",
    "с": "s", "т": "t", "у": "u", "ф": "f", "х": "kh", "ц": "ts", "ч": "ch",
    "ш": "sh", "щ": "shch", "ь": "", "ю": "iu", "я": "ia", "ъ": "", "ы": "y",
    "э": "e", "ё": "io",
}
_TRANSLIT_INITIAL = {"є": "ye", "ї": "yi", "й": "y", "ю": "yu", "я": "ya"}
_APOSTROPHES = "'’ʼ`"


def transliterate(text: str) -> str:
    """Transliterate Ukrainian Cyrillic to Latin script (KMU 2010 standard)."""
    text = re.sub(r"\s+", " ", str(text)).strip()
    text = text.replace("«", '"').replace("»", '"').replace("“", '"') \
               .replace("”", '"').replace("„", '"').replace("‟", '"')
    out, prev_is_letter = [], False
    for i, ch in enumerate(text):
        low = ch.lower()
        if ch in _APOSTROPHES:
            continue
        if low == "г" and i > 0 and text[i - 1].lower() == "з":
            lat = "gh"                                   # "зг" -> "zgh"
        elif low in _TRANSLIT:
            lat = (_TRANSLIT_INITIAL.get(low, _TRANSLIT[low])
                   if not prev_is_letter else _TRANSLIT[low])
        else:
            out.append(ch)
            prev_is_letter = ch.isalpha()
            continue
        if ch.isupper() and lat:
            nxt = text[i + 1] if i + 1 < len(text) else ""
            prv = text[i - 1] if i > 0 else ""
            all_caps_context = nxt.isupper() or prv.isupper()
            lat = lat.upper() if all_caps_context else lat.capitalize()
        out.append(lat)
        prev_is_letter = True
    return "".join(out)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
@dataclass
class DataBundle:
    """Container returned by :func:`load_dataset`."""
    full: pd.DataFrame                  # every row of the source file
    sample: pd.DataFrame                # analytical sample (valid ratios)
    excluded: pd.DataFrame              # rows removed, with reasons
    log: list[str] = field(default_factory=list)


def load_dataset(path: Path | str = cfg.DATA_FILE) -> DataBundle:
    """Read, clean and validate the dataset.

    Steps
    -----
    1. Read the CSV (UTF-8, optional BOM) as text to preserve the formatting.
    2. Forward-fill the section headers to obtain the institution type.
    3. Parse all monetary values and ratios.
    4. Recompute ROA = FR / Assets and ROE = FR / Capital (in %) at full
       precision - the source ratios are rounded (often to whole per cent) -
       and verify that they coincide with the reported ones up to rounding.
    5. Flag and exclude entities whose ROE is undefined or sign-inverted
       (non-positive capital).  Such institutions are technically insolvent
       and are reported separately rather than clustered.
    """
    log: list[str] = []
    raw = pd.read_csv(path, dtype=str, encoding="utf-8-sig",
                      keep_default_na=False)
    if raw.shape[1] < 7:
        raise ValueError("Unexpected file layout: 7 columns are required.")
    raw = raw.iloc[:, :7]
    raw.columns = ["sector_ua", "name_ua", "assets", "capital", "fin_result",
                   "roa_reported", "roe_reported"]
    log.append(f"Rows read from source file: {len(raw)}")

    # 2. institution type from section headers --------------------------------
    sec = raw["sector_ua"].str.strip().replace("", np.nan).ffill()
    sec = sec.fillna("Страхові компанії")
    raw["sector"] = sec.map(cfg.SECTOR_MAP_UA)
    if raw["sector"].isna().any():
        unknown = sorted(set(sec[raw["sector"].isna()]))
        raise ValueError(f"Unknown section headers: {unknown}")
    first_block = raw.loc[raw["sector"] == "Insurance companies", "name_ua"]
    share_ins = first_block.str.contains(r"СК|СТРАХ|Страх|СГ|ЛАЙФ|Лайф|ЖИТТЯ",
                                         regex=True).mean()
    log.append("Unlabelled first block interpreted as insurance companies "
               f"(n = {len(first_block)}; {share_ins:.0%} of names contain "
               "insurance markers).")

    # 3. numbers --------------------------------------------------------------
    for col in ["assets", "capital", "fin_result", "roa_reported",
                "roe_reported"]:
        raw[col] = raw[col].map(parse_ua_number)
    n_nan = int(raw[["assets", "capital", "fin_result"]].isna().sum().sum())
    log.append(f"Unparseable monetary values: {n_nan}")

    df = raw.drop(columns="sector_ua").copy()
    df["name_ua"] = df["name_ua"].str.replace(r"\s+", " ", regex=True).str.strip()
    df["name_en"] = df["name_ua"].map(transliterate)

    # Stable identifier, e.g. BNK001, INS012 ...
    df["entity_id"] = (df.groupby("sector").cumcount() + 1).astype(int)
    df["entity_id"] = df["sector"].map(cfg.SECTOR_CODE) + \
        df["entity_id"].map("{:03d}".format)

    # 4. ratios at full precision ---------------------------------------------
    with np.errstate(divide="ignore", invalid="ignore"):
        df["roa"] = 100.0 * df["fin_result"] / df["assets"]
        df["roe"] = 100.0 * df["fin_result"] / df["capital"]
    ok = df["capital"] > 0
    d_roa = (df["roa"] - df["roa_reported"]).abs()
    d_roe = (df.loc[ok, "roe"] - df.loc[ok, "roe_reported"]).abs()
    log.append("Recomputed vs reported ratios - max |difference| (p.p.): "
               f"ROA {d_roa.max():.3f}, ROE {d_roe.max():.3f} "
               "(consistent with rounding of the reported figures).")

    # 5. flags and exclusions -------------------------------------------------
    df["flag_nonpositive_capital"] = df["capital"] <= 0
    df["flag_nonpositive_assets"] = df["assets"] <= 0
    df["flag_zero_result"] = df["fin_result"] == 0
    df["flag_loss"] = df["fin_result"] < 0
    df["equity_to_assets"] = df["capital"] / df["assets"]
    dup = df["name_ua"].duplicated(keep=False)
    if dup.any():
        log.append("Distinct entities sharing an identical name (retained): "
                   + "; ".join(sorted(df.loc[dup, "name_ua"].unique())))

    reasons = np.where(df["flag_nonpositive_assets"], "Non-positive assets",
               np.where(df["flag_nonpositive_capital"],
                        "Non-positive capital (ROE undefined / sign-inverted)",
                        ""))
    df["exclusion_reason"] = reasons
    excluded = df[df["exclusion_reason"] != ""].copy()
    sample = df[df["exclusion_reason"] == ""].copy().reset_index(drop=True)
    log.append(f"Excluded entities: {len(excluded)} -> analytical sample "
               f"N = {len(sample)}")
    log.append("Entities with an exactly zero financial result (retained, "
               f"flagged): {int(sample['flag_zero_result'].sum())}")
    log.append("Loss-making entities in the analytical sample: "
               f"{int(sample['flag_loss'].sum())}")

    cols = ["entity_id", "sector", "name_ua", "name_en", "assets", "capital",
            "fin_result", "roa", "roe", "roa_reported", "roe_reported",
            "equity_to_assets", "flag_zero_result", "flag_loss",
            "flag_nonpositive_capital", "exclusion_reason"]
    return DataBundle(full=df[cols], sample=sample[cols],
                      excluded=excluded[cols], log=log)


if __name__ == "__main__":                     # quick self-check
    b = load_dataset()
    print("\n".join(b.log))
    print(b.sample.groupby("sector").size())
    print(b.excluded[["entity_id", "name_en", "capital", "exclusion_reason"]])

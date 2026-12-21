"""Core preprocessing helpers mirroring the Step 0–6 workflow (privacy-scrubbed).

Production-scale extraction on the full DeSC source population (N = 6,833,165)
was executed using DuckDB; this module captures the canonical transformation rules
used to build the analytic binary feature tables (N = 665,904; 77 predictors).
"""

import pandas as pd


def parse_ym(ym_str):
    """Parse 'YYYY/MM', 'YYYY-MM', or 'YYYYMM' into (year, month)."""
    if pd.isna(ym_str) or str(ym_str).strip() == "":
        return None, None
    s = str(ym_str).strip().replace("-", "/")
    if "/" in s:
        parts = s.split("/")
        return int(parts[0]), int(parts[1])
    if len(s) == 6 and s.isdigit():
        return int(s[:4]), int(s[4:])
    return None, None


def calc_age(birth_ym, ref_ym):
    """Calculate age in years from birth year-month and reference year-month."""
    by, bm = parse_ym(birth_ym)
    ry, rm = parse_ym(ref_ym)
    if None in (by, bm, ry, rm):
        return None
    return (ry * 12 + rm - by * 12 - bm) / 12.0


def merge_latest_checkup(df, id_col="kojin_id", date_col="exam_ymd"):
    """Retain each participant's latest non-missing value per checkup/questionnaire column."""
    work = df.copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work = work.sort_values([id_col, date_col], ascending=[True, False])

    value_cols = [c for c in work.columns if c not in (id_col, date_col)]
    for col in value_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    result = work.groupby(id_col, as_index=False)[value_cols].first()
    latest_date = (
        work.groupby(id_col)[date_col]
        .first()
        .reset_index()
        .rename(columns={date_col: "exam_latest_date"})
    )
    return result.merge(latest_date, on=id_col, how="left")


def binarise_yes_no(df, cols):
    """Convert standard checkup coding (1=yes -> 1, 2=no -> 0, others -> NaN)."""
    out = df.copy()
    mapping = {1: 1, 2: 0, 1.0: 1, 2.0: 0}
    for col in cols:
        if col in out.columns:
            out[col] = out[col].map(mapping)
    return out


def aggregate_claims(df, group_cols, start_col="sinryo_start_ymd", last_col="receipt_ym"):
    """Aggregate repeated claims into earliest date, latest date, and claim count."""
    agg = df.groupby(group_cols, as_index=False).agg(
        sinryo_start=(start_col, "min"),
        sinryo_last=(last_col, "max"),
        receipt_count=(start_col, "size"),
    )
    return agg

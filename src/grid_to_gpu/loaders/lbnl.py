"""Time-to-power proxy from LBNL "Queued Up" interconnection-queue data (2026 edition, data through 2025).

Source: https://emp.lbl.gov/queues  (CC BY 4.0, credit Lawrence Berkeley National Laboratory and GridTracker)
Download LBNL_Ix_Queue_Data_File_thru2025.xlsx into data/raw/ by hand; the server refuses scripted downloads.

Run:  uv run python -m grid_to_gpu.loaders.lbnl
Output: data/processed/lbnl_time_to_power.csv, one row per candidate state.

What it measures
- For generators that came online in the window, months from interconnection request (q_date)
  to commercial operation (on_date). That tracks how congested the local grid is.
- Caveat for the README: this is the queue for new generators, not for large loads like a data center.

Why partial pooling
- Some states have hundreds of completed projects, some have one or none. A raw state median
  trusts one project as much as hundreds.
- Each state's estimate is a blend of its own median and its grid region's median, weighted
  by evidence: w = n / (n + K). K was chosen after seeing the raw state medians but before
  any pooled estimate, and the 20 MW size filter was added after a first pooled run showed
  tiny projects skewing the West. Week 5 tests whether either choice changes the ranking.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from grid_to_gpu.regions import STATES

RAW_PATH = Path("data/raw/LBNL_Ix_Queue_Data_File_thru2025.xlsx")
SHEET = "03. Complete Queue Data"
OUT_PATH = Path("data/processed/lbnl_time_to_power.csv")

REQUIRED = ["q_status", "q_date", "on_date", "state", "region", "mw_1", "mw_2", "mw_3"]
COD_START, COD_END = 2018, 2025  # recent completions only: the process has slowed a lot since the 2000s
MAX_MONTHS = 240                 # a 20-year wait is a data error, not a queue
MIN_MW = 20                      # FERC's large-generator threshold. Smaller projects use fast-track procedures
                                 # (e.g. Montana's typical completion is ~4 MW) that a 300 MW campus never sees.
K = 20                           # pseudo-count: a state needs ~20 projects to count half as much as its region
DAYS_PER_MONTH = 30.44


class LBNLDataError(ValueError):
    """The queue data doesn't look like what the model expects."""


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"{path} not found. Download it from https://emp.lbl.gov/queues into data/raw/.")
    df = pd.read_excel(path, sheet_name=SHEET, header=1)  # row 1 is a "RETURN TO CONTENTS" link
    check_columns(df)
    return df


def check_columns(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise LBNLDataError(f"missing columns {missing}; the file layout may have changed")


def completed_waits(df: pd.DataFrame, start: int = COD_START, end: int = COD_END,
                    min_mw: float = MIN_MW) -> tuple[pd.DataFrame, dict]:
    """Large operational projects that came online in [start, end], with their wait in months.

    Returns the table and counts of rows excluded: 'small' (<= min_mw) and
    'impossible' (negative wait or > MAX_MONTHS).
    """
    check_columns(df)
    op = df[(df["q_status"] == "operational") & df["q_date"].notna() & df["on_date"].notna()].copy()
    op = op[op["on_date"].dt.year.between(start, end)]
    mw = op[["mw_1", "mw_2", "mw_3"]].sum(axis=1, min_count=1)
    small = ~(mw > min_mw)  # missing capacity counts as small: we can't show it is large
    op = op[~small]
    op["wait_months"] = (op["on_date"] - op["q_date"]).dt.days / DAYS_PER_MONTH
    bad = (op["wait_months"] < 0) | (op["wait_months"] > MAX_MONTHS)
    counts = {"small": int(small.sum()), "impossible": int(bad.sum())}
    return op.loc[~bad, ["state", "region", "wait_months"]].reset_index(drop=True), counts


def home_regions(df: pd.DataFrame, states: list[str]) -> pd.Series:
    """Each state's dominant grid region, by number of queue requests of any status."""
    sub = df[df["state"].isin(states)]
    absent = sorted(set(states) - set(sub["state"]))
    if absent:
        raise LBNLDataError(f"no queue requests at all for {absent}")
    return sub.groupby("state")["region"].agg(lambda s: s.value_counts().index[0])


def active_backlog_gw(df: pd.DataFrame, states: list[str]) -> pd.Series:
    """Capacity still waiting in the queue, a second congestion signal."""
    a = df[(df["q_status"] == "active") & df["state"].isin(states)]
    mw = a[["mw_1", "mw_2", "mw_3"]].sum(axis=1, min_count=1)
    return (mw.groupby(a["state"]).sum() / 1000).reindex(states, fill_value=0.0)


def pooled_wait(waits: pd.DataFrame, regions: pd.Series, states: list[str], k: float = K) -> pd.DataFrame:
    """Blend each state's median wait with its home region's median, weighted by n / (n + k)."""
    region_med = waits.groupby("region")["wait_months"].median()
    rows = []
    for s in states:
        region = regions[s]
        if region not in region_med:
            raise LBNLDataError(f"region {region!r} (home of {s}) has no completed projects in the window")
        own = waits.loc[waits["state"] == s, "wait_months"]
        n = len(own)
        w = n / (n + k)
        state_med = own.median() if n else float("nan")
        est = w * state_med + (1 - w) * region_med[region] if n else region_med[region]
        rows.append({
            "state": s,
            "region": region,
            "n_completed": n,
            "state_median_months": state_med,
            "region_median_months": region_med[region],
            "weight_on_state": w,
            "wait_months_est": est,
        })
    return pd.DataFrame(rows)


def build(df: pd.DataFrame, states: list[str] = STATES, k: float = K) -> tuple[pd.DataFrame, dict]:
    waits, counts = completed_waits(df)
    out = pooled_wait(waits, home_regions(df, states), states, k)
    out["active_backlog_gw"] = out["state"].map(active_backlog_gw(df, states))
    return out.sort_values("wait_months_est").reset_index(drop=True), counts


def main() -> pd.DataFrame:
    out, counts = build(load_raw())
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.round(3).to_csv(OUT_PATH, index=False)
    print(f"Excluded {counts['small']} completed projects of {MIN_MW} MW or less, "
          f"and {counts['impossible']} with impossible waits (<0 or >{MAX_MONTHS} months)")
    print(f"Completions {COD_START}-{COD_END}, K={K}. Estimated months from request to operation (fastest first):\n")
    show = out[["state", "region", "n_completed", "state_median_months", "region_median_months",
                "weight_on_state", "wait_months_est", "active_backlog_gw"]]
    print(show.round(1).to_string(index=False))
    return out


if __name__ == "__main__":
    main()

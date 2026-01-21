"""
Clean messy events CSV into the standard schema.

Run:
  pip install pandas python-dateutil
  python clean_events.py --in messy_data.csv --out events_clean.csv

It will:
- normalize is_online to True/False
- parse start/end datetimes into ISO with America/New_York timezone
- coerce cost_usd to int (default 0)
"""
import argparse
from pathlib import Path
import pandas as pd
from dateutil import parser
from zoneinfo import ZoneInfo

TZ = ZoneInfo("America/New_York")

def parse_bool(x):
    if pd.isna(x):
        return False
    s = str(x).strip().lower()
    return s in {"true","t","1","yes","y","online"}

def parse_dt(x):
    if pd.isna(x) or str(x).strip()=="":
        return None
    dt = parser.parse(str(x))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=TZ)
    else:
        dt = dt.astimezone(TZ)
    return dt.isoformat()

def main(in_path, out_path):
    df = pd.read_csv(in_path)

    df["is_online"] = df.get("is_online", False).apply(parse_bool)
    df["start_datetime"] = df["start_datetime"].apply(parse_dt)
    if "end_datetime" in df.columns:
        df["end_datetime"] = df["end_datetime"].apply(parse_dt)
    else:
        df["end_datetime"] = None

    # Make sure optional columns exist
    for col in ["venue_name","host_org","event_type","focus_tags","companies_attending","description","url","city","state"]:
        if col not in df.columns:
            df[col] = None

    df["cost_usd"] = pd.to_numeric(df.get("cost_usd", 0), errors="coerce").fillna(0).astype(int)

    # Keep standard column order
    cols = ["id","title","start_datetime","end_datetime","is_online","city","state",
            "venue_name","host_org","event_type","focus_tags","companies_attending",
            "cost_usd","description","url"]
    df = df[cols]

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote cleaned events to: {out_path}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="Input messy CSV")
    ap.add_argument("--out", dest="out", required=True, help="Output clean CSV")
    args = ap.parse_args()
    main(args.inp, args.out)

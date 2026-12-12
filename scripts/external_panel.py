"""Convert a pinned, independently captured public historical dataset to an as-of panel.

No exchange connectivity or order execution. Input is a static local Parquet file.
Only October evaluation uses this data; fitting stays on the June cohort.
"""
from pathlib import Path
import argparse
import hashlib
import json
import urllib.request
import numpy as np
import pandas as pd

URL = "https://huggingface.co/datasets/polyorderbooks/polymarket-crypto-btc-5min-250ms-l2/resolve/da05a396d41d8065dd3712ef9d6c18f1cf03e7dd/btc.parquet"
SHA256 = "c82733d9174b451919e9bd08db508af620123d2de5376f75db815be1f82b1acf"

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def milliseconds(series):
    return pd.to_datetime(series, utc=True).dt.as_unit("ms").astype("int64")

def panel(path):
    if digest(path) != SHA256:
        raise ValueError("Pinned input SHA256 mismatch")
    d = pd.read_parquet(path, columns=["market_slug", "outcome", "is_winning_outcome",
        "market_end_at", "captured_at", "best_bid", "best_ask", "crossed"])
    d = d.loc[d["outcome"].eq("Up")].copy()
    d["end"] = milliseconds(d["market_end_at"])
    d["ts"] = milliseconds(d["captured_at"])
    rows = []
    for slug, g in d.groupby("market_slug", sort=False):
        if g["end"].nunique() != 1 or g["is_winning_outcome"].nunique() != 1:
            raise ValueError("Inconsistent metadata: " + slug)
        end = int(g["end"].iloc[0]); start = int(slug.rsplit("-", 1)[1]) * 1000
        if end - start != 300_000:
            raise ValueError("Unexpected contract interval: " + slug)
        g = g.sort_values("ts", kind="stable")
        # If duplicates share a bucket, keep no quote at that bucket rather than
        # pretending to know intra-bucket ordering.
        times = g["ts"].to_numpy()
        obs = []
        for delta in (60_000, 120_000, 180_000):
            anchor = start + delta
            # Captured_at is floored to a 250 ms bucket; use only complete prior buckets.
            j = int(np.searchsorted(times, anchor - 250, side="right")) - 1
            if j < 0 or times[j] < start or anchor - times[j] > 45_000:
                obs.append(None); continue
            if j > 0 and times[j] == times[j-1]:
                obs.append(None); continue
            x = g.iloc[j]
            bid, ask = x["best_bid"], x["best_ask"]
            if pd.isna(bid) or pd.isna(ask) or bool(x["crossed"]) or not 0 <= bid < ask <= 1:
                obs.append(None); continue
            obs.append([int(times[j]), float(bid), float(ask)])
        # Source has scheduled close, not timestamp at which label became public.
        # Do not invent a resolution time. External rows are never used to fit.
        rows.append(dict(id=slug, open=start, close=end, resolved=None,
                         y=int(g["is_winning_outcome"].iloc[0]), q=obs))
    rows.sort(key=lambda r:r["open"])
    if len(rows) != 862 or len({r["open"] for r in rows}) != len(rows):
        raise ValueError("Unexpected external cohort")
    return rows

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, default=Path("btc.parquet"))
    parser.add_argument("--output", type=Path, default=Path("external_panel.json"))
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download and not args.parquet.exists():
        args.parquet.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, args.parquet)
    result = panel(args.parquet)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print("External cohort:", len(result), "contracts; source SHA256:", SHA256)

if __name__ == "__main__":
    main()

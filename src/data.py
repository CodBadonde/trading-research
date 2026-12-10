"""Download S&P 500 membership history (Wikipedia) and daily prices (Yahoo) into SQLite.

Free data, so it carries survivorship bias: shares that were delisted or acquired are
often missing from Yahoo. The script measures and reports that gap rather than hiding it.

Usage: python -I src/data.py [--start 2003-01-01]
"""
import argparse
import io
import sqlite3
import sys
import time
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "market.db"
WIKI = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
WIKI_HIST = "https://en.wikipedia.org/wiki/Historical_components_of_the_S%26P_500"
UA = {"User-Agent": "research-script/0.1 (personal research)"}
EXTRA = ["^GSPC", "SPY", "GBPUSD=X", "VWRL.L"]  # regime filter, benchmarks, FX


def yahoo_symbol(t: str) -> str:
    return t.strip().replace(".", "-")


def fetch_membership():
    current = pd.read_html(io.StringIO(requests.get(WIKI, headers=UA, timeout=30).text))[0]
    # the change log moved to its own page in August 2026
    changes = pd.read_html(io.StringIO(requests.get(WIKI_HIST, headers=UA, timeout=30).text))[0]
    changes = changes.iloc[:, :6]
    current = current.rename(columns={"Symbol": "ticker", "GICS Sector": "sector", "Security": "name"})
    current = current[["ticker", "name", "sector"]].copy()
    current["ticker"] = current["ticker"].map(yahoo_symbol)

    # changes table has a two-level header: Date | Added(Ticker, Security) | Removed(Ticker, Security) | Reason
    changes.columns = ["date", "added", "added_name", "removed", "removed_name", "reason"]
    changes["date"] = pd.to_datetime(changes["date"], errors="coerce")
    changes = changes.dropna(subset=["date"])
    for c in ("added", "removed"):
        changes[c] = changes[c].where(changes[c].notna(), None)
        changes[c] = changes[c].map(lambda x: yahoo_symbol(x) if isinstance(x, str) and x.strip() else None)
    return current, changes[["date", "added", "added_name", "removed", "removed_name", "reason"]]


def membership_intervals(current, changes, start):
    """Walk back from today's list through the change log to get (ticker, from, to) intervals."""
    members = set(current["ticker"])
    end_of = {t: None for t in members}  # None = still a member
    intervals = []
    for _, row in changes.sort_values("date", ascending=False).iterrows():
        d = row["date"]
        if d < pd.Timestamp(start):
            break
        added = row["added"] if isinstance(row["added"], str) else None
        removed = row["removed"] if isinstance(row["removed"], str) else None
        if added and added in members:
            intervals.append((added, d, end_of.pop(added)))
            members.discard(added)
        if removed and removed not in members:
            members.add(removed)
            end_of[removed] = d
    for t in members:
        intervals.append((t, pd.Timestamp(start), end_of.get(t)))
    df = pd.DataFrame(intervals, columns=["ticker", "start", "end"])
    return df


def download_prices(tickers, start):
    frames, missing = [], []
    for i in range(0, len(tickers), 50):
        batch = tickers[i:i + 50]
        data = yf.download(batch, start=start, auto_adjust=True, actions=False, group_by="ticker",
                           progress=False, threads=True)
        for t in batch:
            try:
                d = data[t] if len(batch) > 1 else data
                d = d.dropna(how="all")
            except KeyError:
                d = pd.DataFrame()
            if d.empty:
                missing.append(t)
                continue
            d = d.reset_index().rename(columns=str.lower)
            d["ticker"] = t
            frames.append(d[["ticker", "date", "open", "high", "low", "close", "volume"]])
        print(f"  {min(i + 50, len(tickers))}/{len(tickers)} tickers", file=sys.stderr)
        time.sleep(1)
    return pd.concat(frames, ignore_index=True), missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2003-01-01")
    args = ap.parse_args()
    DB.parent.mkdir(parents=True, exist_ok=True)

    current, changes = fetch_membership()
    intervals = membership_intervals(current, changes, args.start)
    tickers = sorted(set(intervals["ticker"]) | set(EXTRA))
    print(f"{len(current)} current members, {len(intervals['ticker'].unique())} members since {args.start}",
          file=sys.stderr)

    prices, missing = download_prices(tickers, args.start)
    prices["date"] = pd.to_datetime(prices["date"]).dt.tz_localize(None).dt.strftime("%Y-%m-%d")

    with sqlite3.connect(DB) as con:
        prices.to_sql("prices", con, if_exists="replace", index=False)
        current.to_sql("current_members", con, if_exists="replace", index=False)
        changes.assign(date=changes["date"].dt.strftime("%Y-%m-%d")).to_sql(
            "index_changes", con, if_exists="replace", index=False)
        iv = intervals.copy()
        iv["start"] = iv["start"].dt.strftime("%Y-%m-%d")
        iv["end"] = iv["end"].map(lambda x: x.strftime("%Y-%m-%d") if pd.notna(x) else None)
        iv.to_sql("membership", con, if_exists="replace", index=False)
        pd.DataFrame({"ticker": missing}).to_sql("missing_prices", con, if_exists="replace", index=False)
        con.execute("CREATE INDEX IF NOT EXISTS ix_prices ON prices(ticker, date)")

    hist = set(intervals["ticker"]) - set(current["ticker"])
    miss_hist = [t for t in missing if t in hist]
    print(f"rows={len(prices)} missing={len(missing)} "
          f"(former members missing: {len(miss_hist)} of {len(hist)})")


if __name__ == "__main__":
    main()

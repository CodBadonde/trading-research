"""Weekly strategy family v1.1 (see rulebook/v1.1-preregistration.md).

Usage: python -I src/weekly.py --variant W1 [--from 2010-01-01] [--to 2021-12-09] [--cost-mult 1] [--tag name]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest as b  # noqa: E402  (reuses data loading, indicators and cost settings)

ROOT = b.ROOT
SLOTS = 10
NON_STOCKS = ("^GSPC", "SPY", "GBPUSD=X", "VWRL.L")


def build():
    px, mem, cur = b.load()
    wide, ind = b.prepare(px)
    C = wide["close"]
    days = C.index
    week = pd.Series(days, index=days).groupby(days.to_period("W-FRI")).max()
    wdays = pd.DatetimeIndex(week.values)
    stocks = [t for t in C.columns if t not in NON_STOCKS]
    member = b.member_mask(mem, days, stocks)
    Wc = C.loc[wdays]
    S = Wc[stocks]
    w = {
        "close": Wc,
        "sma30": S.rolling(30, min_periods=30).mean(),
        "sma40": S.rolling(40, min_periods=40).mean(),
        "ret26": S / S.shift(26) - 1,
        "ret26x1": S.shift(1) / S.shift(27) - 1,
        "ret1": S / S.shift(1) - 1,
        "high52": S >= S.rolling(52, min_periods=52).max(),
        "low10prev": S.shift(1).rolling(10, min_periods=10).min(),
        "idx_ok": Wc["^GSPC"] > Wc["^GSPC"].rolling(40, min_periods=40).mean(),
        "eligible": (member.loc[wdays] & (S > b.RULES["universe"]["min_price_usd"])
                     & (ind["dollar_vol"].loc[wdays, stocks] > b.RULES["universe"]["min_avg_dollar_volume_usd"])),
    }
    w["sma30_rising"] = w["sma30"] > w["sma30"].shift(1)
    return wide, w, dict(zip(cur["ticker"], cur["sector"])), stocks


def decide(variant, d, held, w):
    """Return (sell set, ordered buy list) from information at week-end d."""
    el = w["eligible"].loc[d].fillna(False)
    close = w["close"].loc[d].reindex(el.index)
    if variant == "W5":
        on = bool(w["idx_ok"].loc[d])
        return ({"SPY"} if (not on and "SPY" in held) else set()), (["SPY"] if (on and "SPY" not in held) else [])

    sells = set()
    if variant == "W1":
        rank = w["ret26x1"].loc[d][el].dropna().sort_values(ascending=False)
        top50 = set(rank.index[:50])
        sells = {t for t in held if t not in top50}
        buys = [t for t in rank.index if t not in held] if w["idx_ok"].loc[d] else []
    elif variant == "W2":
        r26 = w["ret26"].loc[d]
        cut = r26[el].quantile(0.8)
        sells = {t for t in held if not (close.get(t, np.nan) >= w["sma30"].loc[d].get(t, np.nan))}
        ok = el & (close > w["sma30"].loc[d]) & w["sma30_rising"].loc[d] & (r26 >= cut)
        buys = [t for t in r26[ok].sort_values(ascending=False).index if t not in held]
    elif variant == "W3":
        r26 = w["ret26"].loc[d]
        sells = {t for t in held if not (close.get(t, np.nan) >= w["low10prev"].loc[d].get(t, np.nan))}
        ok = el & w["high52"].loc[d].fillna(False)
        buys = [t for t in r26[ok].sort_values(ascending=False).index if t not in held]
    elif variant == "W4":
        sells = set(held)
        ok = el & (close > w["sma40"].loc[d])
        buys = list(w["ret1"].loc[d][ok].dropna().sort_values().index)
    else:
        raise ValueError(variant)
    return sells, buys


def run(variant, cost_mult=1.0, start="2010-01-01", end="2021-12-09", data=None):
    wide, w, sector, stocks = data or build()
    O, C = wide["open"], wide["close"]
    fx = C["GBPUSD=X"]
    days = C.index
    cc = b.RULES["costs"]
    side = (cc["half_spread_pct_each_side"] + cc["slippage_pct_each_side"]) / 100 * cost_mult
    fxf = cc["fx_fee_pct_each_conversion"] / 100 * cost_mult
    sec = cc["sec_fee_pct_on_sells"] / 100 * cost_mult
    gbp_etf = variant == "W5"  # UCITS tracker in GBP: no FX fee, no SEC fee
    f_fx, f_sec = (0.0, 0.0) if gbp_etf else (fxf, sec)

    wdays = w["close"].index
    wdays = wdays[(wdays >= start) & (wdays <= end)]
    cash = float(b.RULES["account"]["starting_capital"])
    pos, trades, curve = {}, [], []

    def last_px(t, day):
        s = C[t].loc[:day].dropna()
        return s.iloc[-1] if len(s) else np.nan

    def value(day):
        v = cash
        for t, p in pos.items():
            v += p["sh"] * last_px(t, day) / fx.at[day] * (1 - f_fx)
        return v

    for i, d in enumerate(wdays):
        eq = value(d)
        curve.append({"date": d.date(), "equity_gbp": eq, "positions": len(pos),
                      "spy_gbp": C.at[d, "SPY"] / fx.at[d]})
        if i == len(wdays) - 1:
            break
        nxt = days[days.get_loc(d) + 1]
        held = set(pos)
        sells, buys = decide(variant, d, held, w)
        # data has ended for a holding (delisted / acquired): exit at the last price
        sells |= {t for t in held if np.isnan(C.at[d, t])}
        for t in sells:
            p = pos.pop(t)
            op = O.at[nxt, t]
            raw = op if not np.isnan(op) else last_px(t, d)
            gbp = p["sh"] * raw * (1 - side) * (1 - f_sec) / fx.at[nxt] * (1 - f_fx)
            cash += gbp
            trades.append({"ticker": t, "entry_date": p["date"].date(), "exit_date": nxt.date(),
                           "entry_px": p["px"], "exit_px": raw, "weeks": p["weeks"],
                           "cost_gbp": round(p["gbp"], 2), "pnl_gbp": round(gbp - p["gbp"], 2),
                           "ret_pct": round(100 * (gbp / p["gbp"] - 1), 3)})
        for p in pos.values():
            p["weeks"] += 1
        slots = (1 if gbp_etf else SLOTS) - len(pos)
        eq_now = value(d)
        for t in buys:
            if slots <= 0:
                break
            op = O.at[nxt, t]
            if t in pos or np.isnan(op):
                continue
            gbp = min(eq_now if gbp_etf else eq_now / SLOTS, cash)
            if gbp < 1:
                break
            sh = gbp * fx.at[nxt] * (1 - f_fx) / (op * (1 + side))
            cash -= gbp
            pos[t] = {"sh": sh, "px": op, "gbp": gbp, "date": nxt, "weeks": 0}
            slots -= 1

    return pd.DataFrame(curve).set_index("date"), pd.DataFrame(trades)


def wstats(s):
    r = s.pct_change().dropna()
    years = (pd.Timestamp(s.index[-1]) - pd.Timestamp(s.index[0])).days / 365.25
    return {"final": round(float(s.iloc[-1]), 0),
            "cagr_pct": round(100 * ((s.iloc[-1] / s.iloc[0]) ** (1 / years) - 1), 2),
            "max_drawdown_pct": round(100 * float((s / s.cummax() - 1).min()), 1),
            "sharpe": round(float(r.mean() / r.std() * np.sqrt(52)), 2) if r.std() > 0 else None}


def summarise(eq, tr):
    years = (pd.Timestamp(eq.index[-1]) - pd.Timestamp(eq.index[0])).days / 365.25
    spy = eq["spy_gbp"] / eq["spy_gbp"].iloc[0] * b.RULES["account"]["starting_capital"]
    out = {"period": f"{eq.index[0]} to {eq.index[-1]}", "strategy": wstats(eq["equity_gbp"]),
           "spy_buy_and_hold_gbp": wstats(spy)}
    if len(tr):
        out["trades"] = {"count": len(tr), "per_year": round(len(tr) / years, 1),
                         "win_rate_pct": round(100 * (tr.pnl_gbp > 0).mean(), 1),
                         "avg_trade_pct": round(tr.ret_pct.mean(), 2),
                         "avg_weeks": round(tr.weeks.mean(), 1),
                         "avg_positions": round(eq.positions.mean(), 2)}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", nargs="+", default=["W1", "W2", "W3", "W4", "W5"])
    ap.add_argument("--cost-mult", type=float, nargs="+", default=[0, 1, 2])
    ap.add_argument("--from", dest="start", default="2010-01-01")
    ap.add_argument("--to", dest="end", default="2021-12-09")
    ap.add_argument("--tag", default="dev")
    a = ap.parse_args()
    data = build()
    results = {}
    for v in a.variant:
        for m in a.cost_mult:
            eq, tr = run(v, m, a.start, a.end, data)
            key = f"{a.tag}_{v}_cost{m:g}x"
            eq.to_csv(ROOT / "reports" / f"{key}_equity.csv")
            tr.to_csv(ROOT / "reports" / f"{key}_trades.csv", index=False)
            results[key] = summarise(eq, tr)
            print(key, json.dumps(results[key], default=str), flush=True)
    (ROOT / "reports" / f"{a.tag}_weekly_summary.json").write_text(json.dumps(results, indent=2, default=str))

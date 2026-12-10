"""Backtest rulebook v1.0 on the SQLite data, with Trading 212 costs, in GBP.

Usage: python -I src/backtest.py [--cost-mult 1.0] [--from 2004-01-01] [--to 2026-12-31] [--tag name]
Writes reports/<tag>_trades.csv, reports/<tag>_equity.csv and prints a JSON summary.
"""
import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "market.db"
RULES = json.loads((ROOT / "rulebook" / "v1.0.json").read_text())


# ---------- indicators ----------
def rsi_wilder(close: pd.Series, n: int) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(dn != 0, 100.0)


def atr(h, l, c, n):
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def load():
    con = sqlite3.connect(DB)
    px = pd.read_sql("SELECT * FROM prices", con, parse_dates=["date"])
    mem = pd.read_sql("SELECT * FROM membership", con, parse_dates=["start", "end"])
    cur = pd.read_sql("SELECT * FROM current_members", con)
    con.close()
    return px, mem, cur


def prepare(px):
    u, t = RULES["universe"], RULES
    wide = {f: px.pivot(index="date", columns="ticker", values=f).sort_index()
            for f in ("open", "high", "low", "close", "volume")}
    # trade on the US calendar only; FX is carried forward onto US trading days
    us_days = wide["close"]["^GSPC"].dropna().index
    fx_full = wide["close"]["GBPUSD=X"].ffill()
    wide = {f: w.reindex(us_days) for f, w in wide.items()}
    wide["close"]["GBPUSD=X"] = fx_full.reindex(us_days).ffill()
    c = wide["close"]
    ind = {
        "sma200": c.rolling(t["trend_filter"]["sma_days"], min_periods=t["trend_filter"]["sma_days"]).mean(),
        "sma5": c.rolling(t["profit_exit"]["sma_days"]).mean(),
        "rsi": c.apply(lambda s: rsi_wilder(s.dropna(), t["entry_trigger"]["rsi_days"]).reindex(s.index)),
        "atr": pd.DataFrame({k: atr(wide["high"][k], wide["low"][k], c[k], t["stop"]["atr_days"])
                             for k in c.columns}),
        "dollar_vol": (c * wide["volume"]).rolling(u["avg_volume_days"]).mean(),
    }
    return wide, ind


def member_mask(mem, dates, tickers):
    m = pd.DataFrame(False, index=dates, columns=tickers)
    for _, r in mem.iterrows():
        if r["ticker"] not in m.columns:
            continue
        end = r["end"] if pd.notna(r["end"]) else dates[-1] + pd.Timedelta(days=1)
        m.loc[(dates >= r["start"]) & (dates < end), r["ticker"]] = True
    return m


def run(cost_mult=1.0, start="2004-01-01", end="2100-01-01"):
    px, mem, cur = load()
    wide, ind = prepare(px)
    dates = wide["close"].index
    dates = dates[(dates >= start) & (dates <= end)]
    stocks = [t for t in wide["close"].columns if not t.startswith("^") and t not in ("SPY", "GBPUSD=X", "VWRL.L")]
    member = member_mask(mem, wide["close"].index, stocks)
    sector = dict(zip(cur["ticker"], cur["sector"]))

    fx = wide["close"]["GBPUSD=X"].ffill()  # USD per GBP
    idx = wide["close"]["^GSPC"]
    idx_ok = idx > idx.rolling(RULES["market_filter"]["sma_days"]).mean()

    cc = RULES["costs"]
    fx_fee = cc["fx_fee_pct_each_conversion"] / 100 * cost_mult
    side = (cc["half_spread_pct_each_side"] + cc["slippage_pct_each_side"]) / 100 * cost_mult
    sec = cc["sec_fee_pct_on_sells"] / 100 * cost_mult
    sz = RULES["sizing"]

    cash = float(RULES["account"]["starting_capital"])  # GBP
    positions = {}  # ticker -> dict
    pending = []    # orders for next open
    trades, equity_rows = [], []
    O, H, L, C = wide["open"], wide["high"], wide["low"], wide["close"]

    def mark(day):
        val = cash
        for t, p in positions.items():
            px_ = C.at[day, t]
            if np.isnan(px_):
                px_ = p["last"]
            p["last"] = px_
            val += p["shares"] * px_ / fx.at[day] * (1 - fx_fee)
        return val

    def close_pos(t, day, raw_px, reason):
        nonlocal cash
        p = positions.pop(t)
        fill = raw_px * (1 - side)
        usd = p["shares"] * fill * (1 - sec)
        gbp = usd / fx.at[day] * (1 - fx_fee)
        cash += gbp
        pnl = gbp - p["cost_gbp"]
        trades.append({"ticker": t, "sector": sector.get(t, "Unknown"), "signal_date": p["signal_date"].date(),
                       "entry_date": p["entry_date"].date(), "entry_px": p["entry_px"], "stop": p["stop"],
                       "exit_date": day.date(), "exit_px": raw_px, "reason": reason, "days": p["days"],
                       "cost_gbp": round(p["cost_gbp"], 2), "proceeds_gbp": round(gbp, 2),
                       "pnl_gbp": round(pnl, 2), "ret_pct": round(100 * pnl / p["cost_gbp"], 3),
                       "r_multiple": round(pnl / p["risk_gbp"], 3)})

    for i, day in enumerate(dates):
        # 1. fills at today's open: exits first, then entries
        for order in [o for o in pending if o["type"] == "exit"]:
            t = order["ticker"]
            if t in positions:
                op = O.at[day, t]
                if np.isnan(op):
                    op = positions[t]["last"]
                close_pos(t, day, op, order["reason"])
        for order in [o for o in pending if o["type"] == "entry"]:
            t = order["ticker"]
            op = O.at[day, t]
            if np.isnan(op) or t in positions:
                continue
            fill = op * (1 + side)
            stop = order["stop"]
            if fill <= stop:
                continue
            cost_gbp = order["gbp"]
            if cost_gbp > cash:
                cost_gbp = cash
            if cost_gbp < 1:
                continue
            usd = cost_gbp * fx.at[day] * (1 - fx_fee)
            shares = usd / fill
            cash -= cost_gbp
            positions[t] = {"shares": shares, "entry_px": op, "stop": stop, "cost_gbp": cost_gbp,
                            "risk_gbp": order["risk_gbp"], "signal_date": order["signal_date"],
                            "entry_date": day, "days": 0, "last": op}
        pending = []

        # 2. intraday stops (stop assumed first if ambiguous)
        for t in list(positions):
            p = positions[t]
            lo, op = L.at[day, t], O.at[day, t]
            if np.isnan(lo):
                continue
            if lo <= p["stop"]:
                raw = op if (p["entry_date"] != day and op <= p["stop"]) else p["stop"]
                close_pos(t, day, raw, "stop")

        # 3. end of day: count days, schedule exits
        for t, p in positions.items():
            if np.isnan(C.at[day, t]):
                continue
            p["days"] += 1
            if C.at[day, t] > ind["sma5"].at[day, t]:
                pending.append({"type": "exit", "ticker": t, "reason": "profit"})
            elif p["days"] >= RULES["time_exit"]["max_trading_days"]:
                pending.append({"type": "exit", "ticker": t, "reason": "time"})
        eq = mark(day)
        equity_rows.append({"date": day.date(), "equity_gbp": eq, "cash_gbp": cash, "positions": len(positions)})

        # 4. signals for tomorrow's open
        if not idx_ok.get(day, False) or i == len(dates) - 1:
            continue
        exiting = {o["ticker"] for o in pending}
        held = [t for t in positions if t not in exiting]
        slots = sz["max_positions"] - len(held)
        if slots <= 0:
            continue
        c = C.loc[day, stocks]
        ok = (member.loc[day, stocks] & (c > RULES["universe"]["min_price_usd"])
              & (ind["dollar_vol"].loc[day, stocks] > RULES["universe"]["min_avg_dollar_volume_usd"])
              & (c > ind["sma200"].loc[day, stocks])
              & (ind["rsi"].loc[day, stocks] < RULES["entry_trigger"]["rsi_below"]))
        cands = ind["rsi"].loc[day, stocks][ok.fillna(False)].sort_values()
        open_risk = sum(max(0.0, (positions[t]["last"] - positions[t]["stop"]) * positions[t]["shares"]
                            / fx.at[day]) for t in held)
        sec_count = pd.Series([sector.get(t, "Unknown:" + t) for t in held]).value_counts().to_dict()
        for t in cands.index:
            if slots <= 0 or t in positions:
                continue
            s = sector.get(t, "Unknown:" + t)
            if sec_count.get(s, 0) >= sz["max_per_sector"]:
                continue
            stop = c[t] - RULES["stop"]["atr_multiple"] * ind["atr"].at[day, t]
            per_share_risk_gbp = (c[t] - stop) / fx.at[day]
            if per_share_risk_gbp <= 0:
                continue
            risk_gbp = sz["risk_per_trade_pct"] / 100 * eq
            if open_risk + risk_gbp > sz["max_total_risk_pct"] / 100 * eq:
                break
            gbp = min(risk_gbp / per_share_risk_gbp * c[t] / fx.at[day], sz["max_position_pct"] / 100 * eq)
            risk_gbp = gbp / (c[t] / fx.at[day]) * per_share_risk_gbp
            pending.append({"type": "entry", "ticker": t, "stop": stop, "gbp": gbp, "risk_gbp": risk_gbp,
                            "signal_date": day})
            open_risk += risk_gbp
            sec_count[s] = sec_count.get(s, 0) + 1
            slots -= 1

    eq = pd.DataFrame(equity_rows).set_index("date")
    tr = pd.DataFrame(trades)
    # benchmark: SPY total return converted to GBP (index fund held throughout, one FX fee in)
    spy = (C["SPY"] / fx).loc[dates].ffill()
    bench = RULES["account"]["starting_capital"] * spy / spy.iloc[0] * (1 - 0.0015)
    eq["spy_gbp"] = bench.values
    return eq, tr


def stats(series):
    r = series.pct_change().dropna()
    years = len(series) / 252
    cagr = (series.iloc[-1] / series.iloc[0]) ** (1 / years) - 1
    dd = (series / series.cummax() - 1).min()
    sharpe = r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan
    return {"final": round(series.iloc[-1], 0), "cagr_pct": round(100 * cagr, 2),
            "max_drawdown_pct": round(100 * dd, 1), "sharpe": round(sharpe, 2)}


def summarise(eq, tr):
    out = {"period": f"{eq.index[0]} to {eq.index[-1]}", "strategy": stats(eq["equity_gbp"]),
           "spy_buy_and_hold_gbp": stats(eq["spy_gbp"])}
    if len(tr):
        wins, losses = tr[tr.pnl_gbp > 0], tr[tr.pnl_gbp <= 0]
        r = tr["r_multiple"]
        out["trades"] = {
            "count": len(tr), "win_rate_pct": round(100 * len(wins) / len(tr), 1),
            "avg_win_pct": round(wins.ret_pct.mean(), 2), "avg_loss_pct": round(losses.ret_pct.mean(), 2),
            "avg_trade_pct": round(tr.ret_pct.mean(), 3),
            "expectancy_R": round(r.mean(), 3),
            "t_stat_R": round(r.mean() / (r.std() / np.sqrt(len(r))), 2),
            "exits": tr.reason.value_counts().to_dict(),
            "avg_days": round(tr.days.mean(), 1),
            "time_in_market_pct": round(100 * (eq.positions > 0).mean(), 1),
            "avg_positions": round(eq.positions.mean(), 2),
        }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cost-mult", type=float, default=1.0)
    ap.add_argument("--from", dest="start", default="2004-01-01")
    ap.add_argument("--to", dest="end", default="2100-01-01")
    ap.add_argument("--tag", default="run")
    a = ap.parse_args()
    eq, tr = run(a.cost_mult, a.start, a.end)
    (ROOT / "reports").mkdir(exist_ok=True)
    eq.to_csv(ROOT / "reports" / f"{a.tag}_equity.csv")
    tr.to_csv(ROOT / "reports" / f"{a.tag}_trades.csv", index=False)
    print(json.dumps(summarise(eq, tr), indent=2, default=str))

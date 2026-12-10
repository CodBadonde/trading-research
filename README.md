# Trading research (paper only)

Evidence-based research for a rules-based swing strategy on S&P 500 shares, costed for Trading 212.
No live trading and no broker connection. Design doc: https://claude.ai/artifact/8triLL8Zvc4QMPgejLzYiN

- `rulebook/v1.0.json` – frozen rules agreed 2026-12-10. Never edit; add a new version file.
- `src/data.py` – S&P 500 membership history (Wikipedia) and daily prices (Yahoo) into `data/market.db`.
- `src/backtest.py` – backtest of v1.0 in GBP with FX fee, spread, slippage and SEC fee.
- `reports/` – backtest outputs.

Known limitation: free Yahoo data lacks most delisted shares, so backtests are survivorship-biased (optimistic).

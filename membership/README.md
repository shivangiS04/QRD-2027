# Point-in-time index membership

Used only by the survivorship check `QRD_PIT=1 python run_backtest.py` (outputs in
`results/pit/`, `results/nifty100/pit/`). The main results use today's constituents.

## Format

One row per membership spell, in `nifty50.csv` (Nifty 50) and `niftynext50.csv` (Nifty Next 50):

```csv
ticker,start,end
RELIANCE.NS,2005-01-01,
ZEEL.NS,2005-01-01,2022-03-31
ZEEL.NS,2007-06-01,2008-03-28
```

- `ticker`: Yahoo Finance symbol (`.NS`). Use the symbol under which Yahoo has the history;
  renamed stocks may need their old symbol (see `TICKER_ALIASES` in `config.py`).
- `start`: first trading day as a member (NSE *effective* date), inclusive.
- `end`: first trading day *no longer* a member (effective date of the exclusion), exclusive.
  Leave blank if still a member.
- A stock that left and re-entered has one row per spell. The example rows above are
  illustrative only, not real dates.

Use effective dates, not announcement dates. NSE announces changes about four weeks ahead,
so an effective date is known before it applies and using it is not look-ahead.

## Sources

- NSE Indices press releases, "Change in constituents" / semi-annual index reviews
  (niftyindices.com, Resources → Press Releases), for every change since 2005.
- Today's list (`ind_nifty50list.csv`, `ind_niftynext50list.csv`) to check the end state:
  members with a blank `end` must match it.

## Checks

`run_backtest.py` validates the file and logs:

- spells whose `end` is not after `start`, and overlapping spells of the same stock;
- month-ends where the member count is not 50 (Nifty 50) or 100 (Nifty 100);
- **price coverage**: the share of member-days that have a Yahoo price. Delisted stocks
  (e.g. merged or suspended companies) may have no Yahoo history; they then drop out of the
  universe, which leaves some survivorship bias. Report this share with the results.

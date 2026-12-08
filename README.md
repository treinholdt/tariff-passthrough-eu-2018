# Tariff pass-through: the 2018 EU retaliatory tariffs

Replication package for the empirical chapter of my bachelor's thesis, *Tariffs, Inflation
and Output: Evidence from the Post-2018 Trade War Period* (B.Sc. Economics and Business
Administration, Goethe University Frankfurt).

**The question.** When the EU put retaliatory duties of 25% on 182 US product lines in June
2018, who actually paid them — did US exporters cut their pre-duty prices to keep the business,
or did EU importers absorb the full duty?

**The approach.** A difference-in-differences design on monthly Eurostat Comext microdata at
the 8-digit Combined Nomenclature level: imports of the targeted products from the US are
compared with imports of *the same* products from five untargeted origins (Canada, Switzerland,
Japan, China, Norway), January 2017 to December 2019. Roughly 36,000 product–origin–month
observations, complemented by an event study in levels.

**The findings.** Pre-duty US export prices do not fall relative to the control origins at any
horizon — so the duty was passed through to EU importers rather than absorbed abroad. Import
quantities and values break sharply in the month the duty took effect and stay down, by about
56% and 46% respectively. Scaled against euro-area household consumption, however, the direct
first-round contribution to HICP inflation is around 0.01 percentage points: a large relative
effect inside a very small slice of trade.

![Event study estimates](Event_Study.png)

## What is in here

| File | Purpose |
|------|---------|
| `regression-2.py` | Main difference-in-differences specification (Table 1) and extensive-margin diagnostics |
| `robustness.py` | Alternative control groups and product coverage (Table 2); imports `regression-2.py` |
| `EventStudy2.py` | Event-study estimation in levels (Figure 5), writes `event_study_coefs.csv` |
| `Price_Graph.py` | Import unit values before and after duty (Figures 2 and 3) |
| `Value_Graph.py` | Import values by product group (Figure 4) |
| `Data_US.csv` | Treated imports, partner = US |
| `Data_Other.csv` | Baseline control origins: CA, CH, JP, CN, NO |
| `Robustheitsgruppe.csv` | Value-based control group: BR, CN, IN, TR (robustness only) |
| `Tariff_Codes.csv` | CN8 code to additional duty, transcribed from Reg. (EU) 2018/886 |

`Event_Study.png` is committed so the main result is visible here. Every other output —
tables, figures, coefficient files — is written when you run the scripts.

## Running it

```bash
pip install -r requirements.txt
python regression-2.py      # Table 1
python robustness.py        # Table 2
python EventStudy2.py       # Figure 5
python Price_Graph.py       # Figures 2 and 3 (set TARIFF_INCLUSIVE = True for Figure 3)
python Value_Graph.py       # Figure 4
```

All scripts read the CSVs from their own directory, so keep the files together. There are no
other arguments and no configuration.

`regression-2.py` prints a `divide by zero encountered in log` warning on startup. That is
expected: trade flows that fall to zero have no log and are dropped from the log
specifications, which is exactly why the inverse-hyperbolic-sine columns exist alongside them.

## Notes on the method

The two-way fixed-effect estimator and the cluster-robust standard errors are implemented from
scratch — alternating demeaning over product and partner-year means until convergence, then a
sandwich estimator clustered on CN8 with a small-sample correction. No econometrics package is
involved, so the results do not depend on which version of which library is installed.

The CSVs are frozen Comext extracts (dataset DS-059322). Do not re-download them to reproduce
these numbers: Comext revises trade figures over time, so a fresh extract will not match.

## Data source

Eurostat Comext, dataset DS-059322, extracted July 2026 via the Easy Comext interface.
Tariff lines and rates from Commission Implementing Regulation (EU) 2018/886.

## Author

Tom Reinholdt — B.Sc. Economics and Business Administration, Goethe University Frankfurt.
Thesis submitted July 2026, supervised by Prof. Volker Wieland, Ph.D.

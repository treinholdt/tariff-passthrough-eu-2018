"""
=============================================================================
 ROBUSTNESS CHECKS -- alternative control groups and product coverage
=============================================================================
Re-estimates the Table 1 specification under five designs:

    (A) Baseline          : control = CA, CH, JP, CN, NO   (as in the thesis)
    (B) Baseline w/o NO   : control = CA, CH, JP, CN
    (C) Value-based       : control = CN, TR, IN, BR
                            (largest non-US suppliers by 2017 import value;
                             GB excluded -- single market / Intrastat)
    (D) Baseline, no steel: HS chapters 72/73/76 dropped
    (E) Value-based, no steel

Reuses the estimator and data pipeline from the main regression script, so
the only thing that varies across specifications is the sample.

Requires in the SAME directory as this file:
    regression-2.py                      -- the main script
    Data_US.csv                          -- treated (US) levels
    Data_Other.csv                       -- baseline control levels
    Rebustheitsgruppe.csv                -- value-based control levels
    Tariff_Codes.csv                     -- CN8 -> duty lookup

Run:  python robustness.py
Writes: robustness_table.tex
=============================================================================
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# 0. Locate everything relative to THIS file
# -----------------------------------------------------------------------------
BASE = Path(__file__).resolve().parent

MAIN_CANDIDATES = ["regression.py", "regression-2.py", "regression_2.py"]
MAIN_SCRIPT = next((BASE / c for c in MAIN_CANDIDATES if (BASE / c).exists()), None)
if MAIN_SCRIPT is None:
    sys.exit(
        f"ERROR: main regression script not found in {BASE}\n"
        f"       Looked for: {', '.join(MAIN_CANDIDATES)}\n"
        f"       Put robustness.py in the same folder as your regression script."
    )

ROB_CANDIDATES = ["Rebustheitsgruppe.csv", "Robustheitsgruppe.csv"]
ROB_FILE = next((c for c in ROB_CANDIDATES if (BASE / c).exists()), None)
if ROB_FILE is None:
    sys.exit(
        f"ERROR: value-based control extract not found in {BASE}\n"
        f"       Looked for: {', '.join(ROB_CANDIDATES)}"
    )

for needed in ["Data_US.csv", "Data_Other.csv", "Tariff_Codes.csv"]:
    if not (BASE / needed).exists():
        sys.exit(f"ERROR: {needed} not found in {BASE}")

print(f"[setup] folder      : {BASE}")
print(f"[setup] main script : {MAIN_SCRIPT.name}")
print(f"[setup] robust file : {ROB_FILE}\n")

# -----------------------------------------------------------------------------
# 1. Import the main script as a module (reuses load_levels, fe_reg, ...)
# -----------------------------------------------------------------------------
spec = importlib.util.spec_from_file_location("reg", MAIN_SCRIPT)
reg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reg)

rate = pd.read_csv(BASE / "Tariff_Codes.csv", dtype={"cn8": str}).set_index("cn8")["rate_decimal"]

STEEL_CHAPTERS = ("72", "73", "76")


# -----------------------------------------------------------------------------
# 2. Load all origins once
# -----------------------------------------------------------------------------
def load_stack(filenames):
    """Stack several Comext extracts; attach statutory duty and unit value."""
    lev = pd.concat([reg.load_levels(BASE / f) for f in filenames], ignore_index=True)
    lev = lev[lev["value_eur"].notna() & (lev["value_eur"] > 0)].copy()

    # China appears in BOTH Data_Other.csv and the value-based extract, so the
    # naive concat would carry every CN cell twice. Deduplicate on the key.
    n_before = len(lev)
    lev = lev.drop_duplicates(subset=["cn8", "partner", "date"], keep="first").copy()
    n_dropped = n_before - len(lev)
    if n_dropped:
        print(f"[dedup] dropped {n_dropped:,} duplicate cn8-partner-month cells "
              f"(origins present in more than one extract)")

    lev["rate"] = lev["cn8"].map(rate).fillna(0.0)
    lev["tariff"] = np.where(
        (lev["partner"] == "US") & (lev["date"] >= reg.TARIFF_START), lev["rate"], 0.0
    )
    lev["unit_value"] = np.where(
        lev["quantity_kg"] > 0, lev["value_eur"] / lev["quantity_kg"], np.nan
    )
    return lev


ALL_LEVELS = load_stack(["Data_US.csv", "Data_Other.csv", ROB_FILE])
print(
    f"[load] {len(ALL_LEVELS):,} rows, {ALL_LEVELS['cn8'].nunique()} products, "
    f"partners = {sorted(ALL_LEVELS['partner'].unique())}\n"
)


# -----------------------------------------------------------------------------
# 3. Estimate one specification
# -----------------------------------------------------------------------------
def run(label, partners, drop_steel=False):
    lev = ALL_LEVELS[ALL_LEVELS["partner"].isin(partners)].copy()
    if drop_steel:
        lev = lev[~lev["cn8"].str[:2].isin(STEEL_CHAPTERS)].copy()

    chg = reg.build_changes_dataset(lev)
    gchg = reg.build_ihs_dataset(lev, rate)
    res = reg.run_main_specification(chg, gchg)

    control = sorted(set(partners) - {"US"})
    print("=" * 100)
    print(label)
    print(f"   control = {control}" + ("   [steel lines dropped]" if drop_steel else ""))
    print("=" * 100)
    print(f"{'Outcome':<28}{'beta':>10}{'SE':>10}{'t':>8}{'N':>10}{'clusters':>10}")
    print("-" * 100)
    for name, r in res.items():
        print(
            f"{name:<28}{r['beta']:>10.3f}{r['se']:>10.3f}{r['t']:>8.2f}"
            f"{r['N']:>10,}{r['G']:>10}  {reg.stars(r['p'])}"
        )
    print()
    return res


MAIN_GROUP = ["US", "CA", "CH", "JP", "CN", "NO"]
NO_NORWAY = ["US", "CA", "CH", "JP", "CN"]
VALUE_GROUP = ["US", "CN", "TR", "IN", "BR"]

out = {
    "A": run("(A) BASELINE -- control group as in the thesis", MAIN_GROUP),
    "B": run("(B) BASELINE without Norway", NO_NORWAY),
    "C": run("(C) VALUE-BASED control group (largest non-US suppliers, 2017)", VALUE_GROUP),
    "D": run("(D) BASELINE, steel/aluminium lines (HS 72/73/76) excluded", MAIN_GROUP, drop_steel=True),
    "E": run("(E) VALUE-BASED, steel/aluminium lines excluded", VALUE_GROUP, drop_steel=True),
}

# -----------------------------------------------------------------------------
# 4. Summary
# -----------------------------------------------------------------------------
LABELS = {
    "A": "A  Baseline (CA/CH/JP/CN/NO)",
    "B": "B  Baseline w/o Norway",
    "C": "C  Value-based (CN/TR/IN/BR)",
    "D": "D  Baseline, no steel",
    "E": "E  Value-based, no steel",
}

cols = list(out["A"].keys())

print("\n" + "#" * 100)
print("SUMMARY -- coefficient on dln(1 + Tariff)")
print("#" * 100)
header = f"{'Specification':<30}" + "".join(f"{c.split(') ')[1]:>17}" for c in cols)
print(header)
print("-" * len(header))
for key, label in LABELS.items():
    row = f"{label:<30}"
    for c in cols:
        r = out[key][c]
        row += f"{r['beta']:>12.3f}{reg.stars(r['p']):<5}"
    print(row)
print("#" * 100)


# -----------------------------------------------------------------------------
# 5. Write the LaTeX robustness table
# -----------------------------------------------------------------------------
def latex_panel(key, title):
    r = out[key]
    b = [r[c] for c in cols]
    coefs = " & ".join(f"{x['beta']:.3f}{reg.stars(x['p'])}" for x in b)
    ses = " & ".join(f"({x['se']:.3f})" for x in b)
    obs = " & ".join(f"{x['N']:,}" for x in b)
    return (
        f"\\multicolumn{{6}}{{l}}{{\\textit{{{title}}}}} \\\\\n"
        f"$\\Delta\\ln(1+\\mathrm{{Tariff}})$ & {coefs} \\\\\n"
        f" & {ses} \\\\\n"
        f"Observations & {obs} \\\\\n"
        f"\\addlinespace\n"
    )


panels = (
    latex_panel("A", "(A) Baseline: CA/CH/JP/CN/NO (Table \\ref{tab:tariff_regression})")
    + latex_panel("B", "(B) Baseline excluding Norway")
    + latex_panel("C", "(C) Value-based control group: CN/TR/IN/BR")
    + latex_panel("D", "(D) Baseline, steel and aluminium lines excluded")
    + latex_panel("E", "(E) Value-based control group, steel and aluminium lines excluded")
)

latex = (
    "\\begin{table}[htbp]\n\\centering\n"
    "\\caption{Robustness: Alternative Control Groups and Product Coverage}\n"
    "\\label{tab:robustness}\n\\small\n"
    "\\begin{tabular}{lccccc}\n\\toprule\n"
    " & Exporter price & Quantity & Quantity & Value & Value \\\\\n"
    " & (log) & (log) & (IHS) & (log) & (IHS) \\\\\n"
    " & (1) & (2) & (3) & (4) & (5) \\\\\n\\midrule\n"
    + panels
    + "\\midrule\n"
    "Product FE & Yes & Yes & Yes & Yes & Yes \\\\\n"
    "Partner $\\times$ year FE & Yes & Yes & Yes & Yes & Yes \\\\\n"
    "\\bottomrule\n\\end{tabular}\n\n"
    "\\vspace{4pt}\n\\begin{minipage}{0.95\\textwidth}\\footnotesize\n"
    "\\textit{Notes:} All panels replicate the specification of Equation~(2) and differ only in "
    "the composition of the control group or in the set of products included. Panel (A) reproduces "
    "the baseline of Table~\\ref{tab:tariff_regression}. Panel (B) drops Norway, the smallest of the "
    "five control origins. Panel (C) replaces the control group with the largest non-US suppliers of "
    "the treated products by 2017 import value (China, Turkey, India, Brazil); the United Kingdom, "
    "which ranks third by value, is excluded because it remained inside the single market throughout "
    "the sample period. Panels (D) and (E) exclude the steel and aluminium lines (HS chapters 72, 73 "
    "and 76), which account for 106 of the 179 treated CN8 codes and which the EU safeguard measures "
    "of July 2018 also affected for origins other than the United States. Standard errors, clustered "
    "at the CN8 level, in parentheses. *** $p<0.01$, ** $p<0.05$, * $p<0.10$.\n"
    "\\end{minipage}\n\\end{table}\n"
)

(BASE / "robustness_table.tex").write_text(latex)
print(f"\nSaved: {BASE / 'robustness_table.tex'}")
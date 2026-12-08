"""
=============================================================================
 REGRESSION
 2018 EU retaliatory tariffs on US-origin imports
=============================================================================

Script structure
-----------------
    1. Data loading and preparation      (load_levels, build_changes_dataset,
                                           build_ihs_dataset)
    2. Estimator                          (fe_reg)
    3. Main specification: Table 1        (run_main_specification)
    4. Output: console table, LaTeX,      (print_console_table,
       PNG preview                        write_latex_table, save_png_preview)
    5. Robustness / diagnostic checks     (run_extensive_margin_diagnostics)
       -- addresses the referee-style question of why the inverse-hyperbolic-
          sine (IHS) coefficients are so much closer to the log coefficients
          here than in Amiti et al. (2019); see module docstring of that
          function for the full argument.

Run directly: `python regression-2.py`. Expects Data_US.csv, Data_Other.csv,
and Tariff_Codes.csv in the same directory (see BASE_DIR below).
=============================================================================
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# =============================================================================
# 0. Configuration
# =============================================================================
BASE_DIR = Path(__file__).parent
TREAT_FILE = BASE_DIR / "Data_US.csv"
CONTROL_FILE = BASE_DIR / "Data_Other.csv"
TARIFF_FILE = BASE_DIR / "Tariff_Codes.csv"

TARIFF_START = pd.Timestamp("2018-07-01")  # first treated month (22 Jun -> Jul)
SAMPLE_FROM = pd.Timestamp("2017-01-01")  # 12-month changes from Jan 2017 ...
SAMPLE_TO = pd.Timestamp("2019-12-01")  # ... to Dec 2019


# =============================================================================
# 1. Data loading and preparation
# =============================================================================
def load_levels(path: Path) -> pd.DataFrame:
    """Read one Comext extract and reshape it to one row per
    product-partner-month, with separate value_eur / quantity_kg columns.

    Drops Comext's annual-total rows (period ending "52") to avoid double
    counting alongside the twelve calendar months.
    """
    df = pd.read_csv(path, dtype={"PARTNER": str, "PRODUCT": str, "PERIOD": str})
    df["INDICATOR_VALUE"] = pd.to_numeric(df["INDICATOR_VALUE"], errors="coerce")
    df = df[df["PERIOD"].str[4:6].between("01", "12")].copy()
    iso = df["PERIOD"].str[:4] + "-" + df["PERIOD"].str[4:6] + "-01"
    df["date"] = pd.to_datetime(iso.to_numpy(dtype=object))
    df = df[df["INDICATORS"].isin(["VALUE_IN_EUR", "QUANTITY_IN_KG"])]
    wide = (
        df.pivot_table(
            index=["PARTNER", "PRODUCT", "date"],
            columns="INDICATORS",
            values="INDICATOR_VALUE",
            aggfunc="sum",
        )
        .reset_index()
        .rename(
            columns={
                "PARTNER": "partner",
                "PRODUCT": "cn8",
                "VALUE_IN_EUR": "value_eur",
                "QUANTITY_IN_KG": "quantity_kg",
            }
        )
    )
    return wide


def load_all_levels() -> tuple[pd.DataFrame, pd.Series]:
    """Load and stack the treated (US) and control levels, and attach the
    statutory tariff rate (rate_decimal) per CN8 product from the lookup
    table transcribed from Commission Implementing Regulation (EU) 2018/886.
    """
    lev = pd.concat([load_levels(TREAT_FILE), load_levels(CONTROL_FILE)], ignore_index=True)
    lev = lev[lev["value_eur"].notna() & (lev["value_eur"] > 0)].copy()

    rate = pd.read_csv(TARIFF_FILE, dtype={"cn8": str}).set_index("cn8")["rate_decimal"]
    lev["rate"] = lev["cn8"].map(rate).fillna(0.0)
    # Tariff applies only to US-origin observations from July 2018 onward.
    lev["tariff"] = np.where(
        (lev["partner"] == "US") & (lev["date"] >= TARIFF_START), lev["rate"], 0.0
    )
    lev["unit_value"] = np.where(
        lev["quantity_kg"] > 0, lev["value_eur"] / lev["quantity_kg"], np.nan
    )
    print(
        f"[load] levels: {len(lev):,} rows, {lev['cn8'].nunique()} products, "
        f"partners={sorted(lev['partner'].unique())}"
    )
    return lev, rate


def build_changes_dataset(lev: pd.DataFrame) -> pd.DataFrame:
    """Twelve-month changes via a self-merge on the twelve-month lag (robust
    to occasional missing months). Feeds the LOG columns (1, 2, 4).
    """
    prev = lev[
        ["cn8", "partner", "date", "unit_value", "value_eur", "quantity_kg", "tariff"]
    ].copy()
    prev["date"] = prev["date"] + pd.DateOffset(months=12)
    prev = prev.rename(
        columns={"unit_value": "uv0", "value_eur": "val0", "quantity_kg": "qty0", "tariff": "tar0"}
    )
    chg = lev.merge(prev, on=["cn8", "partner", "date"], how="inner")

    chg["dtariff"] = np.log(1 + chg["tariff"]) - np.log(1 + chg["tar0"])
    chg["year"] = chg["date"].dt.year
    chg["partner_year"] = chg["partner"] + "_" + chg["year"].astype(str)

    # Unit-value ratio for the Amiti et al. outlier filter (columns 1-2 only).
    chg["uv_ratio"] = chg["unit_value"] / chg["uv0"]

    chg["d_price"] = np.log(chg["unit_value"]) - np.log(chg["uv0"])
    chg["d_qty"] = np.log(chg["quantity_kg"]) - np.log(chg["qty0"])
    chg["d_val"] = np.log(chg["value_eur"]) - np.log(chg["val0"])

    return chg[(chg["date"] >= SAMPLE_FROM) & (chg["date"] <= SAMPLE_TO)].copy()


def build_ihs_dataset(lev: pd.DataFrame, rate: pd.Series) -> pd.DataFrame:
    """Build a complete monthly grid for every (cn8, partner) variety that
    trades at any point in the sample, filling non-trading months with zero,
    and take twelve-month changes of asinh(.). Feeds columns (3) and (5),
    which retain trade flows that fall to zero.
    """
    months = pd.date_range("2016-01-01", SAMPLE_TO, freq="MS")
    varieties = lev[["cn8", "partner"]].drop_duplicates()
    grid = (
        varieties.assign(key=1)
        .merge(pd.DataFrame({"date": months, "key": 1}), on="key")
        .drop(columns="key")
    )
    grid = grid.merge(
        lev[["cn8", "partner", "date", "value_eur", "quantity_kg"]],
        on=["cn8", "partner", "date"],
        how="left",
    )
    matched = grid["value_eur"].notna()
    grid[["value_eur", "quantity_kg"]] = grid[["value_eur", "quantity_kg"]].fillna(0.0)
    grid.loc[matched & (grid["quantity_kg"] == 0), "quantity_kg"] = np.nan
    grid["rate"] = grid["cn8"].map(rate).fillna(0.0)
    grid["tariff"] = np.where(
        (grid["partner"] == "US") & (grid["date"] >= TARIFF_START), grid["rate"], 0.0
    )

    gprev = grid[["cn8", "partner", "date", "value_eur", "quantity_kg", "tariff"]].copy()
    gprev["date"] = gprev["date"] + pd.DateOffset(months=12)
    gprev = gprev.rename(columns={"value_eur": "val0", "quantity_kg": "qty0", "tariff": "tar0"})
    gchg = grid.merge(gprev, on=["cn8", "partner", "date"], how="inner")

    gchg["d_ihs_qty"] = np.arcsinh(gchg["quantity_kg"]) - np.arcsinh(gchg["qty0"])
    gchg["d_ihs_val"] = np.arcsinh(gchg["value_eur"]) - np.arcsinh(gchg["val0"])
    gchg["dtariff"] = np.log(1 + gchg["tariff"]) - np.log(1 + gchg["tar0"])
    gchg["year"] = gchg["date"].dt.year
    gchg["partner_year"] = gchg["partner"] + "_" + gchg["year"].astype(str)

    return gchg[(gchg["date"] >= SAMPLE_FROM) & (gchg["date"] <= SAMPLE_TO)].copy()


# =============================================================================
# 2. Estimator: two-way FE (alternating demeaning) + cluster-robust SE
# =============================================================================
def fe_reg(
    df: pd.DataFrame,
    yname: str,
    xname: str = "dtariff",
    fe1: str = "cn8",
    fe2: str = "partner_year",
    cluster: str = "cn8",
) -> dict:
    """Single-regressor two-way fixed-effect estimator.

    The two fixed effects are absorbed by alternating demeaning
    (Gauss-Seidel): subtract fe1-group means, then fe2-group means, repeat
    until both sets of means are ~0. beta is then the simple slope on the
    doubly-demeaned data. Standard errors use the cluster-robust sandwich
    formula with a CR1 small-sample correction.
    """
    d = df.dropna(subset=[yname, xname, fe1, fe2]).copy()
    d = d[np.isfinite(d[yname]) & np.isfinite(d[xname])]

    cols = [yname, xname]
    tmp = d[[fe1, fe2] + cols].copy()
    for _ in range(1000):
        m1 = tmp.groupby(fe1)[cols].transform("mean")
        tmp[cols] -= m1
        m2 = tmp.groupby(fe2)[cols].transform("mean")
        tmp[cols] -= m2
        if max(np.abs(m1.to_numpy()).max(), np.abs(m2.to_numpy()).max()) < 1e-10:
            break

    yd = tmp[yname].to_numpy()
    xd = tmp[xname].to_numpy()
    sxx = (xd * xd).sum()
    beta = (xd * yd).sum() / sxx
    resid = yd - beta * xd

    g = d[cluster].to_numpy()
    score = pd.Series(xd * resid).groupby(g).sum().to_numpy()
    meat = (score**2).sum()
    n = len(d)
    n_clusters = len(np.unique(g))
    k_params = 1 + d[fe1].nunique() + d[fe2].nunique() - 1
    corr = (n_clusters / (n_clusters - 1)) * ((n - 1) / (n - k_params))
    se = np.sqrt(corr * meat / sxx**2)
    t = beta / se
    p = 2 * stats.t.sf(abs(t), n_clusters - 1)
    r2 = 1 - (resid**2).sum() / (yd**2).sum()

    return dict(beta=beta, se=se, t=t, p=p, N=n, G=n_clusters, r2=r2)


# =============================================================================
# 3. Main specification: five-column Table 1 replication
# =============================================================================
def run_main_specification(chg: pd.DataFrame, gchg: pd.DataFrame) -> dict:
    """Estimate the five Table-1 columns and return {label: fe_reg(...) result}."""
    ok = chg["uv_ratio"].between(1 / 3, 3)  # Amiti et al. outlier filter, cols 1-2
    s1 = chg[ok & chg["d_price"].notna()]
    s2 = chg[ok & chg["d_qty"].notna()]
    s4 = chg[chg["d_val"].notna()]

    return {
        "(1) Exporter price (log)": fe_reg(s1, "d_price"),
        "(2) Quantity (log)": fe_reg(s2, "d_qty"),
        "(3) Quantity (IHS)": fe_reg(gchg, "d_ihs_qty"),
        "(4) Value (log)": fe_reg(s4, "d_val"),
        "(5) Value (IHS)": fe_reg(gchg, "d_ihs_val"),
    }


def stars(p: float) -> str:
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


# =============================================================================
# 4. Output: console table, LaTeX table, PNG preview
# =============================================================================
def print_console_table(results: dict) -> None:
    print("\n" + "=" * 92)
    print(f"{'Outcome (12-month change)':<28}{'beta':>12}{'SE':>12}{'t':>9}{'N':>12}{'R2(within)':>13}")
    print("-" * 92)
    for name, r in results.items():
        print(
            f"{name:<28}{r['beta']:>12.3f}{r['se']:>12.3f}{r['t']:>9.2f}"
            f"{r['N']:>12,}{r['r2']:>13.3f}   {stars(r['p'])}"
        )
    print("=" * 92)
    for name, r in results.items():
        print(f"  clusters (CN8), {name}: {r['G']}")


def write_latex_table(results: dict) -> None:
    """Write a booktabs-style LaTeX table (regression_table.tex) for Overleaf."""
    cols = list(results.keys())
    b = [results[c] for c in cols]

    def fmt(r):
        return f"{r['beta']:.3f}{stars(r['p'])}"

    def fmtse(r):
        return f"({r['se']:.3f})"

    latex = (
        r"""\begin{table}[htbp]
\centering
\caption{Impact of EU Retaliatory Tariffs on Imports from the US}
\label{tab:tariff_regression}
\begin{tabular}{lccccc}
\toprule
 & Exporter price & Quantity & Quantity & Value & Value \\
 & (log) & (log) & (IHS) & (log) & (IHS) \\
 & (1) & (2) & (3) & (4) & (5) \\
\midrule
"""
        + "$\\Delta\\ln(1+\\mathrm{Tariff})$ & "
        + " & ".join(fmt(r) for r in b)
        + r" \\"
        + "\n"
        + " & "
        + " & ".join(fmtse(r) for r in b)
        + r" \\"
        + "\n"
        + r"\midrule"
        + "\n"
        + "Observations & "
        + " & ".join(f"{r['N']:,}" for r in b)
        + r" \\"
        + "\n"
        + "$R^2$ (within) & "
        + " & ".join(f"{r['r2']:.3f}" for r in b)
        + r" \\"
        + "\n"
        + "Product FE & Yes & Yes & Yes & Yes & Yes \\\\"
        + "\n"
        + "Partner $\\times$ year FE & Yes & Yes & Yes & Yes & Yes \\\\"
        + "\n"
        + r"""\bottomrule
\end{tabular}

\vspace{4pt}
\begin{minipage}{0.95\textwidth}\footnotesize
\textit{Notes:} Observations are at the CN8--partner--month level, January 2017--December 2019,
in twelve-month log changes. Treated denotes imports from the US (subject to the EU duty);
the control group is imports of the same products from Canada, Switzerland, Japan, China and
Norway. All columns include CN8 product fixed effects and partner~$\times$~year fixed effects.
Columns (1)--(2) drop observations with a unit-value ratio above 3 or below 1/3; columns (3)
and (5) use the inverse hyperbolic sine to retain trade flows that fall to zero. Standard errors,
clustered at the CN8 level, in parentheses. *** $p<0.01$, ** $p<0.05$, * $p<0.10$.
\end{minipage}
\end{table}
"""
    )
    (BASE_DIR / "regression_table.tex").write_text(latex)
    print("Saved: regression_table.tex")


def save_png_preview(results: dict) -> None:
    """Save a quick PNG preview of the regression table (not used in the
    thesis itself, just for visual sanity-checking during development).
    """
    import matplotlib.pyplot as plt

    cols = list(results.keys())
    b = [results[c] for c in cols]

    def fmt(r):
        return f"{r['beta']:.3f}{stars(r['p'])}"

    def fmtse(r):
        return f"({r['se']:.3f})"

    headers = ["", "Exporter\nprice (1)", "Quantity\nlog (2)", "Quantity\nIHS (3)", "Value\nlog (4)", "Value\nIHS (5)"]
    rows = [
        ["$\\Delta\\ln(1+$Tariff$)$"] + [fmt(r) for r in b],
        [""] + [fmtse(r) for r in b],
        ["Observations"] + [f"{r['N']:,}" for r in b],
        ["$R^2$ (within)"] + [f"{r['r2']:.3f}" for r in b],
    ]
    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.axis("off")
    tbl = ax.table(cellText=rows, colLabels=headers, cellLoc="center", loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.6)
    for (r_, c_), cell in tbl.get_celld().items():
        cell.set_linewidth(0.4)
        if r_ == 0:
            cell.set_text_props(weight="bold")
        if c_ == 0 and r_ > 0:
            cell.set_text_props(ha="left")
    ax.set_title("Impact of EU Retaliatory Tariffs on US Imports (12-month log changes)", fontsize=11, pad=14)
    fig.tight_layout()
    fig.savefig(BASE_DIR / "regression_table.png", dpi=150, bbox_inches="tight")
    print("Saved: regression_table.png")


# =============================================================================
# 5. Robustness / diagnostic checks: extensive vs. intensive margin
# =============================================================================
def run_extensive_margin_diagnostics(results: dict, gchg: pd.DataFrame) -> None:
    """Why is the IHS coefficient (col. 3/5) so much closer to the log
    coefficient (col. 2/4) here than in Amiti et al. (2019), where the IHS
    estimate is roughly 4.5x the log estimate?

    Two checks below address this, both discussed in Section 5.3.2 of the
    thesis:

    (a) Structural zeros in the IHS panel. The IHS dataset fills every
        non-trading month with zero for any variety that trades at some
        point in the sample; a large share of "0 -> 0" cells could mechanically
        pull the coefficient toward zero. We re-estimate after dropping
        these cells to see how much of the coefficient depends on them.

    (b) The extensive margin itself. We compute, separately for US-origin
        and control-origin varieties and separately before/after the tariff,
        the share of flows that were positive twelve months earlier and
        fall to zero. If the tariff barely raises this exit rate, the
        contraction documented in columns (2)-(5) is predominantly an
        intensive-margin adjustment (smaller shipments within surviving
        trade relationships), which is the reading adopted in the thesis.
    """
    print("\n" + "=" * 78)
    print("DIAGNOSTIC 5a -- sensitivity of the IHS coefficients to 0 -> 0 cells")
    print("=" * 78)
    zero_to_zero = (gchg["quantity_kg"] == 0) & (gchg["qty0"] == 0)
    print(f"IHS observations, total : {len(gchg):,}")
    print(f"  of which 0 -> 0       : {zero_to_zero.sum():,} ({zero_to_zero.mean():.1%})")

    gchg_nz = gchg[~zero_to_zero].copy()
    r3_nz = fe_reg(gchg_nz, "d_ihs_qty")
    r5_nz = fe_reg(gchg_nz, "d_ihs_val")
    print(
        f"Quantity (IHS): {results['(3) Quantity (IHS)']['beta']:+.3f} -> {r3_nz['beta']:+.3f}"
        f"   (N: {results['(3) Quantity (IHS)']['N']:,} -> {r3_nz['N']:,})"
    )
    print(
        f"Value    (IHS): {results['(5) Value (IHS)']['beta']:+.3f} -> {r5_nz['beta']:+.3f}"
        f"   (N: {results['(5) Value (IHS)']['N']:,} -> {r5_nz['N']:,})"
    )

    print("\n" + "=" * 78)
    print("DIAGNOSTIC 5b -- extensive margin: exit rates by origin and period")
    print("=" * 78)
    exits = (gchg["quantity_kg"] == 0) & (gchg["qty0"] > 0)  # positive -> zero
    is_us = gchg["partner"] == "US"
    is_post = gchg["date"] >= TARIFF_START

    print(f"All exits (positive -> zero): {exits.sum():,} ({exits.mean():.1%} of all IHS observations)")
    print(f"  of which US-origin, post-tariff : {(exits & is_us & is_post).sum():,}")
    print(f"  US-origin observations, post-tariff : {(is_us & is_post).sum():,}")

    print("\nExit rate (positive -> zero) by group:")
    groups = {
        "US, pre-tariff": is_us & ~is_post,
        "US, post-tariff": is_us & is_post,
        "Control, pre-tariff": ~is_us & ~is_post,
        "Control, post-tariff": ~is_us & is_post,
    }
    for label, mask in groups.items():
        print(f"  {label:<22}: {exits[mask].mean():5.1%}  (N = {mask.sum():,})")




# =============================================================================
# Main
# =============================================================================
def main() -> None:
    lev, rate = load_all_levels()
    chg = build_changes_dataset(lev)
    gchg = build_ihs_dataset(lev, rate)

    results = run_main_specification(chg, gchg)
    print_console_table(results)
    write_latex_table(results)
    save_png_preview(results)

    run_extensive_margin_diagnostics(results, gchg)


if __name__ == "__main__":
    main()

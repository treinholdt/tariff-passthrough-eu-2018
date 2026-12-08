"""
=============================================================================
 FIGURE 2 -- Import PRICES
 12-month change in EU import unit values, US vs. control, around the 2018 tariffs
=============================================================================
 What this shows: the proportional 12-month change in import unit values
 (= value / quantity = the price foreign exporters charge, BEFORE the EU duty).
 If the treated (US) line does NOT separate from the control after t=0, the
 exporters did not lower their prices -> the tariff was passed on to EU buyers

 Files needed:  Data_US.csv, Data_Other.csv, Tariff_Codes.csv
"""

# ---------------------------------------------------------------------------
# Block 0: Libraries and settings
# ---------------------------------------------------------------------------
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE_DIR     = Path(__file__).parent
TREAT_FILE   = BASE_DIR / "Data_US.csv"
CONTROL_FILE = BASE_DIR / "Data_Other.csv"
TARIFF_FILE  = BASE_DIR / "Tariff_Codes.csv"

BASE_MONTH     = pd.Timestamp("2018-06-01")
ANNOUNCE_MONTH = pd.Timestamp("2018-03-01")
TARIFF_MONTH   = pd.Timestamp("2018-06-01")
WINDOW_PRE     = 12
WINDOW_POST    = 12

# Set True to multiply treated prices by (1+tariff) from July 2018 on, i.e.
# show the price EU buyers actually pay (duty-inclusive). Default False shows
# the exporter price (before duty), which is the cleaner pass-through test.
TARIFF_INCLUSIVE = False

# ---------------------------------------------------------------------------
# Block 1: Helper -- read one Comext file, keep VALUE + QUANTITY, build unit value
# ---------------------------------------------------------------------------
def load_uv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"PRODUCT": str, "PERIOD": str})
    df["INDICATOR_VALUE"] = pd.to_numeric(df["INDICATOR_VALUE"], errors="coerce")
    df = df[df["PERIOD"].str[4:6].between("01", "12")].copy()
    iso = df["PERIOD"].str[:4] + "-" + df["PERIOD"].str[4:6] + "-01"
    df["date"] = pd.to_datetime(iso.to_numpy(dtype=object))
    df = df[df["INDICATORS"].isin(["VALUE_IN_EUR", "QUANTITY_IN_KG"])]
    wide = (df.pivot_table(index=["PRODUCT", "date"], columns="INDICATORS",
                           values="INDICATOR_VALUE", aggfunc="sum")
              .reset_index()
              .rename(columns={"PRODUCT": "cn8",
                               "VALUE_IN_EUR": "value_eur",
                               "QUANTITY_IN_KG": "quantity_kg"}))
    return wide

treat = load_uv(TREAT_FILE); treat["series"] = "Treated"
if CONTROL_FILE.exists():
    ctrl = load_uv(CONTROL_FILE); ctrl["series"] = "Control"
    uv = pd.concat([treat, ctrl], ignore_index=True)
else:
    print("[!] Data_Other.csv not found -- plotting treated only.")
    uv = treat.copy()

# unit value = price before duty
uv = uv[uv["quantity_kg"] > 0].copy()
uv["unit_value"] = uv["value_eur"] / uv["quantity_kg"]

# ---------------------------------------------------------------------------
# Block 2: (optional) make treated prices duty-inclusive
# ---------------------------------------------------------------------------
tar = pd.read_csv(TARIFF_FILE, dtype={"cn8": str})[["cn8", "rate_decimal"]]
uv = uv.merge(tar, on="cn8", how="left")
uv["rate_decimal"] = uv["rate_decimal"].fillna(0.0)
if TARIFF_INCLUSIVE:
    applies = (uv["series"] == "Treated") & (uv["date"] >= pd.Timestamp("2018-07-01"))
    uv.loc[applies, "unit_value"] *= (1 + uv.loc[applies, "rate_decimal"])

# ---------------------------------------------------------------------------
# Block 3: 12-month change per product (robust to gaps via a self-merge)
# ---------------------------------------------------------------------------
prev = uv[["cn8", "series", "date", "unit_value"]].rename(
        columns={"unit_value": "uv_prev"})
prev["date"] = prev["date"] + pd.DateOffset(months=12)      # shift forward 12m
m = uv.merge(prev, on=["cn8", "series", "date"], how="inner")
m["ratio"] = m["unit_value"] / m["uv_prev"]

# Amiti outlier filter: drop implausible unit-value jumps
m = m[(m["ratio"] >= 1/3) & (m["ratio"] <= 3)].copy()
m["dln"] = np.log(m["ratio"])

# ---------------------------------------------------------------------------
# Block 4: sector x series weighted mean of the 12-month change
# ---------------------------------------------------------------------------
def product_group(cn8: str) -> str:
    hs2 = cn8[:2]
    if hs2 in {"07","10","19","20","21","22","24"}: return "Food, Beverages & Tobacco"
    if hs2 in {"33","61","62","63","64"}:           return "Cosmetics, Textiles & Footwear"
    if hs2 in {"72","73","76"}:                     return "Steel, Aluminium & Metal"
    if hs2 in {"87","89","95"}:                     return "Vehicles, Boats & Leisure"
    return "Other"
m["group"] = m["cn8"].map(product_group)

# weight each product's change by its import value (bigger products count more)
m["wd"] = m["dln"] * m["value_eur"]
gp = (m.groupby(["series", "group", "date"])
        .agg(wd=("wd", "sum"), w=("value_eur", "sum"))
        .reset_index())
gp["dln_w"] = gp["wd"] / gp["w"]

# ---------------------------------------------------------------------------
# Block 5: event time, normalise to 0 at t=0, restrict window
# ---------------------------------------------------------------------------
gp["event_month"] = ((gp["date"].dt.year - BASE_MONTH.year)*12
                   + (gp["date"].dt.month - BASE_MONTH.month))
base0 = (gp.loc[gp["event_month"] == 0, ["series", "group", "dln_w"]]
           .rename(columns={"dln_w": "base0"}))
gp = gp.merge(base0, on=["series", "group"], how="left")
gp["norm"] = gp["dln_w"] - gp["base0"]
gp = gp[gp["event_month"].between(-WINDOW_PRE, WINDOW_POST)].copy()

ann_ev = (ANNOUNCE_MONTH.year - BASE_MONTH.year)*12 + (ANNOUNCE_MONTH.month - BASE_MONTH.month)
tar_ev = (TARIFF_MONTH.year   - BASE_MONTH.year)*12 + (TARIFF_MONTH.month   - BASE_MONTH.month)

# ---------------------------------------------------------------------------
# Block 6: Plot (2x2)
# ---------------------------------------------------------------------------
mpl.rcParams.update({"font.family": "serif", "font.size": 10,
                     "axes.grid": True, "axes.axisbelow": True,
                     "grid.color": "0.88", "grid.linewidth": 0.6})
PANEL_ORDER = ["Food, Beverages & Tobacco", "Steel, Aluminium & Metal",
               "Cosmetics, Textiles & Footwear", "Vehicles, Boats & Leisure"]
TREAT_COLOR = "#1f4e9c"

fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
axes = axes.ravel()
for ax, group in zip(axes, PANEL_ORDER):
    sub  = gp[gp["group"] == group]
    ctrl = sub[sub["series"] == "Control"].sort_values("event_month")
    trt  = sub[sub["series"] == "Treated"].sort_values("event_month")
    ax.axvspan(ann_ev, tar_ev, color="#f6e6c5", alpha=0.7, zorder=0)
    ax.axvline(ann_ev, color="#b8860b", ls="--", lw=1.1)
    ax.axvline(tar_ev, color="0.30", ls=":",  lw=1.2)
    ax.axhline(0.0, color="0.6", lw=0.6)
    if len(ctrl): ax.plot(ctrl["event_month"], ctrl["norm"], color="black", lw=2.0)
    if len(trt):  ax.plot(trt["event_month"],  trt["norm"],  color=TREAT_COLOR,
                          lw=1.8, marker="D", ms=4)
    ax.set_title(group, fontsize=10.5)
    ax.set_xticks(range(-WINDOW_PRE, WINDOW_POST + 1, 4))
    ax.set_xlim(-WINDOW_PRE - 0.5, WINDOW_POST + 0.5)

for ax in axes: ax.set_xlabel(""); ax.set_ylabel("")
for ax in axes[2:]:           ax.set_xlabel("Months relative to tariff (0 = June 2018)")
for ax in (axes[0], axes[2]): ax.set_ylabel("Normalised 12-month price change")
for ax in axes[:2]:           ax.tick_params(labelbottom=False)
for ax in (axes[1], axes[3]): ax.tick_params(labelleft=False)

legend_handles = [
    Line2D([0],[0], color=TREAT_COLOR, lw=1.8, marker="D", ms=4, label="Treated (US origin)"),
    Line2D([0],[0], color="black", lw=2.0, label="Control (non-US origins)"),
    Line2D([0],[0], color="#b8860b", ls="--", lw=1.1, label="Announcement (Mar 2018)"),
    Line2D([0],[0], color="0.30", ls=":",  lw=1.2, label="Tariff in force (Jun 2018)"),
]
fig.legend(handles=legend_handles, loc="lower center", ncol=4,
           frameon=True, fontsize=9, bbox_to_anchor=(0.5, 0.0))
title = "EU Import Prices around the 2018 Retaliatory Tariffs"
if TARIFF_INCLUSIVE: title += " (duty-inclusive)"
fig.suptitle(title, fontsize=13, y=0.99)
fig.tight_layout(rect=[0, 0.04, 1, 0.97])
fig.savefig(BASE_DIR / "fig_import_prices.png", dpi=150, bbox_inches="tight")
print("Saved: fig_import_prices.png")
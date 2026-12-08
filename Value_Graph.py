"""
=============================================================================
 FIGURE 4 -- EU Import VALUES around the 2018 Retaliatory Tariffs
=============================================================================
 Total import value by product group, US (treated) vs. control origins,
 indexed to June 2018 = 1.

 Files needed in the same folder:
   - Data_US.csv      (EU imports, partner = US)
   - Data_Other.csv   (EU imports, partners CA/CH/JP/CN/NO)
   - Tariff_Codes.csv (the 182 CN8 codes; used only for the group mapping)
=============================================================================
"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE_DIR     = Path(__file__).parent
TREAT_FILE   = BASE_DIR / "Data_US.csv"
CONTROL_FILE = BASE_DIR / "Data_Other.csv"

BASE_MONTH     = pd.Timestamp("2018-06-01")   # normalisation month (index = 1)
ANNOUNCE_MONTH = pd.Timestamp("2018-03-01")
TARIFF_MONTH   = pd.Timestamp("2018-06-01")
WINDOW         = 12                            # +-12 months

# --- Block 1: load one Comext file, keep VALUE only, drop annual totals ------
def load_comext(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"PRODUCT": str, "PERIOD": str})
    df["INDICATOR_VALUE"] = pd.to_numeric(df["INDICATOR_VALUE"], errors="coerce")
    df = df[df["PERIOD"].str[4:6].between("01", "12")].copy()
    iso = df["PERIOD"].str[:4] + "-" + df["PERIOD"].str[4:6] + "-01"
    df["date"] = pd.to_datetime(iso.to_numpy(dtype=object))
    return (df[df["INDICATORS"] == "VALUE_IN_EUR"][["PRODUCT", "date", "INDICATOR_VALUE"]]
              .rename(columns={"PRODUCT": "cn8", "INDICATOR_VALUE": "value_eur"}))

treat = load_comext(TREAT_FILE); treat["series"] = "Treated"
ctrl  = load_comext(CONTROL_FILE); ctrl["series"] = "Control"
combined = pd.concat([treat, ctrl], ignore_index=True)

# --- Block 2: product group (HS2 chapter) -----------------------------------
def product_group(cn8: str) -> str:
    hs2 = cn8[:2]
    if hs2 in {"07", "10", "19", "20", "21", "22", "24"}: return "Food, Beverages & Tobacco"
    if hs2 in {"33", "61", "62", "63", "64"}:             return "Cosmetics, Textiles & Footwear"
    if hs2 in {"72", "73", "76"}:                         return "Steel, Aluminium & Metal"
    if hs2 in {"87", "89", "95"}:                         return "Vehicles, Boats & Leisure"
    return "Other"
combined["group"] = combined["cn8"].map(product_group)

# --- Block 3: aggregate value by series, group, month -----------------------
g = (combined.groupby(["series", "group", "date"])["value_eur"].sum()
             .reset_index().sort_values(["series", "group", "date"]))

# --- Block 4: event time and +-12 window ------------------------------------
g["event_month"] = ((g["date"].dt.year  - BASE_MONTH.year)  * 12
                  + (g["date"].dt.month - BASE_MONTH.month))
g = g[g["event_month"].between(-WINDOW, WINDOW)].copy()

# --- Block 5: normalise to June 2018 = 1 within each (series, group) ---------
basis = (g.loc[g["event_month"] == 0, ["series", "group", "value_eur"]]
           .rename(columns={"value_eur": "basis"}))
g = g.merge(basis, on=["series", "group"], how="left")
g["index"] = g["value_eur"] / g["basis"]

ann_ev = (ANNOUNCE_MONTH.year - BASE_MONTH.year)*12 + (ANNOUNCE_MONTH.month - BASE_MONTH.month)
tar_ev = (TARIFF_MONTH.year   - BASE_MONTH.year)*12 + (TARIFF_MONTH.month   - BASE_MONTH.month)

# --- Block 6: plot (2x2, price-figure style) --------------------------------
mpl.rcParams.update({"font.family": "serif", "font.size": 10,
                     "axes.grid": True, "axes.axisbelow": True,
                     "grid.color": "0.88", "grid.linewidth": 0.6})
PANEL_ORDER = ["Food, Beverages & Tobacco", "Steel, Aluminium & Metal",
               "Cosmetics, Textiles & Footwear", "Vehicles, Boats & Leisure"]
TREAT_COLOR = "#1f4e9c"

fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
axes = axes.ravel()
for ax, group in zip(axes, PANEL_ORDER):
    sub  = g[g["group"] == group]
    ctrl_ = sub[sub["series"] == "Control"].sort_values("event_month")
    trt   = sub[sub["series"] == "Treated"].sort_values("event_month")
    ax.axvspan(ann_ev, tar_ev, color="#f6e6c5", alpha=0.7, zorder=0)
    ax.axvline(ann_ev, color="#b8860b", ls="--", lw=1.1)
    ax.axvline(tar_ev, color="0.30", ls=":",  lw=1.2)
    ax.axhline(1.0, color="0.6", lw=0.6)
    if len(ctrl_): ax.plot(ctrl_["event_month"], ctrl_["index"], color="black", lw=2.0)
    if len(trt):   ax.plot(trt["event_month"],  trt["index"],  color=TREAT_COLOR,
                           lw=1.8, marker="D", ms=4)
    ax.set_title(group, fontsize=10.5)
    ax.set_xticks(range(-WINDOW, WINDOW + 1, 4))
    ax.set_xlim(-WINDOW - 0.5, WINDOW + 0.5)

for ax in axes[2:]:           ax.set_xlabel("Months relative to tariff (0 = June 2018)")
for ax in (axes[0], axes[2]): ax.set_ylabel("Import value (index, June 2018 = 1)")

legend_handles = [
    Line2D([0],[0], color=TREAT_COLOR, lw=1.8, marker="D", ms=4, label="Treated (US origin)"),
    Line2D([0],[0], color="black", lw=2.0, label="Control (non-US origins)"),
    Line2D([0],[0], color="#b8860b", ls="--", lw=1.1, label="Announcement (Mar 2018)"),
    Line2D([0],[0], color="0.30", ls=":",  lw=1.2, label="Tariff in force (Jun 2018)"),
]
fig.legend(handles=legend_handles, loc="lower center", ncol=4,
           frameon=True, fontsize=9, bbox_to_anchor=(0.5, 0.0))
fig.suptitle("EU Imports around the 2018 Retaliatory Tariffs: Import Values",
             fontsize=13, y=0.99)
fig.tight_layout(rect=[0, 0.04, 1, 0.97])
fig.savefig(BASE_DIR / "fig_import_values.png", dpi=150, bbox_inches="tight")
fig.savefig(BASE_DIR / "fig_import_values.pdf", bbox_inches="tight")
print("Saved: fig_import_values.png / fig_import_values.pdf")

# --- Block 7: summary statistic for the text (June 2018 -> June 2019) --------
us_tot = (treat.groupby("date")["value_eur"].sum())
pre  = us_tot.get(BASE_MONTH, float("nan"))
post = us_tot.get(BASE_MONTH + pd.DateOffset(years=1), float("nan"))
print(f"Treated (US) import value: EUR {pre/1e6:,.0f}m (Jun 2018) -> "
      f"EUR {post/1e6:,.0f}m (Jun 2019), {(post/pre-1)*100:+.0f}%")
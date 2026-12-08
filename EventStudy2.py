"""
=============================================================================
 EVENT STUDY -- dynamische Effekte der EU-Vergeltungszoelle
=============================================================================
 Ablegen im selben Ordner wie Data_US.csv, Data_Other.csv, Tariff_Codes.csv.
=============================================================================
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR     = Path(__file__).parent
TREAT_FILE   = BASE_DIR / "Data_US.csv"
CONTROL_FILE = BASE_DIR / "Data_Other.csv"
TARIFF_FILE  = BASE_DIR / "Tariff_Codes.csv"

TARIFF_START = pd.Timestamp("2018-07-01")   # Event-Zeit 0
K_MIN, K_MAX = -18, 17                      # Jan 2017 ... Dez 2019
K_BASE       = -5                           # Referenz = Februar 2018
K_ANNOUNCE   = -4                           # Ankuendigung Maerz 2018

# =============================================================================
# Block 1: Daten laden
# =============================================================================
def load_levels(path):
    df = pd.read_csv(path, dtype={"PARTNER": str, "PRODUCT": str, "PERIOD": str})
    df["INDICATOR_VALUE"] = pd.to_numeric(df["INDICATOR_VALUE"], errors="coerce")
    df = df[df["PERIOD"].str[4:6].between("01", "12")].copy()
    iso = df["PERIOD"].str[:4] + "-" + df["PERIOD"].str[4:6] + "-01"
    df["date"] = pd.to_datetime(iso.to_numpy(dtype=object))
    df = df[df["INDICATORS"].isin(["VALUE_IN_EUR", "QUANTITY_IN_KG"])]
    return (df.pivot_table(index=["PARTNER", "PRODUCT", "date"], columns="INDICATORS",
                           values="INDICATOR_VALUE", aggfunc="sum").reset_index()
              .rename(columns={"PARTNER": "partner", "PRODUCT": "cn8",
                               "VALUE_IN_EUR": "value_eur",
                               "QUANTITY_IN_KG": "quantity_kg"}))

lev = pd.concat([load_levels(TREAT_FILE), load_levels(CONTROL_FILE)], ignore_index=True)
lev = lev[lev["value_eur"].notna() & (lev["value_eur"] > 0)].copy()

rate = pd.read_csv(TARIFF_FILE, dtype={"cn8": str}).set_index("cn8")["rate_decimal"]
lev["rate"] = lev["cn8"].map(rate)

print("=" * 78)
print("DIAGNOSE -- Zollsaetze und Panelstruktur")
print("=" * 78)
unmatched = lev.loc[lev["rate"].isna(), "cn8"].nunique()
print(f"CN8-Codes ohne Treffer in Tariff_Codes.csv: {unmatched}")
lev["rate"] = lev["rate"].fillna(0.0)
print("Verteilung der Zollsaetze ueber CN8-Codes:")
print(lev.drop_duplicates("cn8")["rate"].value_counts().sort_index().to_string())

# =============================================================================
# Block 2: Panel aufbauen
# =============================================================================
lev["unit_value"] = np.where(lev["quantity_kg"] > 0,
                             lev["value_eur"] / lev["quantity_kg"], np.nan)

lev["k"] = ((lev["date"].dt.year  - TARIFF_START.year) * 12
          + (lev["date"].dt.month - TARIFF_START.month))
lev = lev[lev["k"].between(K_MIN, K_MAX)].copy()

lev["us"]      = (lev["partner"] == "US").astype(float)
lev["variety"] = lev["cn8"] + "_" + lev["partner"]
lev["cn8_t"]   = lev["cn8"] + "_" + lev["date"].dt.strftime("%Y%m")

lev["ln_uv"]  = np.log(lev["unit_value"])
lev["ln_qty"] = np.log(lev["quantity_kg"].where(lev["quantity_kg"] > 0))
lev["ln_val"] = np.log(lev["value_eur"])

med = lev.groupby("variety")["unit_value"].transform("median")
lev["uv_ok"] = (lev["unit_value"] / med).between(1/3, 3)

ks = sorted(x for x in lev["k"].unique() if x != K_BASE)
dcols = []
for j in ks:
    c = f"D_{j:+d}"
    lev[c] = lev["us"] * (lev["k"] == j)
    dcols.append(c)

print(f"\nBeobachtungen: {len(lev):,} | CN8-Cluster: {lev['cn8'].nunique()} | "
      f"Varietaeten: {lev['variety'].nunique()}")
print(f"Referenzmonat: k = {K_BASE} "
      f"({(TARIFF_START + pd.DateOffset(months=K_BASE)).strftime('%B %Y')})\n")

# =============================================================================
# Block 3: FE-Schaetzer (mehrere Regressoren, mehrere FE, Cluster-SE)
# =============================================================================
def fe_reg_multi(df, yname, xnames, fes, cluster="cn8", tol=1e-9, maxit=3000):
    cols = [yname] + xnames
    d = df.dropna(subset=cols + fes + [cluster]).copy()
    d = d[np.isfinite(d[cols].to_numpy()).all(axis=1)]

    tmp = d[fes + cols].copy()
    for _ in range(maxit):
        dev = 0.0
        for f in fes:
            m = tmp.groupby(f, observed=True)[cols].transform("mean")
            tmp[cols] -= m
            dev = max(dev, float(np.abs(m.to_numpy()).max()))
        if dev < tol:
            break

    Y = tmp[yname].to_numpy()
    X = tmp[xnames].to_numpy()
    XtXinv = np.linalg.pinv(X.T @ X)
    beta   = XtXinv @ (X.T @ Y)
    resid  = Y - X @ beta

    g      = d[cluster].to_numpy()
    scores = pd.DataFrame(X * resid[:, None]).groupby(g).sum().to_numpy()
    meat   = scores.T @ scores

    N, G = len(d), len(np.unique(g))
    kfe  = sum(d[f].nunique() for f in fes) - (len(fes) - 1)
    corr = (G / (G - 1)) * ((N - 1) / max(N - len(xnames) - kfe, 1))
    se   = np.sqrt(np.clip(np.diag(corr * (XtXinv @ meat @ XtXinv)), 0, None))

    crit = stats.t.ppf(0.975, G - 1)
    tab = pd.DataFrame({"coef": beta, "se": se,
                        "lo": beta - crit * se, "hi": beta + crit * se},
                       index=xnames)
    tab["sig"] = (tab["lo"] > 0) | (tab["hi"] < 0)
    return tab, dict(N=N, G=G)

# =============================================================================
# Block 4: Schaetzen
# =============================================================================
FES = ["variety", "cn8_t"]

specs = {
    "price": dict(y="ln_uv",  sample=lev[lev["uv_ok"]],
                  label="Before-duty exporter price (log unit value)"),
    "qty":   dict(y="ln_qty", sample=lev,
                  label="Import quantity (log kg)"),
    "value": dict(y="ln_val", sample=lev,
                  label="Import value (log EUR)"),
}

results = {}
print("=" * 78)
print("ZAHLEN FUER DEN TEXT")
print("=" * 78)
for key, sp in specs.items():
    tab, info = fe_reg_multi(sp["sample"], sp["y"], dcols, FES)
    tab.insert(0, "k", ks)
    results[key] = (tab, info)

    pre, post = tab[tab["k"] < 0], tab[tab["k"] >= 0]
    print(f"\n{sp['label']}")
    print(f"  N = {info['N']:,} | Cluster = {info['G']}")
    print(f"  Pre-Koeffizienten  (k<0) : Mittel {pre['coef'].mean():+.3f} | "
          f"signifikant: {int(pre['sig'].sum())} von {len(pre)}")
    print(f"  Post-Koeffizienten (k>=0): Mittel {post['coef'].mean():+.3f} | "
          f"signifikant: {int(post['sig'].sum())} von {len(post)}")
    print(f"  Post-Plateau (k>=6)      : Mittel "
          f"{tab.loc[tab['k'] >= 6, 'coef'].mean():+.3f}")

# =============================================================================
# Block 5: Grafik
# =============================================================================
REF_MONTH = (TARIFF_START + pd.DateOffset(months=K_BASE)).strftime("%B %Y")

fig, axes = plt.subplots(3, 1, figsize=(9, 11), sharex=True)
colors = {"price": "#1f4e79", "qty": "#a03623", "value": "#2e6b34"}

for ax, (key, sp) in zip(axes, specs.items()):
    tab, info = results[key]
    kk = np.array(list(tab["k"]) + [K_BASE])
    cc = np.array(list(tab["coef"]) + [0.0])
    lo = np.array(list(tab["lo"])   + [0.0])
    hi = np.array(list(tab["hi"])   + [0.0])
    o  = np.argsort(kk)
    kk, cc, lo, hi = kk[o], cc[o], lo[o], hi[o]

    c = colors[key]
    ax.fill_between(kk, lo, hi, alpha=0.18, color=c, linewidth=0)
    ax.plot(kk, cc, "-", color=c, linewidth=1.2, zorder=3)
    ax.plot(kk, cc, "o", color=c, markersize=4, zorder=4)
    ax.plot([K_BASE], [0], "o", color="white", markeredgecolor=c,
            markeredgewidth=1.4, markersize=7, zorder=5)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(-0.5, color="firebrick", linestyle="--", linewidth=1.1)
    ax.axvline(K_ANNOUNCE - 0.5, color="darkgoldenrod", linestyle=":", linewidth=1.1)

    ax.set_title(f"{sp['label']}   (N = {info['N']:,}, clusters = {info['G']})",
                 fontsize=10.5, loc="left")
    ax.set_ylabel(r"$\beta_k$  (log points)")
    ax.grid(alpha=0.25, linewidth=0.5)

top = axes[0].get_ylim()[1]
axes[0].text(-0.2, top, " Duty in force\n (22 June 2018)",
             color="firebrick", fontsize=8, va="top", ha="left")
axes[0].text(K_ANNOUNCE - 0.8, top, "Announcement\n(March 2018) ",
             color="darkgoldenrod", fontsize=8, va="top", ha="right")

axes[-1].set_xlabel("Months relative to the duty entering into force (0 = July 2018)")
axes[-1].set_xticks(range(K_MIN, K_MAX + 1, 3))

fig.suptitle("Event study: EU retaliatory tariffs on US-origin imports\n"
             f"US-origin imports relative to the same products from CA/CH/JP/CN/NO; "
             f"reference month {REF_MONTH}; 95% CI (clustered by CN8)",
             fontsize=12, y=0.985)
fig.tight_layout(rect=[0, 0, 1, 0.955])

fig.savefig(BASE_DIR / "Event_Study.png", dpi=200, bbox_inches="tight")
fig.savefig(BASE_DIR / "Event_Study.pdf", bbox_inches="tight")

out = pd.concat({k: v[0].set_index("k") for k, v in results.items()}, axis=1)
out.to_csv(BASE_DIR / "event_study_coefs.csv")

print("\n" + "=" * 78)
print(f"Gespeichert: Event_Study.png / Event_Study.pdf / event_study_coefs.csv")
print(f"Referenzmonat der Grafik: {REF_MONTH}")
print("=" * 78)


"""Generate all six Milestone 3 figures (4 static, 1 interactive, 1 advanced)
and compact analytical summary CSVs from the processed Billboard and Spotify tables.

Run from the repository root:
    python scripts/figures.py
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly
import plotly.graph_objects as go
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
from scipy.spatial.distance import squareform

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RAW_BB = ROOT / "data" / "raw" / "billboard" / "charts.csv"
OUT = ROOT / "visuals"
OUT.mkdir(parents=True, exist_ok=True)
PROC.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colour-blind-safe palette
BLUE = "#0072B2"
ORANGE = "#E69F00"
VERMILION = "#D55E00"
SKY = "#56B4E9"
GREEN = "#009E73"
NAVY = "#1B365D"
GREY = "#7F7F7F"

BB_SOURCE = "Source: Billboard Hot 100 weekly charts, 1958-08-04 to 2021-11-06 (Kaggle, dhruvildave)."
SP_SOURCE = (
    "Source: Top Spotify Songs in 73 Feeds (72 national markets + Global Top 50), "
    "2023-10-18 to 2025-06-11 (Kaggle, asaniczka)."
)

# Complete ISO-2 -> (ISO-3, Country Name, Macro-Region) mapping for all 72 national markets
COUNTRY_META: dict[str, tuple[str, str, str]] = {
    "AE": ("ARE", "United Arab Emirates", "MENA"),
    "AR": ("ARG", "Argentina", "Latin America"),
    "AT": ("AUT", "Austria", "W. & C. Europe"),
    "AU": ("AUS", "Australia", "Anglophone"),
    "BE": ("BEL", "Belgium", "W. & C. Europe"),
    "BG": ("BGR", "Bulgaria", "E. Europe & Baltics"),
    "BO": ("BOL", "Bolivia", "Latin America"),
    "BR": ("BRA", "Brazil", "Latin America"),
    "BY": ("BLR", "Belarus", "E. Europe & Baltics"),
    "CA": ("CAN", "Canada", "Anglophone"),
    "CH": ("CHE", "Switzerland", "W. & C. Europe"),
    "CL": ("CHL", "Chile", "Latin America"),
    "CO": ("COL", "Colombia", "Latin America"),
    "CR": ("CRI", "Costa Rica", "Latin America"),
    "CZ": ("CZE", "Czechia", "W. & C. Europe"),
    "DE": ("DEU", "Germany", "W. & C. Europe"),
    "DK": ("DNK", "Denmark", "Nordics"),
    "DO": ("DOM", "Dominican Republic", "Latin America"),
    "EC": ("ECU", "Ecuador", "Latin America"),
    "EE": ("EST", "Estonia", "E. Europe & Baltics"),
    "EG": ("EGY", "Egypt", "MENA"),
    "ES": ("ESP", "Spain", "W. & C. Europe"),
    "FI": ("FIN", "Finland", "Nordics"),
    "FR": ("FRA", "France", "W. & C. Europe"),
    "GB": ("GBR", "United Kingdom", "Anglophone"),
    "GR": ("GRC", "Greece", "S. Europe"),
    "GT": ("GTM", "Guatemala", "Latin America"),
    "HK": ("HKG", "Hong Kong", "East & SE Asia"),
    "HN": ("HND", "Honduras", "Latin America"),
    "HU": ("HUN", "Hungary", "W. & C. Europe"),
    "ID": ("IDN", "Indonesia", "East & SE Asia"),
    "IE": ("IRL", "Ireland", "Anglophone"),
    "IL": ("ISR", "Israel", "MENA"),
    "IN": ("IND", "India", "South Asia"),
    "IS": ("ISL", "Iceland", "Nordics"),
    "IT": ("ITA", "Italy", "S. Europe"),
    "JP": ("JPN", "Japan", "East & SE Asia"),
    "KR": ("KOR", "South Korea", "East & SE Asia"),
    "KZ": ("KAZ", "Kazakhstan", "Central Asia"),
    "LT": ("LTU", "Lithuania", "E. Europe & Baltics"),
    "LU": ("LUX", "Luxembourg", "W. & C. Europe"),
    "LV": ("LVA", "Latvia", "E. Europe & Baltics"),
    "MA": ("MAR", "Morocco", "MENA"),
    "MX": ("MEX", "Mexico", "Latin America"),
    "MY": ("MYS", "Malaysia", "East & SE Asia"),
    "NG": ("NGA", "Nigeria", "Sub-Saharan Africa"),
    "NI": ("NIC", "Nicaragua", "Latin America"),
    "NL": ("NLD", "Netherlands", "W. & C. Europe"),
    "NO": ("NOR", "Norway", "Nordics"),
    "NZ": ("NZL", "New Zealand", "Anglophone"),
    "PA": ("PAN", "Panama", "Latin America"),
    "PE": ("PER", "Peru", "Latin America"),
    "PH": ("PHL", "Philippines", "East & SE Asia"),
    "PK": ("PAK", "Pakistan", "South Asia"),
    "PL": ("POL", "Poland", "W. & C. Europe"),
    "PT": ("PRT", "Portugal", "S. Europe"),
    "PY": ("PRY", "Paraguay", "Latin America"),
    "RO": ("ROU", "Romania", "E. Europe & Baltics"),
    "SA": ("SAU", "Saudi Arabia", "MENA"),
    "SE": ("SWE", "Sweden", "Nordics"),
    "SG": ("SGP", "Singapore", "East & SE Asia"),
    "SK": ("SVK", "Slovakia", "W. & C. Europe"),
    "SV": ("SLV", "El Salvador", "Latin America"),
    "TH": ("THA", "Thailand", "East & SE Asia"),
    "TR": ("TUR", "Türkiye", "MENA / Eurasia"),
    "TW": ("TWN", "Taiwan", "East & SE Asia"),
    "UA": ("UKR", "Ukraine", "E. Europe & Baltics"),
    "US": ("USA", "United States", "Anglophone"),
    "UY": ("URY", "Uruguay", "Latin America"),
    "VE": ("VEN", "Venezuela", "Latin America"),
    "VN": ("VNM", "Vietnam", "East & SE Asia"),
    "ZA": ("ZAF", "South Africa", "Sub-Saharan Africa"),
}


def load_billboard_songs() -> pd.DataFrame:
    """Load song-level Billboard table (preferring processed output)."""
    proc_songs = PROC / "billboard_songs.csv"
    if proc_songs.exists():
        songs = pd.read_csv(
            proc_songs,
            parse_dates=["debut_date", "last_date"],
            keep_default_na=False,
            na_values=[""],
        )
        songs["total_weeks"] = pd.to_numeric(songs["total_weeks"], errors="coerce")
        songs["peak"] = pd.to_numeric(songs["peak"], errors="coerce")
        songs["debut_year"] = songs["debut_date"].dt.year
    elif RAW_BB.exists():
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from common import make_song_key  # noqa: E402

        charts = pd.read_csv(RAW_BB, keep_default_na=False, na_values=[""])
        charts["date"] = pd.to_datetime(charts["date"], format="%Y-%m-%d")
        charts["rank"] = pd.to_numeric(charts["rank"], errors="coerce")
        charts["song_id"] = charts["song"].str.strip() + " || " + charts["artist"].str.strip()
        songs = (
            charts.groupby("song_id", as_index=False)
            .agg(
                song=("song", "first"),
                artist=("artist", "first"),
                debut_date=("date", "min"),
                last_date=("date", "max"),
                total_weeks=("date", "nunique"),
                peak=("rank", "min"),
            )
        )
        songs["debut_year"] = songs["debut_date"].dt.year
        songs["song_key"] = [
            make_song_key(s, a) for s, a in zip(songs["song"], songs["artist"])
        ]
    else:
        raise FileNotFoundError(
            "Missing data/processed/billboard_songs.csv and data/raw/billboard/charts.csv. "
            "Run python scripts/download_data.py and python scripts/preprocess.py first."
        )

    # Exclude 2021 debuts due to right-censoring (dataset ends 2021-11-06)
    songs = songs[songs["debut_year"] <= 2020].copy()
    songs["lead_artist"] = songs["song_key"].fillna("").astype(str).str.split("|").str[-1]
    same_wk = songs.groupby(["debut_date", "lead_artist"])["song_id"].transform("count")
    songs["same_week_artist_debuts"] = np.where(songs["lead_artist"] != "", same_wk, 1)
    songs["is_album_bomb"] = songs["same_week_artist_debuts"] >= 3
    return songs


def fig1_lifespan_trend(songs: pd.DataFrame) -> None:
    """Static Figure 1: Annual median Hot 100 lifespan + IQR band (1958-2020)."""
    g = songs.groupby("debut_year")["total_weeks"]
    med, q1, q3 = g.median(), g.quantile(0.25), g.quantile(0.75)

    # Export Q1 annual summary CSV
    t10_med = songs[songs["peak"] <= 10].groupby("debut_year")["total_weeks"].median()
    mid_med = songs[songs["peak"].between(11, 50)].groupby("debut_year")["total_weeks"].median()
    low_med = songs[songs["peak"] > 50].groupby("debut_year")["total_weeks"].median()
    bomb_sh = songs.groupby("debut_year")["is_album_bomb"].mean() * 100
    n_debut = songs.groupby("debut_year")["song_id"].count()
    q1_sum = pd.DataFrame(
        {
            "debut_year": med.index,
            "n_songs": n_debut.values,
            "median_weeks": med.values,
            "q25_weeks": q1.values,
            "q75_weeks": q3.values,
            "top10_median_weeks": t10_med.reindex(med.index).values,
            "mid_11_50_median_weeks": mid_med.reindex(med.index).values,
            "lower_51_100_median_weeks": low_med.reindex(med.index).values,
            "album_bomb_share_pct": np.round(bomb_sh.values, 2),
        }
    )
    q1_sum.to_csv(PROC / "q1_annual_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.fill_between(
        med.index, q1, q3, color=BLUE, alpha=0.18, label="Middle 50% of songs (25th–75th pct)"
    )
    ax.plot(med.index, med, color=BLUE, lw=2.4, label="Median song lifespan")

    # Reference line at 1991 (SoundScan + 20-week recurrent rule)
    ax.axvline(1991, color=GREY, ls="--", lw=1.1, alpha=0.8)
    ax.text(
        1991.6,
        22.3,
        "1991: SoundScan &\n20-wk recurrent rule",
        fontsize=8.5,
        color="#444444",
        va="top",
    )

    peak_year = int(med.idxmax())
    ax.annotate(
        f"{peak_year} peak: median {med[peak_year]:.0f} weeks",
        xy=(peak_year, med[peak_year]),
        xytext=(1973, 21.6),
        fontsize=9.5,
        fontweight="bold",
        color="#111111",
        arrowprops=dict(arrowstyle="->", color="#222222", lw=1.2),
    )
    ax.annotate(
        f"2020: median {med[2020]:.0f} weeks (-90%)",
        xy=(2020, med[2020]),
        xytext=(2001.5, 3.2),
        fontsize=9.5,
        fontweight="bold",
        color=VERMILION,
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=1.4),
    )
    ax.annotate(
        "1960s baseline:\n~7 weeks",
        xy=(1965, med[1965]),
        xytext=(1959.5, 13.8),
        fontsize=8.5,
        color="#333333",
        arrowprops=dict(arrowstyle="->", color="#555555", lw=1.0),
    )

    ax.set_title(
        "Hits lasted longer for four decades, then collapsed to 2 weeks in the streaming era",
        loc="left",
        fontsize=12.2,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Year the song first entered the Billboard Hot 100", fontsize=10)
    ax.set_ylabel("Total weeks on the Hot 100 (per song)", fontsize=10)
    ax.set_ylim(0, 24.5)
    ax.set_xlim(1957, 2021.5)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22, ls=":")
    fig.text(
        0.01,
        0.01,
        f"{BB_SOURCE} Songs debuting in 2021 excluded (right-censored; n = {len(songs):,} songs).",
        fontsize=8,
        color="dimgrey",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(OUT / "fig1_lifespan_trend.png", dpi=180)
    plt.close(fig)


def fig2_lifespan_distribution(songs: pd.DataFrame) -> None:
    """Static Figure 2: Step histogram comparing 1990-2004 vs 2015-2020 lifespans."""
    eras = {
        "1990–2004 (CD / radio peak)": (1990, 2004, ORANGE),
        "2015–2020 (streaming era)": (2015, 2020, BLUE),
    }
    bins = np.arange(0.5, 61.5, 1)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))

    for name, (a, b, col) in eras.items():
        w = songs.loc[songs["debut_year"].between(a, b), "total_weeks"]
        share = (w <= 2).mean() * 100
        ax.hist(
            w.clip(upper=60),
            bins=bins,
            weights=np.full(len(w), 100.0 / len(w)),
            histtype="step",
            lw=2.3,
            color=col,
            label=f"{name} (n={len(w):,}; {share:.0f}% gone within 2 weeks)",
        )

    ax.annotate(
        "Streaming spike: 32% last\nonly 1 week (43% <= 2 wks)",
        xy=(1.3, 32.4),
        xytext=(6.5, 29.0),
        fontsize=9,
        fontweight="bold",
        color=BLUE,
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.3),
    )
    ax.annotate(
        "20-week recurrent rule wall:\n23% of 1990–2004 songs removed at wk 20",
        xy=(20.0, 22.9),
        xytext=(24.5, 21.5),
        fontsize=9,
        color="#8A5A00",
        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.3),
    )

    ax.set_title(
        "In the streaming era, 43% of charting songs vanish within two weeks",
        loc="left",
        fontsize=12.2,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Total weeks on the Hot 100 (runs over 60 weeks grouped at 60)", fontsize=10)
    ax.set_ylabel("Share of debuting songs in era (%)", fontsize=10)
    ax.set_ylim(0, 35.5)
    ax.set_xlim(0, 61.5)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22, ls=":")
    fig.text(0.01, 0.01, BB_SOURCE, fontsize=8, color="dimgrey")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(OUT / "fig2_lifespan_distribution.png", dpi=180)
    plt.close(fig)


def fig3_polarization_album_bombs(songs: pd.DataFrame) -> None:
    """Static Figure 3: Peak-rank polarization & simultaneous album-bomb surge."""
    sub = songs[songs["debut_year"].between(1960, 2020)].copy()

    # Panel A data: 3-year centered rolling median by peak tier (<= 3 lines, directly labeled)
    years = np.arange(1960, 2021)
    tiers = [
        ("Top 10 hits\n(peak 1–10)", sub["peak"] <= 10, VERMILION),
        ("Mid-tier\n(peak 11–50)", sub["peak"].between(11, 50), SKY),
        ("Lower half\n(peak 51–100)", sub["peak"] > 50, BLUE),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.4))

    for label, mask, color in tiers:
        yr_med = sub.loc[mask].groupby("debut_year")["total_weeks"].median().reindex(years)
        era_med = sub.loc[mask & sub["debut_year"].between(2015, 2020), "total_weeks"].median()
        smooth = yr_med.rolling(3, center=True, min_periods=1).mean()
        ax1.plot(years, smooth, lw=2.4, color=color)
        end_y = float(smooth.iloc[-1])
        y_off = end_y
        if "Lower half" in label:
            y_off = max(end_y + 1.6, 2.8)
        elif "Mid-tier" in label:
            y_off = end_y + 0.5
        ax1.text(
            2020.8,
            y_off,
            f"{label}: {era_med:.0f}w\n(2015–20 med.)",
            color=color,
            fontsize=8.4,
            fontweight="bold",
            va="center",
        )

    ax1.annotate(
        "Top-10 hits reached\n28 wks in 2015–2020\n(vs. 23 wks in 1990–2004)",
        xy=(2017, 29.0),
        xytext=(1974, 30.2),
        fontsize=8.5,
        color=VERMILION,
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=1.1),
    )
    ax1.set_title(
        "A. Top-10 hits stayed longer; ranks 51–100 collapsed",
        loc="left",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("Debut year on the Hot 100", fontsize=9.8)
    ax1.set_ylabel("Weeks on chart (3-yr rolling median)", fontsize=9.8)
    ax1.set_xlim(1960, 2034.5)
    ax1.set_xticks([1960, 1970, 1980, 1990, 2000, 2010, 2020])
    ax1.set_ylim(0, 36)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(axis="y", alpha=0.22, ls=":")

    # Panel B: Share of debuts from "album bombs" (>=3 debuts by same lead artist in same week)
    s90 = songs[songs["debut_year"].between(1990, 2020)]
    bomb_yr = s90.groupby("debut_year")["is_album_bomb"].mean() * 100
    bar_colors = [BLUE if y >= 2015 else "#9FBAD1" for y in bomb_yr.index]
    ax2.bar(bomb_yr.index, bomb_yr.values, width=0.78, color=bar_colors, edgecolor="none")

    ax2.annotate(
        "1990–2004: 0% album bombs\n(single-release rules)",
        xy=(1997, 0.6),
        xytext=(1990.5, 14.0),
        fontsize=8.5,
        color="#444444",
        arrowprops=dict(arrowstyle="->", color="#666666", lw=1.0),
    )
    ax2.annotate(
        "2018: 43% (e.g., Drake\ndebuts 19 tracks in 1 wk)",
        xy=(2018, bomb_yr.loc[2018]),
        xytext=(2001.5, 43.5),
        fontsize=8.5,
        color=NAVY,
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.1),
    )
    ax2.annotate(
        f"2020: {bomb_yr.loc[2020]:.1f}% of all debuts\n(median lifespan = 1 week)",
        xy=(2020, bomb_yr.loc[2020]),
        xytext=(2003.5, 53.0),
        fontsize=8.8,
        fontweight="bold",
        color=BLUE,
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2),
    )

    ax2.set_title(
        "B. Multi-track 'album bombs' surged past 50% of debuts",
        loc="left",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("Debut year (1990–2020)", fontsize=9.8)
    ax2.set_ylabel("Share of annual debuts in >=3-song artist drops (%)", fontsize=9.8)
    ax2.set_xlim(1989, 2021.2)
    ax2.set_ylim(0, 60)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="y", alpha=0.22, ls=":")

    fig.suptitle(
        "Top-10 hits last longer than ever — streaming album drops caused the 2-week collapse",
        x=0.01,
        ha="left",
        fontsize=12.6,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.01,
        0.01,
        f"{BB_SOURCE} 'Album bomb' = >=3 simultaneous debuts by one lead artist (2015–20 median: 1 wk vs. 11 wks standalone).",
        fontsize=7.9,
        color="dimgrey",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(OUT / "fig3_polarization_album_bombs.png", dpi=180)
    plt.close(fig)


def compute_q2_similarity() -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Compute 72x72 weekly Jaccard matrix and country-level divergence metrics."""
    cw = pd.read_csv(PROC / "spotify_country_week.csv", keep_default_na=False, na_values=[""])
    tracks = pd.read_csv(PROC / "spotify_tracks.csv", keep_default_na=False, na_values=[""])
    daily = pd.read_csv(PROC / "spotify_track_country_day.csv", keep_default_na=False, na_values=[""])

    glob = daily[daily["country"] == "GLOBAL"].copy()
    glob["dt"] = pd.to_datetime(glob["snapshot_date"])
    glob["week_start"] = (
        glob["dt"] - pd.to_timedelta(glob["dt"].dt.weekday, unit="D")
    ).dt.strftime("%Y-%m-%d")
    glob_latest = glob.groupby("week_start")["snapshot_date"].transform("max")
    glob_wk = glob[glob["snapshot_date"] == glob_latest]
    glob_sets = {w: set(g["spotify_id"]) for w, g in glob_wk.groupby("week_start")}

    countries = sorted(cw["country"].unique())
    idx_map = {c: i for i, c in enumerate(countries)}
    k = len(countries)

    jacc_sum = np.zeros((k, k), dtype=float)
    jacc_cnt = np.zeros((k, k), dtype=int)
    glob_sum = np.zeros(k, dtype=float)
    glob_cnt = np.zeros(k, dtype=int)

    for w, grp in cw.groupby("week_start"):
        c_sets = {c: set(s["spotify_id"]) for c, s in grp.groupby("country")}
        present = [c for c in countries if c in c_sets and len(c_sets[c]) >= 25]
        gset = glob_sets.get(w, set())
        for c in present:
            i = idx_map[c]
            if gset:
                glob_sum[i] += len(c_sets[c] & gset) / len(c_sets[c] | gset)
                glob_cnt[i] += 1
        for a_i in range(len(present)):
            ca = present[a_i]
            ia = idx_map[ca]
            sa = c_sets[ca]
            jacc_sum[ia, ia] += 1.0
            jacc_cnt[ia, ia] += 1
            for b_i in range(a_i + 1, len(present)):
                cb = present[b_i]
                ib = idx_map[cb]
                sb = c_sets[cb]
                uni = len(sa | sb)
                val = len(sa & sb) / uni if uni else 0.0
                jacc_sum[ia, ib] += val
                jacc_sum[ib, ia] += val
                jacc_cnt[ia, ib] += 1
                jacc_cnt[ib, ia] += 1

    jacc = np.divide(jacc_sum, np.maximum(jacc_cnt, 1))
    mean_other = (jacc.sum(axis=1) - 1.0) / (k - 1) * 100.0
    glob_jacc = np.divide(glob_sum, np.maximum(glob_cnt, 1)) * 100.0

    tc_map = tracks.set_index("spotify_id")["n_countries"].to_dict()
    cw["track_n_countries"] = cw["spotify_id"].map(tc_map)
    local1 = cw.groupby("country")["track_n_countries"].apply(lambda x: (x == 1).mean() * 100.0)
    local3 = cw.groupby("country")["track_n_countries"].apply(lambda x: (x <= 3).mean() * 100.0)

    # Longest-charting signature track in each country
    top_tracks = (
        cw.groupby(["country", "spotify_id", "name", "artists"])
        .size()
        .reset_index(name="weeks_charted")
        .sort_values(["country", "weeks_charted"], ascending=[True, False])
        .drop_duplicates("country")
        .set_index("country")
    )

    j_off = jacc.copy()
    np.fill_diagonal(j_off, -1.0)
    best_idx = j_off.argmax(axis=1)
    best_val = j_off.max(axis=1) * 100.0

    rows = []
    for i, c in enumerate(countries):
        iso3, cname, region = COUNTRY_META.get(c, (c, c, "Other"))
        partner_code = countries[int(best_idx[i])]
        partner_name = COUNTRY_META.get(partner_code, (partner_code, partner_code, ""))[1]
        tr_row = top_tracks.loc[c]
        sig_track = f"{tr_row['name']} — {tr_row['artists']} ({int(tr_row['weeks_charted'])} wks)"
        rows.append(
            {
                "country": c,
                "iso3": iso3,
                "country_name": cname,
                "region": region,
                "global_jaccard_pct": round(float(glob_jacc[i]), 2),
                "mean_world_jaccard_pct": round(float(mean_other[i]), 2),
                "local_1country_pct": round(float(local1[c]), 2),
                "local_le3_pct": round(float(local3[c]), 2),
                "closest_partner_code": partner_code,
                "closest_partner_name": partner_name,
                "closest_partner_jaccard_pct": round(float(best_val[i]), 2),
                "closest_partner_jaccard_1dp": round(float(best_val[i]), 1),
                "signature_track": sig_track,
            }
        )

    cdf = pd.DataFrame(rows)
    cdf.drop(columns=["closest_partner_jaccard_1dp"]).sort_values(
        "global_jaccard_pct", ascending=False
    ).to_csv(PROC / "q2_country_similarity_summary.csv", index=False)
    return cdf, jacc, countries


def fig4_global_reach_longevity() -> None:
    """Static Figure 4: Q3 Multi-country breadth vs global & within-country durability."""
    tracks = pd.read_csv(PROC / "spotify_tracks.csv", keep_default_na=False, na_values=[""])
    daily = pd.read_csv(PROC / "spotify_track_country_day.csv", keep_default_na=False, na_values=[""])

    max_dt = pd.to_datetime(daily["snapshot_date"].max())
    tracks["first_seen_dt"] = pd.to_datetime(tracks["first_seen"])
    # Exclude GLOBAL-only rows (n_countries == 0) and right-censored tracks debuting in final 60 days
    q3 = tracks[
        (tracks["n_countries"] >= 1)
        & (tracks["first_seen_dt"] <= max_dt - pd.Timedelta(days=60))
    ].copy()

    d_nat = daily[daily["country"] != "GLOBAL"]
    per_tc = (
        d_nat.groupby(["spotify_id", "country"])["snapshot_date"]
        .nunique()
        .reset_index(name="c_days")
    )
    tc_stats = per_tc.groupby("spotify_id")["c_days"].agg(
        median_country_days="median", max_country_days="max"
    )
    q3 = q3.merge(tc_stats, on="spotify_id", how="left")

    tier_labels = [
        "1 country\n(Local only)",
        "2–5 countries\n(Regional)",
        "6–15 countries\n(Multi-market)",
        "16–39 countries\n(Broad)",
        "40–72 countries\n(Global smash)",
    ]
    q3["reach_tier"] = pd.cut(
        q3["n_countries"], bins=[0, 1, 5, 15, 39, 75], labels=tier_labels
    )

    g3 = (
        q3.groupby("reach_tier", observed=False)
        .agg(
            tracks=("spotify_id", "count"),
            med_chart_days=("chart_days", "median"),
            q25_days=("chart_days", lambda x: x.quantile(0.25)),
            q75_days=("chart_days", lambda x: x.quantile(0.75)),
            med_per_country_days=("median_country_days", "median"),
            med_best_rank=("best_rank", "median"),
            pct_top10=("best_rank", lambda x: (x <= 10).mean() * 100.0),
            pct_90days=("chart_days", lambda x: (x >= 90).mean() * 100.0),
        )
        .reset_index()
    )
    g3["share_of_tracks_pct"] = np.round(g3["tracks"] / len(q3) * 100.0, 2)
    g3.to_csv(PROC / "q3_reach_longevity_summary.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.4), sharey=True)
    y_pos = np.arange(len(g3))
    bar_h = 0.36

    # Panel A: Median global chart_days vs median per-country stay (0-based horizontal bars)
    b1 = ax1.barh(
        y_pos - bar_h / 2,
        g3["med_chart_days"],
        height=bar_h,
        color=BLUE,
        label="Global active lifespan (distinct days on >=1 chart)",
    )
    b2 = ax1.barh(
        y_pos + bar_h / 2,
        g3["med_per_country_days"],
        height=bar_h,
        color=ORANGE,
        label="Within-country stay (median days per charting market)",
    )

    for idx_r, row in g3.iterrows():
        ax1.text(
            row["med_chart_days"] + 1.8,
            idx_r - bar_h / 2,
            f"{row['med_chart_days']:.1f}d (IQR {row['q25_days']:.0f}–{row['q75_days']:.0f})",
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color=BLUE,
        )
        ax1.text(
            row["med_per_country_days"] + 1.8,
            idx_r + bar_h / 2,
            f"{row['med_per_country_days']:.1f}d / market",
            va="center",
            fontsize=8.2,
            color="#8A5A00",
        )

    y_tick_labels = [
        f"{lbl}\n(n={cnt:,}; {sh:.1f}%)"
        for lbl, cnt, sh in zip(g3["reach_tier"], g3["tracks"], g3["share_of_tracks_pct"])
    ]
    ax1.set_yticks(y_pos, y_tick_labels, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 145)
    ax1.set_xlabel("Median chart duration (days)", fontsize=9.8)
    ax1.set_title(
        "A. Global smashes last 13x longer (and 4.5x longer per country)",
        loc="left",
        fontsize=10.8,
        fontweight="bold",
    )
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", loc="upper right", fontsize=8.0)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(axis="x", alpha=0.22, ls=":")

    # Panel B: Share reaching Top 10 and surviving >=90 days
    ax2.barh(
        y_pos - bar_h / 2,
        g3["pct_top10"],
        height=bar_h,
        color=VERMILION,
        label="Reached Top-10 peak rank (#1–#10)",
    )
    ax2.barh(
        y_pos + bar_h / 2,
        g3["pct_90days"],
        height=bar_h,
        color=GREEN,
        label="Sustained >= 90 active chart days",
    )
    for idx_r, row in g3.iterrows():
        ax2.text(
            row["pct_top10"] + 1.5,
            idx_r - bar_h / 2,
            f"{row['pct_top10']:.1f}% (med. #{int(row['med_best_rank'])})",
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color=VERMILION,
        )
        ax2.text(
            row["pct_90days"] + 1.5,
            idx_r + bar_h / 2,
            f"{row['pct_90days']:.1f}%",
            va="center",
            fontsize=8.3,
            color=GREEN,
        )

    ax2.set_xlim(0, 128)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_xlabel("Share of tracks in geographic reach tier (%)", fontsize=9.8)
    ax2.set_title(
        "B. 98.8% of 40+ country smashes hit Top 10; half last 90+ days",
        loc="left",
        fontsize=10.8,
        fontweight="bold",
    )
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", loc="upper right", fontsize=8.0)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="x", alpha=0.22, ls=":")

    fig.suptitle(
        "Crossing borders multiplies song longevity 13-fold — even inside individual markets",
        x=0.01,
        ha="left",
        fontsize=12.6,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.01,
        0.01,
        f"{SP_SOURCE} n = {len(q3):,} tracks (>=1 country; final 60 days excluded for right-censoring).",
        fontsize=7.9,
        color="dimgrey",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(OUT / "fig4_global_reach_longevity.png", dpi=180)
    plt.close(fig)


def fig5_interactive_global_map(cdf: pd.DataFrame) -> dict:
    """Interactive Figure (Fig 5): Plotly Choropleth & Market Divergence Explorer."""
    # Ensure local offline fallback bundle exists in visuals/
    bundled_js = Path(plotly.__file__).resolve().parent / "package_data" / "plotly.min.js"
    local_js = OUT / "plotly-4.1.1.min.js"
    if bundled_js.exists() and not local_js.exists():
        shutil.copy2(bundled_js, local_js)

    hover_text = [
        (
            f"<b>{r.country_name} ({r.country})</b> — {r.region}<br>"
            f"Global Top-50 Overlap (Jaccard): <b>{r.global_jaccard_pct:.1f}%</b><br>"
            f"1-Country Domestic Share: <b>{r.local_1country_pct:.1f}%</b> "
            f"(<=3 markets: {r.local_le3_pct:.1f}%)<br>"
            f"Mean Similarity to Other 71 Markets: <b>{r.mean_world_jaccard_pct:.2f}%</b><br>"
            f"Closest Musical Twin: <b>{r.closest_partner_name} ({r.closest_partner_jaccard_1dp:.1f}%)</b><br>"
            f"Longest-Charting Track: {r.signature_track}"
        )
        for r in cdf.itertuples()
    ]

    metrics = [
        (
            "Global Top-50 Overlap (%)",
            cdf["global_jaccard_pct"].tolist(),
            "YlGnBu",
            "Global Overlap (%)",
            0,
            45,
        ),
        (
            "1-Country Domestic Share (%)",
            cdf["local_1country_pct"].tolist(),
            "YlOrRd",
            "Domestic Only (%)",
            0,
            100,
        ),
        (
            "Mean World Similarity (%)",
            cdf["mean_world_jaccard_pct"].tolist(),
            "Viridis",
            "Mean Jaccard (%)",
            0,
            13,
        ),
    ]

    base_geo = dict(
        projection_type="natural earth",
        projection_scale=1,
        center=dict(lon=0, lat=8),
        showframe=False,
        showcoastlines=True,
        coastlinecolor="#CBD5E0",
        showcountries=True,
        countrycolor="#E2E8F0",
        landcolor="#F1F5F9",
        oceancolor="#FFFFFF",
        showocean=True,
        lataxis_range=[-55, 72],
        lonaxis_range=[-180, 180],
    )

    fig = go.Figure()
    for idx_m, (m_title, vals, cscale, bar_title, zmin, zmax) in enumerate(metrics):
        fig.add_trace(
            go.Choropleth(
                locations=cdf["iso3"].tolist(),
                z=vals,
                text=hover_text,
                hoverinfo="text",
                colorscale=cscale,
                zmin=zmin,
                zmax=zmax,
                visible=(idx_m == 0),
                marker_line_color="#FFFFFF",
                marker_line_width=0.6,
                colorbar=dict(
                    title=dict(text=bar_title, font=dict(size=12)),
                    ticksuffix="%",
                    thickness=15,
                    len=0.78,
                ),
            )
        )

    buttons = []
    subtitles = [
        "Metric: Weekly Jaccard overlap with Spotify Global Top 50 (CA & GB: 41.0% vs. Türkiye & Nigeria: 0.4%)",
        "Metric: Share of weekly Top-50 entries charting ONLY in that single country (Türkiye: 97.4%, Nigeria: 95.3%, Japan: 81.3%)",
        "Metric: Average weekly pairwise Jaccard similarity across all 71 other national markets (global mean: 6.4%)",
    ]
    for idx_m, (m_title, _, _, _, _, _) in enumerate(metrics):
        vis = [i == idx_m for i in range(len(metrics))]
        buttons.append(
            dict(
                label=m_title,
                method="update",
                args=[
                    {"visible": vis},
                    {
                        "title.subtitle.text": subtitles[idx_m],
                    },
                ],
            )
        )

    fig.update_layout(
        title=dict(
            text="<b>Anglophone and Latin markets mirror the Global Top 50, while Türkiye, Nigeria and Japan listen locally</b>",
            subtitle=dict(text=subtitles[0], font=dict(size=12, color="#4A5568")),
            x=0.01,
            y=0.97,
            xanchor="left",
            yanchor="top",
            font=dict(size=15, color="#1A202C"),
        ),
        geo=base_geo,
        updatemenus=[
            dict(
                type="buttons",
                direction="right",
                x=0.01,
                y=1.01,
                xanchor="left",
                yanchor="bottom",
                bgcolor="#F8FAFC",
                bordercolor="#CBD5E1",
                font=dict(size=11.5),
                buttons=buttons,
            ),
            dict(
                type="buttons",
                direction="right",
                x=0.99,
                y=1.01,
                xanchor="right",
                yanchor="bottom",
                bgcolor="#FFF7ED",
                bordercolor="#FDBA74",
                font=dict(size=11.5),
                buttons=[
                    dict(
                        label="Reset Map View",
                        method="relayout",
                        args=[
                            {
                                "geo.projection.scale": 1,
                                "geo.center.lon": 0,
                                "geo.center.lat": 8,
                                "geo.lataxis.range": [-55, 72],
                                "geo.lonaxis.range": [-180, 180],
                            }
                        ],
                    )
                ],
            ),
        ],
        margin=dict(l=12, r=12, t=132, b=48),
        height=600,
        paper_bgcolor="#FFFFFF",
        annotations=[
            dict(
                x=0.01,
                y=-0.04,
                xref="paper",
                yref="paper",
                showarrow=False,
                align="left",
                font=dict(size=10.5, color="#64748B"),
                text=(
                    "Hover any country for exact overlap, domestic share, closest musical twin, and #1 signature track. "
                    "Grey countries are not among the 72 national feeds in the Kaggle Spotify dataset."
                ),
            )
        ],
    )

    out_html = OUT / "fig5_interactive_global_map.html"
    fig.write_html(
        str(out_html),
        include_plotlyjs="cdn",
        full_html=True,
        config={"responsive": True, "displaylogo": False},
    )
    # Inject offline fallback to visuals/plotly-4.1.1.min.js right after the CDN script tag
    html5_txt = out_html.read_text(encoding="utf-8")
    cdn_end = 'crossorigin="anonymous"></script>'
    fallback_snippet = (
        '<script>if(!window.Plotly){document.write(\'<script src="plotly-4.1.1.min.js" charset="utf-8"><\\/script>\');}</script>'
    )
    if cdn_end in html5_txt and fallback_snippet not in html5_txt:
        html5_txt = html5_txt.replace(cdn_end, cdn_end + fallback_snippet, 1)
        out_html.write_text(html5_txt, encoding="utf-8")

    # Build clean, compact inline spec for index.html (where HTML buttons/title handle controls responsively)
    raw_spec = json.loads(fig.to_json())
    inline_spec = {
        "data": raw_spec["data"],
        "layout": {
            "geo": base_geo,
            "margin": {"l": 4, "r": 4, "t": 8, "b": 8},
            "height": 490,
            "paper_bgcolor": "#FFFFFF",
        },
    }
    index_html = ROOT / "index.html"
    if index_html.exists():
        html_txt = index_html.read_text(encoding="utf-8")
        s_tag, e_tag = "/* FIG5_SPEC_START */", "/* FIG5_SPEC_END */"
        if s_tag in html_txt and e_tag in html_txt:
            before = html_txt.split(s_tag, 1)[0]
            after = html_txt.split(e_tag, 1)[1]
            spec_str = json.dumps(inline_spec, ensure_ascii=False, separators=(",", ":"))
            index_html.write_text(f"{before}{s_tag}{spec_str}{e_tag}{after}", encoding="utf-8")
    return inline_spec


def fig6_advanced_taste_clustermap(
    cdf: pd.DataFrame, jacc: np.ndarray, countries: list[str]
) -> None:
    """Advanced Figure (Fig 6): Optimal-leaf hierarchical clustering 72x72 Jaccard matrix
    + top dendrogram + aligned right-margin single-country domestic share panel."""
    dist = np.clip(1.0 - jacc, 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="average", optimal_ordering=True)
    order = leaves_list(Z)

    jacc_ord = jacc[np.ix_(order, order)] * 100.0
    np.fill_diagonal(jacc_ord, np.nan)  # Blank self-diagonal so colour scale highlights real pairs
    codes_ord = [countries[i] for i in order]
    cdf_idx = cdf.set_index("country")
    local1_ord = np.array([cdf_idx.loc[c, "local_1country_pct"] for c in codes_ord])

    fig = plt.figure(figsize=(15.5, 13.6))
    gs = gridspec.GridSpec(
        2,
        3,
        width_ratios=[11.5, 2.3, 0.35],
        height_ratios=[1.8, 11.5],
        wspace=0.05,
        hspace=0.03,
    )

    ax_dend = fig.add_subplot(gs[0, 0])
    ax_heat = fig.add_subplot(gs[1, 0])
    ax_bar = fig.add_subplot(gs[1, 1], sharey=ax_heat)
    ax_cbar = fig.add_subplot(gs[1, 2])

    # 1. Top dendrogram
    dendrogram(
        Z,
        ax=ax_dend,
        no_labels=True,
        color_threshold=0,
        above_threshold_color="#334155",
    )
    ax_dend.set_xlim(0, len(countries) * 10)
    ax_dend.set_ylabel("Jaccard\ndistance\n(1 - J)", fontsize=8.5)
    ax_dend.spines[["top", "right", "bottom"]].set_visible(False)
    ax_dend.set_xticks([])
    ax_dend.set_yticks([0.4, 0.7, 1.0])
    ax_dend.tick_params(axis="y", labelsize=8)

    # 2. 72x72 Pairwise Jaccard Heatmap
    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad("#E2E8F0")
    im = ax_heat.imshow(
        jacc_ord,
        aspect="auto",
        cmap=cmap,
        vmin=0,
        vmax=65,
        interpolation="nearest",
    )

    ticks = np.arange(len(codes_ord))
    ax_heat.set_xticks(ticks)
    ax_heat.set_yticks(ticks)
    ax_heat.set_xticklabels(codes_ord, rotation=90, fontsize=6.8)
    ax_heat.set_yticklabels(codes_ord, fontsize=6.8)

    # Highlight Türkiye (TR) and other notable poles on axes
    highlight_islands = {"TR", "NG", "JP", "BR", "IN"}
    highlight_core = {"US", "GB", "CA"}
    for tick_lbl, code in zip(ax_heat.get_xticklabels(), codes_ord):
        if code in highlight_islands:
            tick_lbl.set_color(VERMILION)
            tick_lbl.set_fontweight("bold")
        elif code in highlight_core:
            tick_lbl.set_color(NAVY)
            tick_lbl.set_fontweight("bold")
    for tick_lbl, code in zip(ax_heat.get_yticklabels(), codes_ord):
        if code in highlight_islands:
            tick_lbl.set_color(VERMILION)
            tick_lbl.set_fontweight("bold")
        elif code in highlight_core:
            tick_lbl.set_color(NAVY)
            tick_lbl.set_fontweight("bold")

    # Programmatically locate contiguous regional blocks for clean dashed callouts
    def _span_of(target_codes: set[str]) -> tuple[int, int] | None:
        idxs = [i for i, c in enumerate(codes_ord) if c in target_codes]
        if not idxs:
            return None
        return min(idxs), max(idxs)

    latin_codes = {
        "MX", "GT", "HN", "SV", "NI", "CR", "PA", "CO", "VE", "EC", "PE",
        "BO", "PY", "CL", "AR", "UY", "DO", "ES",
    }
    west_codes = {
        "US", "CA", "GB", "IE", "AU", "NZ", "NL", "BE", "LU", "CH", "DE", "AT", "NO",
    }
    for block_codes, label_txt, box_col, side in [
        (latin_codes, "Hispanic Americas & Spain\n(mean 27.0%; up to 68.8%)", "#B45309", "right"),
        (west_codes, "Anglophone & N./W. Europe\n(mean 30.3%; up to 62.7%)", "#0369A1", "left"),
    ]:
        sp = _span_of(block_codes)
        if sp is not None:
            lo, hi = sp
            rect = patches.Rectangle(
                (lo - 0.5, lo - 0.5),
                hi - lo + 1,
                hi - lo + 1,
                linewidth=1.6,
                edgecolor=box_col,
                facecolor="none",
                linestyle="--",
            )
            ax_heat.add_patch(rect)
            if side == "right":
                ax_heat.text(
                    hi + 1.4,
                    (lo + hi) / 2,
                    label_txt,
                    color=box_col,
                    fontsize=8.6,
                    fontweight="bold",
                    va="center",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=box_col, lw=0.9, alpha=0.92),
                )
            else:
                ax_heat.text(
                    lo - 1.4,
                    (lo + hi) / 2,
                    label_txt,
                    color=box_col,
                    fontsize=8.6,
                    fontweight="bold",
                    va="center",
                    ha="right",
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=box_col, lw=0.9, alpha=0.92),
                )

    ax_heat.set_xlabel("72 National Spotify Markets (optimal-leaf hierarchical clustering order)", fontsize=10)
    ax_heat.set_ylabel("72 National Spotify Markets", fontsize=10)

    # 3. Aligned right-hand horizontal bar strip: 1-Country Domestic Track Share (%)
    bar_cols = [VERMILION if v >= 80 else (ORANGE if v >= 40 else "#94A3B8") for v in local1_ord]
    ax_bar.barh(ticks, local1_ord, height=0.8, color=bar_cols)
    ax_bar.set_xlim(0, 142)
    ax_bar.set_xticks([0, 50, 100])
    ax_bar.set_xlabel("1-Country Domestic (%)", fontsize=8.6)
    ax_bar.tick_params(axis="y", left=False, labelleft=False)
    ax_bar.tick_params(axis="x", labelsize=8)
    ax_bar.spines[["top", "right"]].set_visible(False)
    ax_bar.grid(axis="x", alpha=0.25, ls=":")

    # Directly annotate key local-island bars on their exact row without covering neighbors
    for iso_lbl in ("NG", "JP", "TR"):
        if iso_lbl in codes_ord:
            r_pos = codes_ord.index(iso_lbl)
            val = local1_ord[r_pos]
            ax_bar.text(
                val + 1.8,
                r_pos,
                f"{iso_lbl} {val:.1f}%",
                color=VERMILION,
                fontsize=7.3,
                fontweight="bold",
                va="center",
                ha="left",
            )

    # 4. Colourbar
    cb = fig.colorbar(im, cax=ax_cbar)
    cb.set_label("Weekly Top-50 Pairwise Jaccard Similarity (%)", fontsize=9.5)
    cb.ax.tick_params(labelsize=8.5)

    fig.suptitle(
        "Global music splits into regional linguistic blocs and fierce local islands (mean pair overlap: 6.4%)",
        x=0.04,
        ha="left",
        fontsize=13.2,
        fontweight="bold",
        y=0.968,
    )
    fig.text(
        0.04,
        0.944,
        "Average-linkage hierarchical clustering across 2,556 country pairs over 87 weekly snapshots (312,679 country-week-track observations). "
        "Right panel shows single-country domestic track share (%).",
        fontsize=9.3,
        color="#334155",
    )
    fig.text(
        0.04,
        0.014,
        f"{SP_SOURCE} Diagonal shaded grey. Vermilion labels highlight major local islands (TR 97.4%, NG 95.3%, JP 81.3%).",
        fontsize=8.0,
        color="dimgrey",
    )
    fig.subplots_adjust(left=0.055, right=0.955, top=0.92, bottom=0.072)
    fig.savefig(OUT / "fig6_advanced_taste_clustermap.png", dpi=180)
    plt.close(fig)


def main() -> None:
    songs = load_billboard_songs()
    fig1_lifespan_trend(songs)
    fig2_lifespan_distribution(songs)
    fig3_polarization_album_bombs(songs)
    print(f"[Q1] {len(songs):,} non-censored Billboard songs -> fig1, fig2, fig3 written.")

    cdf, jacc, countries = compute_q2_similarity()
    fig4_global_reach_longevity()
    fig5_interactive_global_map(cdf)
    fig6_advanced_taste_clustermap(cdf, jacc, countries)
    print(
        f"[Q2/Q3] {len(countries)} markets -> fig4, fig5_interactive_global_map.html, "
        f"fig6_advanced_taste_clustermap.png written to {OUT}"
    )


if __name__ == "__main__":
    main()

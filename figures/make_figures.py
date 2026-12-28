#!/usr/bin/env python3
r"""Generate the eight publication-grade ApJS figures for the Gaia DR4 chromaticity paper.

Outputs (vector PDF + 300 dpi PNG) in OUT_DIR (defaults to the directory
containing this script; override via the OUT_DIR environment variable):
  1. fig1_timeseries.{pdf,png}          (\label{fig:timeseries})
  2. fig_intragranule_sawtooth.{pdf,png}(\label{fig:intragranule})
  3. fig_sky_distribution.{pdf,png}     (\label{fig:sky_distribution})
  4. fig2_blind_holdouts.{pdf,png}      (\label{fig:blind_holdouts})
  5. fig3_colour_domain.{pdf,png}       (\label{fig:colour_domain})
  6. fig4_selection.{pdf,png}           (\label{fig:selection})
  7. fig5_case_studies.{pdf,png}        (\label{fig:cases})
  8. fig6_orbit_scaling.{pdf,png}       (\label{fig:orbit_scaling})

Every plotted value traces deterministically to verified all-sky release
artifacts and template-independent observational summaries, requiring only
Python stdlib, NumPy, and Matplotlib.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
from pathlib import Path

os.environ.setdefault("SOURCE_DATE_EPOCH", "0")

import matplotlib

matplotlib.use("Agg")

import matplotlib.image as mpimg
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

# ---------------------------------------------------------------------------
# Paths (strictly self-contained inside the release tree; outputs in OUT_DIR)
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = Path(os.environ.get("OUT_DIR", str(SCRIPT_DIR))).resolve()
FIG_DATA = SCRIPT_DIR / "data"
RELEASE_DIR = SCRIPT_DIR.parent
PKG_DATA = RELEASE_DIR / "code" / "gaia_chromaticity" / "src" / "gaia_chromaticity" / "data"
TABLES_DIR = RELEASE_DIR / "tables"

OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Gaia OBMT <-> Julian year (TCB) conversion
# ---------------------------------------------------------------------------
OBMT_REF_REV = 1717.6256  # J2015.0 (TCB)
REV_PER_YR = 1461.0       # 4 rev/day * 365.25 days/yr


def obmt_to_yr(obmt: np.ndarray) -> np.ndarray:
    return 2015.0 + (np.asarray(obmt, dtype=float) - OBMT_REF_REV) / REV_PER_YR


def yr_to_obmt(yr: np.ndarray) -> np.ndarray:
    return OBMT_REF_REV + (np.asarray(yr, dtype=float) - 2015.0) * REV_PER_YR


# ---------------------------------------------------------------------------
# Okabe-Ito colorblind-safe palette & ApJS typography
# ---------------------------------------------------------------------------
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_MAG = "#CC79A7"
C_AMBER = "#E69F00"
C_SKY = "#56B4E9"
C_DARK = "#333333"
C_GREY = "#777777"
C_LGREY = "#BDBDBD"

# Distinct accents for overlays and paired bars
C_MD_TPL = "#8C2D04"   # deep rust dashed overlay for C_md_allsky_weighted_b3
C_BL_TPL = "#004C77"   # deep navy dashed overlay for C_bl_allsky_balanced (1.80)
C_BAR_NR = "#2B5C8F"   # raw -> new
C_BAR_NS = "#009E73"   # static -> new

# Double-column textwidth (~182 mm = 7.17 in)
W2 = 7.17
_MPL_VER = tuple(int(re.match(r"^\d+", p).group(0)) for p in matplotlib.__version__.split(".")[:2] if re.match(r"^\d+", p))
_BOXPLOT_HORIZ: dict[str, object] = {"orientation": "horizontal"} if _MPL_VER >= (3, 10) else {"vert": False}


def setup_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": True,
            "font.size": 8.0,
            "axes.labelsize": 8.5,
            "axes.titlesize": 8.5,
            "axes.linewidth": 0.65,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.minor.width": 0.45,
            "ytick.minor.width": 0.45,
            "xtick.major.size": 3.4,
            "ytick.major.size": 3.4,
            "xtick.minor.size": 1.8,
            "ytick.minor.size": 1.8,
            "legend.fontsize": 6.5,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "legend.fancybox": False,
            "legend.borderpad": 0.32,
            "legend.handletextpad": 0.42,
            "legend.labelspacing": 0.26,
            "grid.color": "#CCCCCC",
            "grid.linestyle": "-",
            "grid.linewidth": 0.45,
            "grid.alpha": 0.34,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _is_finite_str(val: str | None) -> bool:
    if val is None:
        return False
    s = val.strip()
    if not s:
        return False
    try:
        return math.isfinite(float(s))
    except ValueError:
        return False


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(
        pdf_path,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.04,
        metadata={"Creator": "make_figures.py", "CreationDate": None},
    )
    fig.savefig(
        png_path,
        format="png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.04,
        metadata={"Software": "make_figures.py"},
    )
    img = mpimg.imread(png_path)
    h, w = img.shape[:2]
    print(
        f"  [saved] {pdf_path.name} ({pdf_path.stat().st_size // 1024} KB), "
        f"{png_path.name} ({png_path.stat().st_size // 1024} KB, {w}x{h} px)"
    )
    plt.close(fig)


def add_panel_label(ax: plt.Axes, text: str, x: float = 0.015, y: float = 0.96) -> None:
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.0,
        fontweight="bold",
        color="#111111",
        zorder=25,
    )


def _parse_bin_range(label: str) -> tuple[float, float]:
    m = re.match(r"^\s*[\[\(]\s*([0-9.]+)\s*,\s*([0-9.]+)\s*[\]\)]\s*$", label)
    if not m:
        raise ValueError(f"Cannot parse bin string: {label!r}")
    return float(m.group(1)), float(m.group(2))


# ---------------------------------------------------------------------------
# Figure 1: Granule-stacked time series + template overlays & G-bin profile
# ---------------------------------------------------------------------------
def make_fig1() -> None:
    print("Building Fig. 1 (fig1_timeseries)...")
    g32 = json.loads((FIG_DATA / "granule_32_summary.json").read_text(encoding="utf-8"))
    g = [r for r in g32 if r["id"] != "G01"]
    assert len(g) == 31

    af_vals = np.array([float(r["af"]) for r in g])
    af_rms = float(np.sqrt(np.mean(af_vals ** 2)))
    af_peak = float(np.max(np.abs(af_vals)))
    print(f"  G02..G32 count={len(g)}, AFGK RMS={af_rms:.3f} uas, peak={af_peak:.3f} uas")

    # Exact Fig. B.3 / Table 2 epochs from locked agis_intervals.csv
    ag_bl = _read_csv(PKG_DATA / "agis_intervals.csv")
    ag_rd = json.loads((PKG_DATA / "granule_boundaries_b3.json").read_text(encoding="utf-8"))["granules"]

    gmap = {r["id"]: r for r in ag_bl}
    t_g02_g03 = float(gmap["G02"]["obmt_stop"])      # 1696.000
    g05_beg = float(gmap["G05"]["obmt_start"])        # 2195.218
    g05_end = float(gmap["G05"]["obmt_stop"])         # 2322.300
    dec_beg = float(gmap["G05"]["obmt_stop"])         # 2322.300
    dec_end = float(gmap["G06"]["obmt_start"])       # 2401.559
    t_refocus = float(gmap["G25"]["obmt_stop"])       # 7447.699
    weam_beg = float(gmap["G29"]["obmt_stop"])        # 8345.813
    weam_end = float(gmap["G30"]["obmt_start"])       # 8361.010

    # Frozen template Delta a(tau=0) curves across G02..G32
    md_npz = np.load(PKG_DATA / "C_md_allsky_weighted_b3.npz")
    bl_npz = np.load(PKG_DATA / "C_bl_allsky_balanced.npz")
    c_md = md_npz["coefficients"][1:]  # (31, 2, 3), mas, nu_ref=1.31
    c_bl = bl_npz["coef"][1:]          # (31, 2, 3), mas, nu_ref=1.80
    x_md_mid = 0.5 * (
        np.array([float(r["obmt_beg"]) for r in ag_rd[1:]])
        + np.array([float(r["obmt_end"]) for r in ag_rd[1:]])
    )
    x_bl_mid = 0.5 * (
        np.array([float(r["obmt_start"]) for r in ag_bl[1:]])
        + np.array([float(r["obmt_stop"]) for r in ag_bl[1:]])
    )

    da_md_131 = (c_md[:, 1, 0] - c_md[:, 0, 0]) * 1000.0
    da_bl_180 = (c_bl[:, 1, 0] - c_bl[:, 0, 0]) * 1000.0
    da_bl_185 = ((c_bl[:, 1, 0] + 0.05 * c_bl[:, 1, 2]) - (c_bl[:, 0, 0] + 0.05 * c_bl[:, 0, 2])) * 1000.0

    # Panel (b) pure observational G-bin profiles
    bgs = json.loads((FIG_DATA / "bright_gate_summary.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(W2, 5.15), gridspec_kw={"height_ratios": [1.30, 1.0], "hspace": 0.34}
    )

    # --- Panel (a) ---
    ax1.axhline(0.0, color=C_GREY, lw=0.65, ls="-", zorder=1)

    # Shaded bands & exact Fig. B.3 / Table 2 event guides (3 milestones from Section 2.1)
    ax1.axvspan(g05_beg, g05_end, color=C_SKY, alpha=0.18, lw=0, zorder=0)
    ax1.axvspan(dec_beg, dec_end, color="#888888", alpha=0.28, lw=0, zorder=0)
    ax1.axvspan(weam_beg, weam_end, color="#555555", alpha=0.45, lw=0, zorder=0)
    ax1.axvline(t_refocus, color="#555555", ls="--", lw=0.72, zorder=2)
    ax1.axvline(0.5 * (weam_beg + weam_end), color="#555555", ls=":", lw=0.65, zorder=2)

    x = np.array([float(r["obmt_mid"]) for r in g])
    series_a = [
        ("md", "md_e", C_VERM, "o", 3.1, 1.05, r"Obs. M dwarfs ($\nu_{\mathrm{eff}}<1.335$)", 5),
        ("bl", "bl_e", C_BLUE, "s", 2.9, 1.05, r"Obs. blue stars ($\nu_{\mathrm{eff}}\geq 1.72$)", 5),
        ("rg", "rg_e", C_AMBER, "D", 2.5, 0.85, r"Obs. red giants", 4),
        ("af", "af_e", C_DARK, "o", 1.9, 0.82, r"Obs. core AFGK", 6),
    ]
    for col, ecol, colr, mk, ms, lw, lbl, zo in series_a:
        y_vals = np.array([float(r[col]) for r in g])
        e_vals = np.array([float(r[ecol]) for r in g])
        ax1.errorbar(
            x, y_vals, yerr=e_vals, fmt=f"-{mk}", color=colr, ms=ms, lw=lw,
            elinewidth=0.72, capsize=1.2, capthick=0.62, label=lbl, zorder=zo,
        )

    # Frozen template overlays (thin dashed)
    ax1.plot(x_md_mid, da_md_131, color=C_MD_TPL, ls="--", lw=1.15, alpha=0.92,
             label=r"Template $C_{\mathrm{md}}$ ($\nu_{\mathrm{eff}}=1.31$)", zorder=7)
    ax1.plot(x_bl_mid, da_bl_180, color=C_BL_TPL, ls="--", lw=1.10, alpha=0.92,
             label=r"Template $C_{\mathrm{bl}}$ ($\nu_{\mathrm{eff}}=1.80$)", zorder=7)
    ax1.plot(x_bl_mid, da_bl_185, color=C_GREEN, ls="-.", lw=1.05, alpha=0.92,
             label=r"Template $C_{\mathrm{bl}}$ ($\nu_{\mathrm{eff}}=1.85$)", zorder=7)

    ax1.set_xlim(1350, 9220)
    ax1.set_ylim(-258, 268)
    ax1.set_xlabel(r"OBMT [rev]")
    ax1.set_ylabel(r"$\Delta a = \langle r\rangle_{\mathrm{FoV2}} - \langle r\rangle_{\mathrm{FoV1}}$ [$\mu\mathrm{as}$]")
    ax1.xaxis.set_minor_locator(mticker.MultipleLocator(250))
    ax1.yaxis.set_major_locator(mticker.MultipleLocator(100))
    ax1.yaxis.set_minor_locator(mticker.MultipleLocator(25))

    # Top Julian year axis
    ax1.tick_params(axis="x", top=False)
    ax1_top = ax1.secondary_xaxis("top", functions=(obmt_to_yr, yr_to_obmt))
    ax1_top.set_xlabel("Julian year (TCB)", labelpad=4.5)
    ax1_top.set_xticks([2015, 2016, 2017, 2018, 2019, 2020])
    ax1_top.set_xticklabels(["2015", "2016", "2017", "2018", "2019", "2020"])
    ax1_top.xaxis.set_minor_locator(mticker.MultipleLocator(0.25))
    ax1_top.tick_params(direction="in", which="both")

    # Event labels carefully placed with zero collision
    ax1.text(0.5 * (g05_beg + g05_end), -247, "G05", ha="center", va="bottom",
             fontsize=6.2, color=C_BLUE, fontweight="bold")
    ax1.text(2445, 254, "Decontam #5", ha="left", va="top",
             fontsize=6.1, color="#333333")
    ax1.text(t_refocus - 55, 254, "Refocus", ha="right", va="top",
             fontsize=6.1, color="#333333")
    ax1.text(8398, 254, "WEAM", ha="left", va="top",
             fontsize=6.1, color="#333333")

    ax1.legend(
        loc="upper center", bbox_to_anchor=(0.470, 0.985), ncol=2,
        columnspacing=0.75, handlelength=1.45, fontsize=5.85, borderpad=0.26,
    )
    add_panel_label(ax1, "(a)", x=0.010, y=0.96)

    # --- Panel (b) ---
    ax2.axhline(0.0, color=C_GREY, lw=0.65, ls="-", zorder=1)

    ax2.axvspan(6.8, 12.0, color="#EEEEEE", alpha=0.55, lw=0, zorder=0)
    ax2.axvspan(12.0, 13.0, color="#FFF3D6", alpha=0.45, lw=0, zorder=0)
    ax2.axvspan(13.0, 16.0, color="#E8F4FA", alpha=0.40, lw=0, zorder=0)
    ax2.axvline(12.0, color="#444444", ls="--", lw=0.80, zorder=2)
    ax2.axvline(13.0, color="#444444", ls="--", lw=0.80, zorder=2)

    pop_cfg = [
        ("M_dwarf", C_VERM, "o", 3.9, "M dwarfs"),
        ("Blue_OB", C_BLUE, "s", 3.7, "Field blue/OB stars"),
        ("Red_giant", C_AMBER, "D", 3.3, "Red giants"),
        ("AFGK", C_DARK, "^", 3.1, "AFGK"),
    ]
    for jkey, colr, mk, ms, base_lbl in pop_cfg:
        rows = bgs[jkey]
        n_tot = sum(int(r["n"]) for r in rows)
        gm = np.array([float(r["g_med"]) for r in rows])
        da = np.array([float(r["da"]) for r in rows])
        se = np.array([float(r["se"]) for r in rows])
        spans = np.array([_parse_bin_range(r["bin"]) for r in rows])
        ax2.errorbar(
            gm, da, xerr=[gm - spans[:, 0], spans[:, 1] - gm], fmt="none", ecolor=colr,
            elinewidth=0.75, alpha=0.45, capsize=1.5, capthick=0.58, zorder=3,
        )
        ax2.errorbar(
            gm, da, yerr=se, fmt=f"-{mk}", color=colr, ms=ms, lw=1.08,
            elinewidth=1.0, capsize=1.9, capthick=0.75,
            label=f"{base_lbl} ($N={n_tot}$)", zorder=5,
        )

    ax2.set_xlim(6.8, 16.0)
    ax2.set_ylim(-190, 114)
    ax2.set_xlabel(r"$G$ [mag]")
    ax2.set_ylabel(r"Late-mission $\Delta a$ [$\mu\mathrm{as}$]")
    ax2.xaxis.set_major_locator(mticker.MultipleLocator(1.0))
    ax2.xaxis.set_minor_locator(mticker.MultipleLocator(0.5))
    ax2.yaxis.set_minor_locator(mticker.MultipleLocator(25))

    ax2.text(9.4, 102, "WC0 (gated)", ha="center", va="top", fontsize=6.8, fontweight="bold", color="#444444")
    ax2.text(12.5, 104, "WC0\nungated", ha="center", va="top", fontsize=6.3, fontweight="bold", color="#664400", linespacing=1.0)
    ax2.text(14.5, 102, "WC1", ha="center", va="top", fontsize=6.9, fontweight="bold", color="#00446B")

    ax2.text(11.92, 68, "AF gating\n($G=12$)", ha="right", va="top", fontsize=6.1, color="#444444", linespacing=1.02)
    ax2.text(13.08, -72, "WC0/WC1\n($G=13$)", ha="left", va="center", fontsize=6.1, color="#444444", linespacing=1.02)

    ax2.legend(loc="lower left", ncol=2, fontsize=6.3, columnspacing=0.85, handlelength=1.55)
    add_panel_label(ax2, "(b)", x=0.010, y=0.96)

    save_fig(fig, "fig1_timeseries")


# ---------------------------------------------------------------------------
# Figure 2: Early-mission (G02-G06) intra-granule sawtooth ramps & reset
# ---------------------------------------------------------------------------
def make_fig_sawtooth() -> None:
    print("Building Fig. 2 (fig_intragranule_sawtooth)...")
    data = json.loads((FIG_DATA / "g02_g06_zoom_data.json").read_text(encoding="utf-8"))

    grans = data["granules"]
    md_sub = data["md_subbins"]
    af_sub = data["af_subbins"]
    md_gm = data["md_granule_means"]
    tpl = data["frozen_md_template"]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(W2, 4.15), sharex=True,
        gridspec_kw={"height_ratios": [1.35, 1.0], "hspace": 0.08},
    )

    c_flat = "#555555"
    c_g04 = "#FFF2CC"
    c_dec = "#DCE3EA"

    for ax in (ax1, ax2):
        ax.axhline(0.0, color=C_GREY, lw=0.65, ls="-", zorder=1)
        ax.axvspan(1944.452, 2195.218, color=c_g04, alpha=0.55, lw=0, zorder=0)
        ax.axvspan(2322.300, 2401.559, color=c_dec, alpha=0.85, lw=0, zorder=0)
        for b in (1696.000, 1944.452, 2195.218):
            ax.axvline(b, color="#555555", lw=0.75, ls="--", alpha=0.80, zorder=2)
        for b in (2322.300, 2401.559):
            ax.axvline(b, color="#666666", lw=0.60, ls=":", alpha=0.85, zorder=2)

    # --- Panel (a): Differential FoV2 - FoV1 (Delta a) ---
    for i, gm in enumerate(md_gm):
        lo, hi, val = gm["lo"], gm["hi"], gm["da"]
        mid = 0.5 * (lo + hi)
        ax1.plot(
            [lo + 6, hi - 6], [val, val],
            color=c_flat, lw=1.25, ls="--", alpha=0.85, zorder=3,
            label=r"Granule mean ($m=0$)" if i == 0 else None,
        )
        ax1.scatter([mid], [val], s=26, facecolors="white", edgecolors=c_flat, linewidths=1.1, zorder=4)

    for i, t in enumerate(tpl):
        lo, hi = t["lo"], t["hi"]
        da_l = (t["c0_f2"] - t["ct_f2"]) - (t["c0_f1"] - t["ct_f1"])
        da_r = (t["c0_f2"] + t["ct_f2"]) - (t["c0_f1"] + t["ct_f1"])
        ax1.plot(
            [lo, hi], [da_l, da_r],
            color=C_MD_TPL, lw=1.75, ls="-", zorder=5,
            label=r"M-dwarf template ($m=1$)" if i == 0 else None,
        )

    ax1.errorbar(
        [s["obmt_mean"] for s in af_sub],
        [s["da"] for s in af_sub],
        yerr=[s["e_da"] for s in af_sub],
        fmt="s", ms=2.4, color=C_DARK, ecolor=C_DARK, elinewidth=0.65, capsize=1.4, alpha=0.70, zorder=4,
        label="Obs. core AFGK",
    )

    for idx_g, g in enumerate(grans):
        pts = [s for s in md_sub if s["id"] == g["id"]]
        ax1.errorbar(
            [s["obmt_mean"] for s in pts],
            [s["da"] for s in pts],
            yerr=[s["e_da"] for s in pts],
            fmt="o-", ms=3.8, lw=0.95, color=C_VERM, ecolor=C_VERM,
            markeredgecolor="white", markeredgewidth=0.40,
            elinewidth=0.85, capsize=1.6, zorder=6,
            label="Obs. M dwarfs" if idx_g == 0 else None,
        )

    gran_labels = [
        ("G02", 1570.1, "~63 d"),
        ("G03", 1820.2, "~62 d"),
        ("G04", 2069.8, "~63 d"),
        ("G05", 2258.8, "~32 d"),
        ("G06", 2488.1, "~43 d"),
    ]
    for gid, gx, dur in gran_labels:
        col = C_MD_TPL if gid == "G04" else "#333333"
        ax1.text(
            gx, 224, f"{gid} ({dur})",
            ha="center", va="top", fontsize=6.4, fontweight="bold", color=col,
            zorder=7,
        )

    ax1.text(
        2362.0, 96, "Decontam #5",
        ha="center", va="center", rotation=90, fontsize=6.2, fontweight="bold", color="#333333",
        zorder=7,
    )

    ax1.set_ylim(-258, 240)
    ax1.yaxis.set_major_locator(mticker.MultipleLocator(100))
    ax1.yaxis.set_minor_locator(mticker.MultipleLocator(50))
    ax1.set_ylabel(r"$\Delta a = \langle r \rangle_{\mathrm{FoV2}} - \langle r \rangle_{\mathrm{FoV1}}$ [$\mu\mathrm{as}$]")
    ax1.text(0.012, 0.94, "(a)", transform=ax1.transAxes, fontsize=9.0, fontweight="bold", va="top", color="#111111")

    ax_top = ax1.secondary_xaxis("top", functions=(obmt_to_yr, yr_to_obmt))
    month_ticks_yr = [2014 + 10 / 12, 2015.0, 2015 + 2 / 12, 2015 + 4 / 12, 2015 + 6 / 12]
    ax_top.set_xticks(month_ticks_yr)
    ax_top.set_xticklabels(["2014-11", "2015-01", "2015-03", "2015-05", "2015-07"], fontsize=7.0)
    ax_top.set_xlabel("Calendar date (TCB)", fontsize=8.0, labelpad=4.0)
    ax1.tick_params(axis="x", top=False)

    ax1.legend(
        loc="lower left", frameon=True, facecolor="white", edgecolor="#CCCCCC",
        framealpha=0.95, fontsize=6.0, ncol=2, columnspacing=0.80, handlelength=1.60, borderpad=0.26,
    )

    # --- Panel (b): Individual FoV1 (PFoV) vs FoV2 (FFoV) ---
    for i, t in enumerate(tpl):
        lo, hi = t["lo"], t["hi"]
        ax2.plot(
            [lo, hi], [t["c0_f1"] - t["ct_f1"], t["c0_f1"] + t["ct_f1"]],
            color=C_BLUE, lw=1.35, ls="--", alpha=0.88, zorder=4,
            label="Template FoV1" if i == 0 else None,
        )
        ax2.plot(
            [lo, hi], [t["c0_f2"] - t["ct_f2"], t["c0_f2"] + t["ct_f2"]],
            color=C_VERM, lw=1.35, ls="--", alpha=0.88, zorder=4,
            label="Template FoV2" if i == 0 else None,
        )

    for idx_g, g in enumerate(grans):
        pts = [s for s in md_sub if s["id"] == g["id"]]
        xs = [s["obmt_mean"] for s in pts]
        ax2.errorbar(
            xs, [s["f1"] for s in pts], yerr=[s["e1"] for s in pts],
            fmt="o-", ms=3.3, lw=0.85, color=C_BLUE, ecolor=C_BLUE,
            markeredgecolor="white", markeredgewidth=0.35, elinewidth=0.75, capsize=1.4, zorder=5,
            label="Obs. M dwarfs FoV1 (PFoV)" if idx_g == 0 else None,
        )
        ax2.errorbar(
            xs, [s["f2"] for s in pts], yerr=[s["e2"] for s in pts],
            fmt="D-", ms=3.1, lw=0.85, color=C_VERM, ecolor=C_VERM,
            markeredgecolor="white", markeredgewidth=0.35, elinewidth=0.75, capsize=1.4, zorder=5,
            label="Obs. M dwarfs FoV2 (FFoV)" if idx_g == 0 else None,
        )

    ax2.set_ylim(-158, 128)
    ax2.set_xlim(1432, 2592)
    ax2.yaxis.set_major_locator(mticker.MultipleLocator(50))
    ax2.yaxis.set_minor_locator(mticker.MultipleLocator(25))
    ax2.xaxis.set_major_locator(mticker.MultipleLocator(200))
    ax2.xaxis.set_minor_locator(mticker.MultipleLocator(50))
    ax2.set_ylabel(r"Single-FoV $\langle r \rangle_{\mathrm{FoV}}$ [$\mu\mathrm{as}$]")
    ax2.set_xlabel(r"OBMT [rev]")
    ax2.text(0.012, 0.92, "(b)", transform=ax2.transAxes, fontsize=9.0, fontweight="bold", va="top", color="#111111")
    ax2.legend(
        loc="lower left", frameon=True, facecolor="white", edgecolor="#CCCCCC",
        framealpha=0.95, fontsize=6.0, ncol=2, columnspacing=0.80, handlelength=1.60, borderpad=0.26,
    )

    fig.subplots_adjust(left=0.095, right=0.985, top=0.885, bottom=0.115)
    save_fig(fig, "fig_intragranule_sawtooth")


# ---------------------------------------------------------------------------
# Pure-NumPy NESTED HEALPix + ICRS/Galactic helpers (for all-sky map)
# ---------------------------------------------------------------------------
_R_ICRS_TO_GAL = np.array(
    [
        [-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
        [+0.4941094278755837, -0.4448296299600112, +0.7469822444972189],
        [-0.8676661490190047, -0.1980763734312015, +0.4559837761750669],
    ],
    dtype=float,
)


def _nest2ang(nside: int, ipix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Gorski et al. (2005) NESTED HEALPix pixel center -> (theta, phi) [rad]."""
    ipix = np.asarray(ipix, dtype=np.int64)
    npface = nside * nside
    face_num = ipix // npface
    ipf = ipix % npface
    ix = np.zeros_like(ipf)
    iy = np.zeros_like(ipf)
    for bit in range(16):
        ix |= ((ipf >> (2 * bit)) & 1) << bit
        iy |= ((ipf >> (2 * bit + 1)) & 1) << bit
    jrll = np.array([2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4], dtype=np.int64)
    jpll = np.array([1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7], dtype=np.int64)
    jrt = ix + iy
    jpt = ix - iy
    jr = jrll[face_num] * nside - jrt - 1
    nl4 = 4 * nside
    nl2 = 2 * nside
    z = np.empty_like(ipix, dtype=np.float64)
    kshift = np.zeros_like(ipix, dtype=np.int64)
    nr = np.empty_like(ipix, dtype=np.int64)
    m_n = jr < nside
    nr[m_n] = jr[m_n]
    z[m_n] = 1.0 - (nr[m_n] * nr[m_n]) / (3.0 * npface)
    m_s = jr > 3 * nside
    nr[m_s] = nl4 - jr[m_s]
    z[m_s] = (nr[m_s] * nr[m_s]) / (3.0 * npface) - 1.0
    m_eq = (~m_n) & (~m_s)
    nr[m_eq] = nside
    z[m_eq] = (nl2 - jr[m_eq]) * 2.0 / (3.0 * nside)
    kshift[m_eq] = (jr[m_eq] - nside) & 1
    jp = (jpll[face_num] * nr + jpt + 1 + kshift) // 2
    jp = np.where(jp > nl4, jp - nl4, jp)
    jp = np.where(jp < 1, jp + nl4, jp)
    phi = (jp - 0.5 * (kshift + 1)) * (0.5 * np.pi / nr)
    theta = np.arccos(np.clip(z, -1.0, 1.0))
    return theta, phi


def _source_id_to_galactic(source_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hp12 = np.asarray(source_ids, dtype=np.int64) >> 35
    theta, phi = _nest2ang(4096, hp12)
    sin_t = np.sin(theta)
    xyz = np.vstack([sin_t * np.cos(phi), sin_t * np.sin(phi), np.cos(theta)])
    gxyz = _R_ICRS_TO_GAL @ xyz
    gl = np.degrees(np.arctan2(gxyz[1], gxyz[0])) % 360.0
    gb = np.degrees(np.arcsin(np.clip(gxyz[2], -1.0, 1.0)))
    return gl, gb


def _gal_to_mollweide(l_deg: np.ndarray, b_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Astronomical Galactic Mollweide: l=0 at center, l increasing to the left."""
    lon = -np.radians(((np.asarray(l_deg, dtype=float) + 180.0) % 360.0) - 180.0)
    lat = np.radians(np.asarray(b_deg, dtype=float))
    return lon, lat


# ---------------------------------------------------------------------------
# Figure 3: All-sky Galactic Mollweide distribution of Red and Blue sets
# ---------------------------------------------------------------------------
def make_fig_sky_distribution() -> None:
    print("Building Fig. 3 (fig_sky_distribution)...")
    red_rows = _read_csv(TABLES_DIR / "red_pool_4487_manifest.csv")
    blue_rows = _read_csv(TABLES_DIR / "blue_pool_3064_manifest.csv")
    r127_rows = _read_csv(TABLES_DIR / "red_127_blind_results.csv")
    b31_rows = _read_csv(TABLES_DIR / "blue_31_holdout_results.csv")
    b105_rows = _read_csv(TABLES_DIR / "blue_105_binaries_posthoc.csv")
    b91_rows = [r for r in b105_rows if r["in_default_domain"] == "True"]

    r127_l, r127_b = _source_id_to_galactic(
        np.array([int(r["source_id"]) for r in r127_rows], dtype=np.int64)
    )
    b31_l = np.array([float(r["gal_l"]) for r in b31_rows])
    b31_b = np.array([float(r["gal_b"]) for r in b31_rows])
    b91_l = np.array([float(r["gal_l"]) for r in b91_rows])
    b91_b = np.array([float(r["gal_b"]) for r in b91_rows])

    red_train = [r for r in red_rows if int(r["in_frozen_3448"]) == 1]
    red_train_l2 = {int(r["healpix_l2"]) for r in red_train}
    assert len(red_train_l2) == 147, f"Expected 147 Red training L2 cells, got {len(red_train_l2)}"

    fig = plt.figure(figsize=(W2, 2.40))
    gs = fig.add_gridspec(1, 2, wspace=0.14, left=0.045, right=0.985, top=0.905, bottom=0.165)
    ax1 = fig.add_subplot(gs[0, 0], projection="mollweide")
    ax2 = fig.add_subplot(gs[0, 1], projection="mollweide")

    import matplotlib.patheffects as pe

    def style_mollweide(ax: plt.Axes) -> None:
        ax.set_facecolor("#FAFAFA")
        ax.grid(True, color="#CCCCCC", lw=0.45, ls=":", zorder=1)
        ax.set_xticks(np.radians([-120, -60, 0, 60, 120]))
        ax.set_xticklabels([r"$120^\circ$", r"$60^\circ$", r"$0^\circ$", r"$300^\circ$", r"$240^\circ$"],
                           fontsize=6.4, color="#222222")
        for lbl in ax.get_xticklabels():
            lbl.set_path_effects([pe.withStroke(linewidth=2.0, foreground="white", alpha=0.88)])
            lbl.set_zorder(10)
        ax.xaxis.set_zorder(10)
        ax.set_yticks(np.radians([-60, -30, 0, 30, 60]))
        ax.set_yticklabels([r"$-60^\circ$", r"$-30^\circ$", r"$0^\circ$", r"$+30^\circ$", r"$+60^\circ$"],
                           fontsize=6.3, color="#444444")
        ax.axhline(0.0, color="#888888", lw=0.55, ls="--", alpha=0.55, zorder=2)

    # --- Panel (a): Red M dwarfs ---
    style_mollweide(ax1)
    x_rt, y_rt = _gal_to_mollweide(
        np.array([float(r["gal_l"]) for r in red_train]),
        np.array([float(r["gal_b"]) for r in red_train]),
    )
    x_r127, y_r127 = _gal_to_mollweide(r127_l, r127_b)

    ax1.scatter(x_rt, y_rt, s=2.8, c=C_VERM, alpha=0.68, lw=0, zorder=4, rasterized=True)
    ax1.scatter(x_r127, y_r127, s=20, marker="*", c=C_BLUE, edgecolors="white", lw=0.28, zorder=6)

    ax1.set_title(r"(a) M dwarfs (147 L2, 76.6% sky)", fontsize=8.2, pad=6.5)

    handles_a = [
        mlines.Line2D([], [], ls="none", marker="o", ms=3.5, color=C_VERM, alpha=0.88,
                      label="Train singles (3448)"),
        mlines.Line2D([], [], ls="none", marker="*", ms=5.8, mfc=C_BLUE, mec="white", mew=0.35,
                      label="Blind SB1s (127)"),
    ]
    ax1.legend(
        handles=handles_a, loc="upper center", bbox_to_anchor=(0.50, -0.055),
        ncol=2, fontsize=6.1, columnspacing=1.10, handletextpad=0.35, borderpad=0.28,
    )

    # --- Panel (b): Blue extreme-color stars ---
    style_mollweide(ax2)
    blue_train = [r for r in blue_rows if int(r["in_frozen_2805"]) == 1]
    x_bt, y_bt = _gal_to_mollweide(
        np.array([float(r["gal_l"]) for r in blue_train]),
        np.array([float(r["gal_b"]) for r in blue_train]),
    )
    x_b91, y_b91 = _gal_to_mollweide(b91_l, b91_b)
    x_b31, y_b31 = _gal_to_mollweide(b31_l, b31_b)

    ax2.scatter(x_bt, y_bt, s=2.8, c=C_BLUE, alpha=0.64, lw=0, zorder=4, rasterized=True)
    ax2.scatter(x_b91, y_b91, s=12.0, marker="o", c=C_AMBER, edgecolors="#333333", lw=0.32, zorder=5)
    ax2.scatter(x_b31, y_b31, s=16.0, marker="D", c=C_GREEN, edgecolors="white", lw=0.32, zorder=6)

    xlmc, ylmc = _gal_to_mollweide(280.5, -32.9)
    xsmc, ysmc = _gal_to_mollweide(302.8, -44.3)
    halo = dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.84)
    ax2.annotate(
        "LMC", xy=(xlmc, ylmc), xytext=(xlmc + 0.42, ylmc + 0.14),
        fontsize=5.8, color="#111111", fontweight="bold", ha="left", va="center",
        bbox=halo,
        arrowprops=dict(arrowstyle="-", lw=0.50, color="#333333", shrinkA=1, shrinkB=2.5),
        zorder=8,
    )
    ax2.annotate(
        "SMC", xy=(xsmc, ysmc), xytext=(xsmc - 0.14, ysmc - 0.28),
        fontsize=5.8, color="#111111", fontweight="bold", ha="center", va="top",
        bbox=halo,
        arrowprops=dict(arrowstyle="-", lw=0.50, color="#333333", shrinkA=1, shrinkB=2.5),
        zorder=8,
    )

    ax2.set_title(r"(b) Extreme-blue stars (154 L2, 80.2% sky)", fontsize=8.2, pad=6.5)

    handles_b = [
        mlines.Line2D([], [], ls="none", marker="o", ms=3.5, color=C_BLUE, alpha=0.88,
                      label="Train singles (2805)"),
        mlines.Line2D([], [], ls="none", marker="D", ms=4.2, mfc=C_GREEN, mec="white", mew=0.35,
                      label="Blind singles (31)"),
        mlines.Line2D([], [], ls="none", marker="o", ms=3.8, mfc=C_AMBER, mec="#333333", mew=0.35,
                      label="In-domain binaries (91)"),
    ]
    ax2.legend(
        handles=handles_b, loc="upper center", bbox_to_anchor=(0.49, -0.055),
        ncol=3, fontsize=5.85, columnspacing=0.55, handletextpad=0.25, borderpad=0.26,
    )

    save_fig(fig, "fig_sky_distribution")


# ---------------------------------------------------------------------------
# Figure 4: Blind holdout validations (127 M-dwarf SB1s & 31 extreme-blue singles)
# ---------------------------------------------------------------------------
def make_fig2() -> None:
    print("Building Fig. 4 (fig2_blind_holdouts)...")
    r127 = _read_csv(TABLES_DIR / "red_127_blind_results.csv")
    b31 = _read_csv(TABLES_DIR / "blue_31_holdout_results.csv")
    assert len(r127) == 127 and len(b31) == 31

    prim = [r for r in r127 if r["wc"] in ("WC0", "WC1")]
    prim_st = [r for r in prim if _is_finite_str(r["static_minus_new"])]
    gate_st = [r for r in r127 if r["wc"] == "GATE" and _is_finite_str(r["static_minus_new"])]

    assert len(prim_st) == 107 and sum(float(r["static_minus_new"]) > 0 for r in prim_st) == 100
    assert sum(float(r["raw_minus_new"]) > 0 for r in prim if _is_finite_str(r["raw_minus_new"])) == 105
    assert len(gate_st) == 19 and sum(float(r["static_minus_new"]) > 0 for r in gate_st) == 17

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(W2, 3.60), gridspec_kw={"width_ratios": [1.06, 1.06], "wspace": 0.25}
    )

    def shade_gain_quadrant(ax: plt.Axes) -> None:
        _, x1 = ax.get_xlim()
        _, y1 = ax.get_ylim()
        ax.add_patch(
            mpatches.Rectangle(
                (0.0, 0.0), x1, y1, facecolor=C_GREEN, alpha=0.045, edgecolor="none", zorder=0,
            )
        )

    # --- Panel (a): Red M-dwarf Blind Holdout (static -> new) ---
    ax1.set_xscale("symlog", linthresh=20.0, linscale=0.65)
    ax1.set_xlim(-1100, 2600)
    ax1.set_ylim(-42, 128)
    shade_gain_quadrant(ax1)
    ax1.axvline(0.0, color=C_GREY, ls="--", lw=0.75, zorder=1)
    ax1.axhline(0.0, color=C_GREY, ls="--", lw=0.75, zorder=1)

    red_groups = [
        ("WC1", C_VERM, "o", 24, "white", 0.35, 6, r"WC1 ($58/61$)"),
        ("WC0", C_BLUE, "s", 22, "white", 0.35, 5, r"WC0 ($42/46^*$)"),
        ("GATE", C_AMBER, "D", 25, "#222222", 0.50, 7, r"Gated $G<12$ ($17/19$)"),
    ]
    for wc_key, colr, mk, sz, ec, lw, zo, lbl in red_groups:
        sub = [r for r in r127 if r["wc"] == wc_key and _is_finite_str(r["static_minus_new"])]
        sub_x = np.array([float(r["static_minus_new"]) for r in sub])
        sub_y = np.array([(float(r["static_rms_mas"]) - float(r["new_rms_mas"])) * 1000.0 for r in sub])
        ax1.scatter(
            sub_x, sub_y, s=sz, c=colr, marker=mk,
            alpha=0.88, edgecolors=ec, linewidths=lw, label=lbl, zorder=zo,
        )

    med_x = float(np.median([float(r["static_minus_new"]) for r in prim_st]))
    med_y = float(np.median([(float(r["static_rms_mas"]) - float(r["new_rms_mas"])) * 1000.0 for r in prim_st]))
    ax1.scatter(
        [med_x], [med_y], s=85, color="#111111", marker="+",
        linewidths=1.65, zorder=10, label=r"WC0+WC1 median",
    )

    ax1.set_xticks([-1000, -100, -20, 0, 20, 100, 1000])
    ax1.set_xticklabels([r"$-10^3$", r"$-10^2$", r"$-20$", r"$0$", r"$20$", r"$10^2$", r"$10^3$"])
    ax1.yaxis.set_major_locator(mticker.MultipleLocator(20))
    ax1.yaxis.set_minor_locator(mticker.MultipleLocator(10))
    ax1.set_xlabel(r"Held-out $\Delta\chi^2$")
    ax1.set_ylabel(r"Held-out $\Delta\mathrm{RMS}$ [$\mu\mathrm{as}$]")
    ax1.set_title(r"(a) M-dwarf SB1s ($\mathrm{static}\rightarrow\mathrm{corrected}$)", fontsize=8.2, pad=5.5)

    leg_2a = [
        mlines.Line2D([], [], ls="none", marker="o", ms=4.3, mfc=C_VERM, mec="white", mew=0.35, label=r"WC1 ($58/61$)"),
        mlines.Line2D([], [], ls="none", marker="s", ms=4.1, mfc=C_BLUE, mec="white", mew=0.35, label=r"WC0 ($42/46^*$)"),
        mlines.Line2D([], [], ls="none", marker="D", ms=4.2, mfc=C_AMBER, mec="#222222", mew=0.50, label=r"Gated $G<12$ ($17/19$)"),
        mlines.Line2D([], [], ls="none", marker="+", ms=5.2, color="#111111", mew=1.35, label=r"WC0+WC1 median"),
    ]
    ax1.legend(
        handles=leg_2a, loc="lower right", bbox_to_anchor=(0.985, 0.02), fontsize=6.05,
        labelspacing=0.40, handletextpad=0.42, borderpad=0.34,
    )

    ax_in_r = inset_axes(
        ax1, width="31%", height="34%", loc="upper left",
        bbox_to_anchor=(0.142, 0.0, 0.848, 0.94), bbox_transform=ax1.transAxes, borderpad=0.30,
    )
    ax_in_r.set_facecolor("white")
    rms_data = [
        np.array([float(r["new_rms_mas"]) for r in prim if _is_finite_str(r["new_rms_mas"])]) * 1000.0,
        np.array([float(r["static_rms_mas"]) for r in prim if _is_finite_str(r["static_rms_mas"])]) * 1000.0,
        np.array([float(r["raw_rms_mas"]) for r in prim if _is_finite_str(r["raw_rms_mas"])]) * 1000.0,
    ]
    inset_cols = [C_GREEN, C_AMBER, C_GREY]
    inset_lbls = ["corrected", "static", "raw"]
    bp_r = ax_in_r.boxplot(
        rms_data, positions=[0, 1, 2], widths=0.52, patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#111111", lw=1.2),
        boxprops=dict(lw=0.65, color="#333333"),
        whiskerprops=dict(lw=0.65, color="#333333"),
        capprops=dict(lw=0.65, color="#333333"),
        **_BOXPLOT_HORIZ,
    )
    for patch, c in zip(bp_r["boxes"], inset_cols):
        patch.set_facecolor(c)
        patch.set_alpha(0.68)
    for yi, vals, c in zip([0, 1, 2], rms_data, inset_cols):
        vis = vals[vals <= 172.0]
        jit = np.linspace(-0.15, 0.15, len(vis))
        ax_in_r.scatter(vis, np.full_like(vis, yi) + jit, s=4.5, c=c, edgecolors="#222222",
                        linewidths=0.20, alpha=0.68, zorder=4)
    ax_in_r.set_yticks([0, 1, 2])
    ax_in_r.set_yticklabels(inset_lbls, fontsize=5.8)
    ax_in_r.set_xlim(28, 175)
    ax_in_r.set_xticks([50, 100, 150])
    ax_in_r.tick_params(axis="both", labelsize=5.7, length=2.2, pad=1.5)
    ax_in_r.set_xlabel(r"Held-out RMS [$\mu\mathrm{as}$]", fontsize=5.8, labelpad=1.4)
    ax_in_r.set_title(r"RMS: $76.5\rightarrow 69.9\rightarrow 55.4$", fontsize=5.55, pad=2.4)

    # --- Panel (b): Blue Single-Star Blind Holdout (static -> new) ---
    ax2.set_xlim(-12, 74)
    ax2.set_ylim(-8.0, 23.5)
    shade_gain_quadrant(ax2)
    ax2.axvline(0.0, color=C_GREY, ls="--", lw=0.75, zorder=1)
    ax2.axhline(0.0, color=C_GREY, ls="--", lw=0.75, zorder=1)

    b31_chi = np.array([float(r["new_vs_static_cv_dchi2_sum"]) for r in b31])
    b31_rms = np.array([float(r["new_vs_static_cv_drms_uas"]) for r in b31])
    med_ns_chi = float(np.median(b31_chi))
    med_ns_rms = float(np.median(b31_rms))

    ax2.scatter(
        b31_chi, b31_rms,
        s=28, c=C_BLUE, marker="o", alpha=0.88, edgecolors="white", linewidths=0.40,
        label=r"WC1 ($29/31$)", zorder=6,
    )
    ax2.scatter(
        [med_ns_chi], [med_ns_rms], s=85, color="#111111", marker="+",
        linewidths=1.65, zorder=10, label=r"Holdout median",
    )

    ax2.xaxis.set_major_locator(mticker.MultipleLocator(20))
    ax2.xaxis.set_minor_locator(mticker.MultipleLocator(10))
    ax2.yaxis.set_major_locator(mticker.MultipleLocator(5))
    ax2.yaxis.set_minor_locator(mticker.MultipleLocator(2.5))
    ax2.set_xlabel(r"Held-out $\Delta\chi^2$")
    ax2.set_ylabel(r"Held-out $\Delta\mathrm{RMS}$ [$\mu\mathrm{as}$]")
    ax2.set_title(r"(b) Extreme-blue singles ($\mathrm{static}\rightarrow\mathrm{corrected}$)", fontsize=8.2, pad=5.5)

    leg_2b = [
        mlines.Line2D([], [], ls="none", marker="o", ms=4.3, mfc=C_BLUE, mec="white", mew=0.40, label=r"WC1 ($29/31$)"),
        mlines.Line2D([], [], ls="none", marker="+", ms=5.2, color="#111111", mew=1.35, label=r"Holdout median"),
    ]
    ax2.legend(
        handles=leg_2b, loc="upper left", bbox_to_anchor=(0.02, 0.98), fontsize=6.05,
        labelspacing=0.40, handletextpad=0.42, borderpad=0.34,
    )

    ax_in = inset_axes(
        ax2, width="45%", height="34%", loc="lower right",
        bbox_to_anchor=(0.0, 0.11, 0.98, 0.89), bbox_transform=ax2.transAxes, borderpad=0.35,
    )
    ax_in.set_facecolor("white")
    gof_data = [
        np.array([float(r["new_full_gof"]) for r in b31]),
        np.array([float(r["static_full_gof"]) for r in b31]),
        np.array([float(r["raw_full_gof"]) for r in b31]),
    ]
    ax_in.axvline(4.0, color=C_VERM, ls="--", lw=0.75, zorder=1)
    bp = ax_in.boxplot(
        gof_data, positions=[0, 1, 2], widths=0.52, patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#111111", lw=1.2),
        boxprops=dict(lw=0.65, color="#333333"),
        whiskerprops=dict(lw=0.65, color="#333333"),
        capprops=dict(lw=0.65, color="#333333"),
        **_BOXPLOT_HORIZ,
    )
    for patch, c in zip(bp["boxes"], inset_cols):
        patch.set_facecolor(c)
        patch.set_alpha(0.68)
    for yi, vals, c in zip([0, 1, 2], gof_data, inset_cols):
        jit = np.linspace(-0.14, 0.14, len(vals))
        ax_in.scatter(vals, np.full_like(vals, yi) + jit, s=6.5, c=c, edgecolors="#222222",
                      linewidths=0.25, alpha=0.75, zorder=4)
    ax_in.set_yticks([0, 1, 2])
    ax_in.set_yticklabels(inset_lbls, fontsize=5.8)
    ax_in.set_xlim(-1.2, 11.4)
    ax_in.set_xticks([0, 4, 8])
    ax_in.tick_params(axis="both", labelsize=5.7, length=2.2, pad=1.5)
    ax_in.set_xlabel(r"Full-series $\mathrm{gof}$", fontsize=5.8, labelpad=1.4)
    ax_in.set_title(r"$\mathrm{gof}$: $3.33\rightarrow 2.29\rightarrow 1.66$", fontsize=5.65, pad=2.4)

    save_fig(fig, "fig2_blind_holdouts")


# ---------------------------------------------------------------------------
# Figure 5: Blue color domain & unit-amplitude transfer (91 in-domain binaries)
# ---------------------------------------------------------------------------
def make_fig3() -> None:
    print("Building Fig. 5 (fig3_colour_domain)...")
    tr = _read_csv(TABLES_DIR / "training_source_ids_2805.csv")
    b31 = _read_csv(TABLES_DIR / "blue_31_holdout_results.csv")
    b105 = _read_csv(TABLES_DIR / "blue_105_binaries_posthoc.csv")
    redder35 = _read_csv(FIG_DATA / "redder_sdb_35_photometry.csv")

    assert len(tr) == 2805 and len(b31) == 31 and len(b105) == 105 and len(redder35) == 35

    ind91 = [r for r in b105 if r["in_default_domain"] == "True"]
    core75 = [r for r in ind91 if r["nu_band"] == "core_1p79_1p85"]
    ub16 = [r for r in ind91 if r["nu_band"] == "ultrablue_1p85_1p89"]
    assert len(ind91) == 91 and len(core75) == 75 and len(ub16) == 16

    tr_nu = np.array([float(r["nu_eff_used_in_astrometry"]) for r in tr])
    tr_bprp = np.array([float(r["bp_rp_gs"]) for r in tr])
    r35_nu = np.array([float(r["nu"]) for r in redder35])
    r35_bprp = np.array([float(r["bp_rp"]) for r in redder35])
    b31_nu = np.array([float(r["nu_eff_used_in_astrometry"]) for r in b31])
    b31_bprp = np.array([float(r["bp_rp_gs"]) for r in b31])
    ind_nu = np.array([float(r["nu_eff_epoch_med"]) for r in ind91])
    ind_bprp = np.array([float(r["bp_rp"]) for r in ind91])
    ind_a = np.array([float(r["alpha_new_1p"]) for r in ind91])

    med_a91 = float(np.median(ind_a))
    gap_lo = float(np.max(r35_nu))
    print(f"  Fig 5: redder35 max nu={gap_lo:.4f}, alpha_new med(91)={med_a91:.3f}")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(W2, 3.05), gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.25}
    )

    # --- Panel (a): Blue color domain ---
    rect = mpatches.Rectangle(
        (1.79, -0.58), 0.10, 0.48,
        facecolor=C_SKY, alpha=0.16, edgecolor=C_BLUE,
        linestyle="--", linewidth=0.85, zorder=1,
    )
    ax1.add_patch(rect)
    ax1.axvline(1.79, color=C_BLUE, ls=":", lw=0.65, alpha=0.65, zorder=1)

    ax1.scatter(tr_nu, tr_bprp, s=5.0, c="#A8A8A8", alpha=0.28, edgecolors="none", rasterized=True, zorder=2)
    ax1.scatter(r35_nu, r35_bprp, s=22, c=C_AMBER, marker="v", alpha=0.92, edgecolors="#553300", linewidths=0.35, zorder=4)
    ax1.scatter(b31_nu, b31_bprp, s=22, c=C_GREEN, marker="D", alpha=0.92, edgecolors="white", linewidths=0.35, zorder=5)
    ax1.scatter(ind_nu, ind_bprp, s=22, c=C_BLUE, marker="o", alpha=0.88, edgecolors="white", linewidths=0.35, zorder=6)

    ax1.set_xlim(1.668, 1.902)
    ax1.set_ylim(-0.57, 0.45)
    ax1.xaxis.set_major_locator(mticker.MultipleLocator(0.05))
    ax1.xaxis.set_minor_locator(mticker.MultipleLocator(0.01))
    ax1.yaxis.set_minor_locator(mticker.MultipleLocator(0.1))
    ax1.set_xlabel(r"$\nu_{\mathrm{eff}}$ [$\mu\mathrm{m}^{-1}$]")
    ax1.set_ylabel(r"$G_{\mathrm{BP}} - G_{\mathrm{RP}}$ [mag]")
    ax1.set_title(r"(a) Blue color domain", fontsize=8.2, pad=5.5)

    ax1.text(1.840, -0.548, "Default domain", ha="center", va="bottom",
             fontsize=6.5, color=C_BLUE, fontweight="bold")

    leg_a = [
        mlines.Line2D([], [], ls="none", marker="o", ms=4.0, mfc="#AAAAAA", mec="none", alpha=0.95,
                      label=f"Train singles ({len(tr)})"),
        mlines.Line2D([], [], ls="none", marker="v", ms=4.4, mfc=C_AMBER, mec="#443300", mew=0.45,
                      label=f"Redder sdBs ({len(redder35)})"),
        mlines.Line2D([], [], ls="none", marker="D", ms=4.2, mfc=C_GREEN, mec="white", mew=0.35,
                      label=f"Blind singles ({len(b31)})"),
        mlines.Line2D([], [], ls="none", marker="o", ms=4.4, mfc=C_BLUE, mec="white", mew=0.35,
                      label=f"In-domain binaries ({len(ind91)})"),
    ]
    ax1.legend(
        handles=leg_a, loc="lower left", fontsize=6.0,
        labelspacing=0.36, handlelength=1.1, handletextpad=0.38, borderpad=0.34,
    )

    # --- Panel (b): Fitted free amplitude alpha_new (91 in-domain binaries) ---
    ax2.axvspan(1.79, 1.89, color=C_SKY, alpha=0.13, lw=0, zorder=0)
    ax2.axvline(1.79, color=C_BLUE, ls="--", lw=0.80, zorder=1)
    ax2.axvline(1.89, color=C_BLUE, ls="--", lw=0.80, zorder=1)
    ax2.axhline(0.0, color=C_GREY, ls="--", lw=0.70, zorder=1)
    ax2.axhline(1.0, color=C_DARK, ls=":", lw=0.90, zorder=1)

    ax2.scatter(ind_nu, ind_a, s=24, c=C_BLUE, marker="o", alpha=0.88, edgecolors="white", linewidths=0.35, zorder=5)
    ax2.hlines(med_a91, 1.792, 1.888, color="#111111", lw=1.45, ls="-", zorder=9)

    ax2.set_xlim(1.775, 1.896)
    ax2.set_ylim(-0.15, 2.75)
    ax2.xaxis.set_major_locator(mticker.MultipleLocator(0.02))
    ax2.xaxis.set_minor_locator(mticker.MultipleLocator(0.01))
    ax2.yaxis.set_major_locator(mticker.MultipleLocator(0.5))
    ax2.yaxis.set_minor_locator(mticker.MultipleLocator(0.25))
    ax2.set_xlabel(r"$\nu_{\mathrm{eff}}$ [$\mu\mathrm{m}^{-1}$]")
    ax2.set_ylabel(r"Fitted amplitude $\alpha$")
    ax2.set_title(r"(b) Fitted template amplitude", fontsize=8.2, pad=5.5)

    ax2.text(1.777, 1.04, r"$\alpha=1$", ha="left", va="bottom", fontsize=6.4, color=C_DARK)

    leg_b = [
        mlines.Line2D([], [], ls="none", marker="o", ms=4.4, mfc=C_BLUE, mec="white", mew=0.35,
                      label=f"In-domain binaries ({len(ind91)})"),
        mlines.Line2D([], [], ls="-", lw=1.45, color="#111111",
                      label=f"Median ({med_a91:.3f})"),
    ]
    ax2.legend(
        handles=leg_b, loc="upper right", bbox_to_anchor=(0.985, 0.985), fontsize=6.2,
        labelspacing=0.38, handlelength=1.35, handletextpad=0.40, borderpad=0.34,
    )

    save_fig(fig, "fig3_colour_domain")


# ---------------------------------------------------------------------------
# Figure 6: Official-mask M-dwarf (42) & extreme-blue (91) quality-cut transfers
# ---------------------------------------------------------------------------
def _plot_transfer_panel(
    ax: plt.Axes,
    raw_gof: np.ndarray,
    new_gof: np.ndarray,
    raw_dg: np.ndarray,
    new_dg: np.ndarray,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    major_step: float,
    title: str,
) -> tuple[int, int, int, int]:
    ax.add_patch(
        mpatches.Rectangle(
            (4.0, ylim[0]), xlim[1] - 4.0, 4.0 - ylim[0],
            fc=C_GREEN, alpha=0.06, lw=0, zorder=0,
        )
    )
    ax.axvline(4.0, color="#555555", ls="--", lw=0.75, zorder=1)
    ax.axhline(4.0, color="#555555", ls="--", lw=0.75, zorder=1)
    diag_hi = min(xlim[1], ylim[1])
    ax.plot([0.0, diag_hi], [0.0, diag_hi], color="#777777", ls=":", lw=0.80, zorder=1)

    m_enter = (~raw_dg) & new_dg
    m_keep = raw_dg & new_dg
    m_fail = (~raw_dg) & (~new_dg)
    m_exit = raw_dg & (~new_dg)

    for mask, colr, zo in [
        (m_keep, C_BLUE, 4),
        (m_enter, C_GREEN, 6),
        (m_fail, C_DARK, 5),
    ]:
        if mask.any():
            ax.scatter(
                raw_gof[mask], new_gof[mask], s=27, c=colr, marker="o",
                edgecolors="white", linewidths=0.38, alpha=0.92, zorder=zo,
            )

    if m_exit.any():
        ax.scatter(
            raw_gof[m_exit], new_gof[m_exit], s=50, c=C_VERM, marker="D",
            edgecolors="#111111", linewidths=0.58, zorder=10,
        )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(major_step))
    ax.yaxis.set_major_locator(mticker.MultipleLocator(major_step))
    ax.xaxis.set_minor_locator(mticker.MultipleLocator(1))
    ax.yaxis.set_minor_locator(mticker.MultipleLocator(1))
    ax.set_xlabel(r"Uncorrected $\mathrm{gof}_{\mathrm{raw}}$")
    ax.set_ylabel(r"Corrected $\mathrm{gof}_{\mathrm{corr}}$")
    ax.set_title(title, fontsize=8.2, pad=5.5)

    counts = (int(m_enter.sum()), int(m_keep.sum()), int(m_fail.sum()), int(m_exit.sum()))
    leg = [
        mlines.Line2D([], [], color=C_GREEN, marker="o", ls="none", ms=4.5, label=f"Enter ({counts[0]})"),
        mlines.Line2D([], [], color=C_BLUE, marker="o", ls="none", ms=4.5, label=f"Stay pass ({counts[1]})"),
        mlines.Line2D([], [], color=C_DARK, marker="o", ls="none", ms=4.5, label=f"Stay fail ({counts[2]})"),
        mlines.Line2D([], [], color=C_VERM, marker="D", ls="none", ms=4.6, mec="#111111", mew=0.45, label=f"Exit ({counts[3]})"),
    ]
    ax.legend(
        handles=leg, loc="upper left", bbox_to_anchor=(0.018, 0.985), fontsize=6.2,
        labelspacing=0.38, handlelength=1.1, handletextpad=0.40, borderpad=0.34,
    )
    return counts


def make_fig4() -> None:
    print("Building Fig. 6 (fig4_selection)...")
    r42 = [r for r in _read_csv(TABLES_DIR / "red_104_official_refits.csv") if r["in_domain_42"] == "True"]
    assert len(r42) == 42
    r_raw_gof = np.array([float(r["raw_gof"]) for r in r42])
    r_new_gof = np.array([float(r["new_gof"]) for r in r42])
    r_raw_dg = np.array([(float(r["raw_gof"]) < 4.0) and (float(r["raw_sig"]) > 10.0) for r in r42])
    r_new_dg = np.array([(float(r["new_gof"]) < 4.0) and (float(r["new_sig"]) > 10.0) for r in r42])
    assert int(r_raw_dg.sum()) == 14 and int(r_new_dg.sum()) == 28

    b91 = [r for r in _read_csv(TABLES_DIR / "blue_105_binaries_posthoc.csv") if r["in_default_domain"] == "True"]
    assert len(b91) == 91
    b_raw_gof = np.array([float(r["raw_full_gof"]) for r in b91])
    b_new_gof = np.array([float(r["new_full_gof"]) for r in b91])
    b_raw_dg = np.array([r["raw_full_dual_gate"] == "True" for r in b91])
    b_new_dg = np.array([r["new_full_dual_gate"] == "True" for r in b91])
    b_sids = [r["source_id"] for r in b91]
    assert int(b_raw_dg.sum()) == 44 and int(b_new_dg.sum()) == 78

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(W2, 3.05), gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.25}
    )

    c_red = _plot_transfer_panel(
        ax1, r_raw_gof, r_new_gof, r_raw_dg, r_new_dg,
        xlim=(-0.35, 10.6), ylim=(-0.65, 10.6), major_step=2,
        title=r"(a) M-dwarf binaries ($N=42$)",
    )
    assert c_red == (15, 13, 13, 1)

    c_blue = _plot_transfer_panel(
        ax2, b_raw_gof, b_new_gof, b_raw_dg, b_new_dg,
        xlim=(-0.45, 15.4), ylim=(-1.6, 13.8), major_step=3,
        title=r"(b) Extreme-blue binaries ($N=91$)",
    )
    assert c_blue == (35, 43, 12, 1)

    ann_b = [
        ("2732982626402453888", "PG 2223+143", (11.35, 0.55), "center"),
        ("3200857538788110080", "LAMOST\nJ044847", (13.35, 8.95), "center"),
    ]
    for sid, lbl, xyt, ha in ann_b:
        idx = b_sids.index(sid)
        ax2.annotate(
            lbl, xy=(b_raw_gof[idx], b_new_gof[idx]), xytext=xyt,
            ha=ha, va="center", fontsize=6.2, color="#111111", linespacing=1.08,
            arrowprops=dict(arrowstyle="-", color="#444444", lw=0.55, shrinkB=2.8),
            zorder=15,
        )

    save_fig(fig, "fig4_selection")


# ---------------------------------------------------------------------------
# Figure 7: Per-transit epoch AL residuals before & after correction
#           (PG 2223+143 chromatic rescue vs LAMOST J044847 excess-variance lead)
# ---------------------------------------------------------------------------
def make_fig5() -> None:
    print("Building Fig. 7 (fig5_case_studies — per-transit epoch residuals)...")
    c_data = json.loads((FIG_DATA / "case_epoch_residuals.json").read_text(encoding="utf-8"))
    bl_npz = np.load(PKG_DATA / "C_bl_allsky_balanced.npz")
    coef = bl_npz["coef"]             # (32, 2, 3) in mas
    ob_beg = bl_npz["obmt_start"]     # (32,)
    ob_end = bl_npz["obmt_stop"]      # (32,)
    t_bnd = bl_npz["tau_bounds"]      # (32, 2, 2)
    nu_ref = float(bl_npz["nu_ref"])  # 1.80

    systems = [
        ("2732982626402453888", "PG 2223+143", "Chromatic inflation rescued"),
        ("3200857538788110080", r"LAMOST J044847.21$-$040016.9", "Excess variance exposed"),
    ]

    fig, axes = plt.subplots(
        2, 2, figsize=(W2, 4.45), sharex=True, sharey=True,
        gridspec_kw={"hspace": 0.10, "wspace": 0.075},
    )

    def eval_tpl_curve(nu_val: float, fov_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Granule-midpoint frozen template curve across G02..G32 (for visual overlay)."""
        xs, ys = [], []
        for g in range(1, 32):
            c0, ct, cnu = coef[g, fov_idx]
            lo_t, hi_t = t_bnd[g, fov_idx]
            t_mid = 0.5 * (ob_beg[g] + ob_end[g])
            val = (c0 + ct * np.clip(0.0, lo_t, hi_t) + cnu * (np.clip(nu_val, 1.66, 1.90) - nu_ref)) * 1000.0
            xs.append(t_mid)
            ys.append(val)
        return np.array(xs), np.array(ys)

    panel_tags = [["(a)", "(b)"], ["(c)", "(d)"]]

    for col_idx, (sid, disp_name, subtitle) in enumerate(systems):
        s = c_data["systems"][sid]
        obmt = np.asarray(s["obmt_recv"], dtype=float)
        fov = np.asarray(s["fov"], dtype=int)
        r_raw = np.asarray(s["resid_raw_uas"], dtype=float)
        r_new = np.asarray(s["resid_new_uas"], dtype=float)
        err = np.asarray(s["err_uas"], dtype=float)
        med_err = float(s["med_err_uas"])
        nu_med = float(s["nu_eff_med"])

        f1 = fov == 0
        f2 = fov == 1
        tx1, ty1 = eval_tpl_curve(nu_med, 0)
        tx2, ty2 = eval_tpl_curve(nu_med, 1)

        for row_idx, (resid, mode_tag) in enumerate([(r_raw, "raw"), (r_new, "new")]):
            ax = axes[row_idx, col_idx]
            ax.axhline(0.0, color=C_GREY, lw=0.65, ls="-", zorder=1)
            ax.axhspan(
                -med_err, med_err, color="#E6E9ED", alpha=0.65, lw=0, zorder=0,
                label=r"$\pm 1\sigma_{\mathrm{med}}$ formal error" if (col_idx == 0 and row_idx == 0) else None,
            )

            if mode_tag == "raw":
                ax.plot(
                    tx1, ty1, color=C_BL_TPL, lw=1.25, ls="--", alpha=0.90, zorder=4,
                    label=r"Template $t_{\mathrm{p}}$ (FoV1)" if col_idx == 0 else None,
                )
                ax.plot(
                    tx2, ty2, color=C_MD_TPL, lw=1.25, ls="--", alpha=0.90, zorder=4,
                    label=r"Template $t_{\mathrm{p}}$ (FoV2)" if col_idx == 0 else None,
                )

            ax.errorbar(
                obmt[f1], resid[f1], yerr=err[f1],
                fmt="o", ms=3.5, color=C_BLUE, ecolor=C_BLUE,
                markeredgecolor="white", markeredgewidth=0.35,
                elinewidth=0.65, capsize=1.2, alpha=0.92, zorder=6,
                label="FoV1 (PFoV) residual" if (col_idx == 0 and row_idx == 0) else None,
            )
            ax.errorbar(
                obmt[f2], resid[f2], yerr=err[f2],
                fmt="s", ms=3.3, color=C_VERM, ecolor=C_VERM,
                markeredgecolor="white", markeredgewidth=0.35,
                elinewidth=0.65, capsize=1.2, alpha=0.92, zorder=6,
                label="FoV2 (FFoV) residual" if (col_idx == 0 and row_idx == 0) else None,
            )

            ax.text(0.018, 0.955, panel_tags[row_idx][col_idx], transform=ax.transAxes,
                    ha="left", va="top", fontsize=8.8, fontweight="bold", color="#111111", zorder=10)

            if mode_tag == "raw":
                box_txt = (
                    rf"$\mathrm{{gof}}={s['gof_raw']:.2f}$, $\mathrm{{RMS}}={s['rms_raw_uas']:.1f}\,\mu\mathrm{{as}}$" + "\n"
                    rf"$\mathrm{{sig}}={s['sig_raw']:.1f}$; $r(\mathrm{{res}},t_{{\mathrm{{p}}}})={s['corr_raw_tpl']:+.2f}$"
                )
                ec_box, fc_box = "#B8B8B8", "white"
            else:
                box_txt = (
                    rf"$\mathrm{{gof}}={s['gof_new']:.2f}$, $\mathrm{{RMS}}={s['rms_new_uas']:.1f}\,\mu\mathrm{{as}}$" + "\n"
                    rf"$\mathrm{{sig}}={s['sig_new']:.1f}$; $r(\mathrm{{res}},t_{{\mathrm{{p}}}})={s['corr_new_tpl']:+.2f}$"
                )
                if col_idx == 0:
                    ec_box, fc_box = C_GREEN, "#F2FBF7"
                else:
                    ec_box, fc_box = C_AMBER, "#FFFBF0"

            ax.text(
                0.088, 0.955, box_txt, transform=ax.transAxes,
                ha="left", va="top", fontsize=5.95, color="#111111", linespacing=1.18,
                bbox=dict(boxstyle="square,pad=0.22", fc=fc_box, ec=ec_box, lw=0.60, alpha=0.94),
                zorder=10,
            )

            if row_idx == 0:
                ax.set_title(
                    rf"{disp_name} ($G={s['g_mag']:.2f}$, $\nu_{{\mathrm{{eff}}}}={nu_med:.3f}\,\mu\mathrm{{m}}^{{-1}}$, $n={s['n_transits']}$)"
                    + f"\n{subtitle}",
                    fontsize=7.35, pad=18.5, linespacing=1.16,
                )
                ax_top = ax.secondary_xaxis("top", functions=(obmt_to_yr, yr_to_obmt))
                ax_top.set_xticks([2015, 2016, 2017, 2018, 2019, 2020])
                ax_top.set_xticklabels(["2015", "2016", "2017", "2018", "2019", "2020"], fontsize=6.6)
                ax.tick_params(axis="x", top=False)

            ax.set_xlim(1500, 9200)
            ax.set_ylim(-300, 328)
            ax.yaxis.set_major_locator(mticker.MultipleLocator(100))
            ax.yaxis.set_minor_locator(mticker.MultipleLocator(50))
            ax.xaxis.set_major_locator(mticker.MultipleLocator(2000))
            ax.xaxis.set_minor_locator(mticker.MultipleLocator(500))

            if col_idx == 0:
                ylab = r"Uncorrected AL residual [$\mu\mathrm{as}$]" if row_idx == 0 else r"Corrected AL residual [$\mu\mathrm{as}$]"
                ax.set_ylabel(ylab)
            if row_idx == 1:
                ax.set_xlabel("OBMT [rev]")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.515, 0.992),
        ncol=5, fontsize=6.1, frameon=True, facecolor="white", edgecolor="#CCCCCC",
        framealpha=0.96, columnspacing=0.95, handlelength=1.6, handletextpad=0.35, borderpad=0.26,
    )
    fig.subplots_adjust(left=0.088, right=0.988, top=0.815, bottom=0.105)
    save_fig(fig, "fig5_case_studies")


# ---------------------------------------------------------------------------
# Figure 8: Amplitude-dependent orbital eccentricity & mass-function shifts
# ---------------------------------------------------------------------------
def _fph(a0_mas: float, plx_mas: float, p_d: float) -> float:
    return (a0_mas / plx_mas) ** 3 / (p_d / 365.25) ** 2


def _spearman_stats(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    rho = float(np.dot(rx, ry) / np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    n = len(x)
    t = abs(rho) * math.sqrt((n - 2) / max(1e-12, 1.0 - rho * rho))
    df = n - 2
    log_c = math.lgamma(0.5 * (df + 1)) - 0.5 * math.log(df * math.pi) - math.lgamma(0.5 * df)
    c = math.exp(log_c)
    u = np.linspace(1e-6, 1.0, 20001)
    s = t / u
    integrand = 2.0 * c * (1.0 + (s * s) / df) ** (-0.5 * (df + 1)) * (t / (u * u))
    p = 0.5 * float(np.sum((integrand[:-1] + integrand[1:]) * np.diff(u)))
    return rho, p


def make_fig6() -> None:
    print("Building Fig. 8 (fig6_orbit_scaling)...")
    r42 = [r for r in _read_csv(TABLES_DIR / "red_104_official_refits.csv") if r["in_domain_42"] == "True"]
    b91 = [r for r in _read_csv(TABLES_DIR / "blue_105_binaries_posthoc.csv") if r["in_default_domain"] == "True"]
    assert len(r42) == 42 and len(b91) == 91

    r_a0 = np.array([float(r["raw_a0_mas"]) * 1000.0 for r in r42])
    r_de = np.array([float(r["abs_delta_e"]) for r in r42])
    r_df = np.array([
        abs(_fph(float(r["new_a0_mas"]), float(r["new_plx_mas"]), float(r["new_p"])) -
            _fph(float(r["raw_a0_mas"]), float(r["raw_plx_mas"]), float(r["raw_p"]))) /
        _fph(float(r["raw_a0_mas"]), float(r["raw_plx_mas"]), float(r["raw_p"])) * 100.0
        for r in r42
    ])

    b_a0 = np.array([float(r["raw_full_a0_mas"]) * 1000.0 for r in b91])
    b_de = np.array([abs(float(r["new_full_e"]) - float(r["raw_full_e"])) for r in b91])
    b_df = np.array([
        abs(_fph(float(r["new_full_a0_mas"]), float(r["new_full_plx_mas"]), float(r["new_full_P_d"])) -
            _fph(float(r["raw_full_a0_mas"]), float(r["raw_full_plx_mas"]), float(r["raw_full_P_d"]))) /
        _fph(float(r["raw_full_a0_mas"]), float(r["raw_full_plx_mas"]), float(r["raw_full_P_d"])) * 100.0
        for r in b91
    ])

    all_a0 = np.concatenate([r_a0, b_a0])
    all_de = np.concatenate([r_de, b_de])
    all_df = np.concatenate([r_df, b_df])

    rho_de_all, p_de_all = _spearman_stats(all_a0, all_de)
    rho_df_all, p_df_all = _spearman_stats(all_a0, all_df)
    print(f"  Combined 133: |de| rho={rho_de_all:+.3f} (p={p_de_all:.2e}); |df|/f rho={rho_df_all:+.3f} (p={p_df_all:.2e})")

    bins = [(250.0, 500.0), (500.0, 1000.0), (1000.0, 3000.0), (3000.0, 25000.0)]

    inj_path = FIG_DATA / "injection_recovery_g145_summary.json"
    inj = json.loads(inj_path.read_text())

    fig, axes = plt.subplots(
        2, 2, figsize=(W2, 5.45),
        gridspec_kw={"width_ratios": [1.0, 1.0], "height_ratios": [1.0, 1.0], "wspace": 0.27, "hspace": 0.34},
    )
    ax1, ax2 = axes[0, 0], axes[0, 1]
    ax3, ax4 = axes[1, 0], axes[1, 1]

    def draw_obs_panel(
        ax: plt.Axes,
        r_y: np.ndarray,
        b_y: np.ndarray,
        all_y: np.ndarray,
        ylim: tuple[float, float],
        o1_y: float,
        ref_val: float,
        ref_lbl: str,
        ylabel: str,
        title: str,
        rho_val: float,
        p_str: str,
        show_legend: bool,
    ) -> None:
        ax.set_xscale("log")
        ax.set_yscale("log")

        ax.axvspan(50.0, 250.0, color=C_AMBER, alpha=0.14, lw=0, zorder=0)
        ax.axvline(250.0, color="#996600", ls="--", lw=0.75, alpha=0.75, zorder=1)
        ax.axhline(ref_val, color=C_GREY, ls=":", lw=0.80, zorder=1)

        ax.scatter(
            b_a0, b_y, s=20, c=C_BLUE, marker="o",
            alpha=0.72, edgecolors="white", linewidths=0.30, zorder=4,
        )
        ax.scatter(
            r_a0, r_y, s=23, c=C_VERM, marker="s",
            alpha=0.80, edgecolors="white", linewidths=0.32, zorder=5,
        )

        bx, bmed, bq25, bq75 = [], [], [], []
        for lo, hi in bins:
            m = (all_a0 >= lo) & (all_a0 < hi)
            bx.append(float(np.median(all_a0[m])))
            bmed.append(float(np.median(all_y[m])))
            bq25.append(float(np.percentile(all_y[m], 25)))
            bq75.append(float(np.percentile(all_y[m], 75)))
        bx_arr = np.array(bx)
        bmed_arr = np.array(bmed)
        yerr_lo = np.maximum(0.0, bmed_arr - np.array(bq25))
        yerr_hi = np.maximum(0.0, np.array(bq75) - bmed_arr)

        ax.errorbar(
            bx_arr, bmed_arr, yerr=[yerr_lo, yerr_hi], fmt="-D", color="#111111",
            mfc="#111111", mec="white", mew=0.45, ms=4.5, lw=1.30,
            elinewidth=1.00, capsize=2.3, capthick=0.85, zorder=9,
        )

        ax.set_xlim(48.0, 28000.0)
        ax.set_ylim(*ylim)
        ax.set_xticks([100, 300, 1000, 3000, 10000])
        ax.set_xticklabels([r"$100$", r"$300$", r"$10^3$", r"$3{\times}10^3$", r"$10^4$"])
        ax.xaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())

        ax.set_xlabel(r"Uncorrected orbit semimajor axis $a_{0,\mathrm{raw}}$ [$\mu\mathrm{as}$]")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=8.2, pad=5.0)

        band_txt = "Sub-catalog\n" + r"($< 250\,\mu\mathrm{as}$)"
        ax.text(
            112.0, o1_y, band_txt,
            ha="center", va="center", fontsize=6.3, color="#7A4F00",
            fontweight="bold", linespacing=1.18, zorder=8,
        )
        ax.text(
            24500.0, ref_val * 1.15, ref_lbl, ha="right", va="bottom",
            fontsize=6.3, color="#555555",
        )
        ax.text(
            0.97, 0.96, rf"Spearman $\rho = {rho_val:+.2f}$" + "\n" + p_str,
            transform=ax.transAxes, ha="right", va="top", fontsize=6.3,
            color="#222222", bbox=dict(boxstyle="square,pad=0.26", fc="white", ec="#CCCCCC", alpha=0.92),
            zorder=11,
        )

        if show_legend:
            leg = [
                mlines.Line2D([], [], ls="none", marker="s", ms=4.2, mfc=C_VERM, mec="white", mew=0.35, label="M dwarfs (42)"),
                mlines.Line2D([], [], ls="none", marker="o", ms=4.2, mfc=C_BLUE, mec="white", mew=0.35, label="Extreme-blue (91)"),
                mlines.Line2D([], [], ls="-", lw=1.30, marker="D", ms=4.0, color="#111111", mec="white", mew=0.4, label="Binned median (IQR)"),
            ]
            ax.legend(
                handles=leg, loc="lower right", bbox_to_anchor=(0.985, 0.025), fontsize=6.3,
                labelspacing=0.30, handlelength=1.25, handletextpad=0.36, borderpad=0.28,
            )

    def draw_inj_panel(
        ax: plt.Axes,
        metric_key: str,
        ylim: tuple[float, float],
        ref_val: float,
        ref_lbl: str,
        ylabel: str,
        title: str,
        band_x: float,
        band_y: float,
        show_legend: bool,
    ) -> None:
        ax.set_xscale("log")

        ax.axvspan(50.0, 250.0, color=C_AMBER, alpha=0.14, lw=0, zorder=0)
        ax.axvline(250.0, color="#996600", ls="--", lw=0.75, alpha=0.75, zorder=1)
        ax.axhline(ref_val, color=C_GREY, ls=":", lw=0.80, zorder=1)

        cohort_specs = [
            ("red_g145", C_VERM, "s", 0.968),
            ("blue_g145", C_BLUE, "o", 1.033),
        ]
        for ckey, col, mkr, x_fac in cohort_specs:
            tiers = inj[ckey]["tiers"]
            xs = np.array([t["a0_true_uas"] * x_fac for t in tiers])
            y_raw = np.array([t["raw"][metric_key] for t in tiers])
            y_tpl = np.array([t["template"][metric_key] for t in tiers])

            ax.plot(
                xs, y_raw, ls="--", lw=1.35, color=col, alpha=0.92,
                marker=mkr, ms=4.5, mfc="white", mec=col, mew=1.0, zorder=6,
            )
            ax.plot(
                xs, y_tpl, ls="-", lw=1.90, color=col, alpha=0.98,
                marker=mkr, ms=5.1, mfc=col, mec="white", mew=0.45, zorder=8,
            )

        ax.set_xlim(78.0, 1580.0)
        ax.set_ylim(*ylim)
        ax.set_xticks([100, 150, 250, 500, 1200])
        ax.set_xticklabels([r"$100$", r"$150$", r"$250$", r"$500$", r"$1200$"])
        ax.xaxis.set_minor_locator(mticker.NullLocator())

        ax.set_xlabel(r"True orbit semimajor axis $a_{0,\mathrm{true}}$ [$\mu\mathrm{as}$]")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=8.2, pad=5.0)

        ax.text(
            band_x, band_y, "Sub-catalog\n" + r"($< 250\,\mu\mathrm{as}$)",
            ha="center", va="center", fontsize=6.3, color="#7A4F00",
            fontweight="bold", linespacing=1.18, zorder=8,
        )
        ax.text(
            1500.0, ref_val + (ylim[1] - ylim[0]) * 0.022, ref_lbl, ha="right", va="bottom",
            fontsize=6.3, color="#555555",
        )

        if show_legend:
            leg = [
                mlines.Line2D([], [], ls="-", lw=1.85, color=C_VERM, marker="s", ms=4.6, mfc=C_VERM, mec="white", mew=0.4, label="M dwarfs: corrected"),
                mlines.Line2D([], [], ls="--", lw=1.35, color=C_VERM, marker="s", ms=4.2, mfc="white", mec=C_VERM, mew=0.95, label="M dwarfs: raw"),
                mlines.Line2D([], [], ls="-", lw=1.85, color=C_BLUE, marker="o", ms=4.6, mfc=C_BLUE, mec="white", mew=0.4, label="Extreme-blue: corrected"),
                mlines.Line2D([], [], ls="--", lw=1.35, color=C_BLUE, marker="o", ms=4.2, mfc="white", mec=C_BLUE, mew=0.95, label="Extreme-blue: raw"),
            ]
            ax.legend(
                handles=leg, loc="upper right", bbox_to_anchor=(0.985, 0.975), fontsize=6.3,
                labelspacing=0.30, handlelength=1.70, handletextpad=0.38, borderpad=0.30,
                frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.94,
            )

    draw_obs_panel(
        ax1, r_de, b_de, all_de,
        ylim=(7.5e-5, 0.72), o1_y=0.14, ref_val=0.05, ref_lbl=r"$0.05$",
        ylabel=r"Observed shift $|\Delta e|$",
        title="(a) Observed eccentricity shift (DR4 binaries)",
        rho_val=rho_de_all, p_str=r"$p = 2.4\times 10^{-12}$", show_legend=True,
    )
    draw_obs_panel(
        ax2, r_df, b_df, all_df,
        ylim=(0.008, 280.0), o1_y=32.0, ref_val=10.0, ref_lbl=r"$10\%$",
        ylabel=r"Observed shift $|\Delta f_{\mathrm{ph}}| / f_{\mathrm{ph}}$ [%]",
        title="(b) Observed mass-function shift (DR4 binaries)",
        rho_val=rho_df_all, p_str=r"$p = 2.3\times 10^{-9}$", show_legend=False,
    )
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))

    draw_inj_panel(
        ax3, "de_med",
        ylim=(-0.02, 0.68), ref_val=0.05, ref_lbl=r"$0.05$",
        ylabel=r"Median error $|e_{\mathrm{fit}} - e_{\mathrm{true}}|$",
        title=r"(c) Injection–recovery eccentricity error ($G \leq 14.5$)",
        band_x=168.0, band_y=0.56, show_legend=True,
    )
    ax3.yaxis.set_major_locator(mticker.MultipleLocator(0.1))
    ax3.yaxis.set_minor_locator(mticker.MultipleLocator(0.05))
    draw_inj_panel(
        ax4, "da_pct_med",
        ylim=(-2.5, 80.0), ref_val=10.0, ref_lbl=r"$10\%$",
        ylabel=r"Median error $|a_{0,\mathrm{fit}} - a_{0,\mathrm{true}}| / a_{0,\mathrm{true}}$ [%]",
        title=r"(d) Injection–recovery semimajor-axis error ($G \leq 14.5$)",
        band_x=168.0, band_y=66.0, show_legend=False,
    )
    ax4.yaxis.set_major_locator(mticker.MultipleLocator(10.0))
    ax4.yaxis.set_minor_locator(mticker.MultipleLocator(5.0))

    save_fig(fig, "fig6_orbit_scaling")


def main() -> None:
    setup_rc()
    make_fig1()
    make_fig_sawtooth()
    make_fig_sky_distribution()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print("All 8 publication figures generated successfully.")


if __name__ == "__main__":
    main()

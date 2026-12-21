"""Publication-ready vector figures for Osteoporosis International (Springer style)."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D

from labels import LABELS

TEXT_COLOR = "#182f41"
TICK_COLOR = "#445562"
SPINE_COLOR = "#64748b"
GRID_COLOR = "#f1f4f7"

BASE_RC = {
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "text.color": TEXT_COLOR,
    "axes.labelcolor": TEXT_COLOR,
    "xtick.color": TICK_COLOR,
    "ytick.color": TICK_COLOR,
}


def draw_all(table, curves, plots, out):
    """Generate Fig. 1, Fig. 2 (combined ROC + forest), and Fig. 3 (SHAP)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plot_fig1_flowchart(out)
    plot_fig2_combined(table, curves, out)
    plot_fig3_shap(plots, out)


# ------------------------------------------------------------------
# Fig. 1: Black-and-white cohort selection flowchart
# ------------------------------------------------------------------
def plot_fig1_flowchart(out):
    out = Path(out)
    with plt.rc_context(BASE_RC):
        fig, ax = plt.subplots(figsize=(7.2, 7.6))
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 104)
        ax.axis("off")
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")

        def draw_box(x, y, w, h, title, subtitle=None, lw=1.1, facecolor="white",
                     title_size=9.5, sub_size=8.3):
            rect = mpatches.Rectangle(
                (x - w / 2, y - h / 2), w, h,
                linewidth=lw, edgecolor="black", facecolor=facecolor, zorder=3,
            )
            ax.add_patch(rect)
            if subtitle:
                ax.text(x, y + h * 0.16, title, ha="center", va="center",
                        fontsize=title_size, fontweight="bold", color="black", zorder=4)
                ax.text(x, y - h * 0.18, subtitle, ha="center", va="center",
                        fontsize=sub_size, color="black", zorder=4)
            else:
                ax.text(x, y, title, ha="center", va="center",
                        fontsize=title_size, fontweight="bold", color="black", zorder=4)

        def draw_arrow(x1, y1, x2, y2, lw=1.0):
            ax.annotate(
                "", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(
                    arrowstyle="-|>,head_length=0.55,head_width=0.32",
                    color="black", lw=lw, shrinkA=0, shrinkB=0,
                ),
                zorder=2,
            )

        cx_main, w_main, h_box = 34, 56, 9.2
        cx_excl, w_excl, h_excl = 79, 36, 8.4
        y1, y_ex1, y2, y_ex2, y3, y4, y5 = 94, 81, 68, 55, 42, 25.5, 8.5

        draw_box(cx_main, y1, w_main, h_box, "DeSC source population",
                 "April 2014–October 2022  |  n = 6,833,165", lw=1.3, facecolor="#F2F2F2")
        draw_arrow(cx_main, y1 - h_box / 2, cx_main, y2 + h_box / 2)

        ax.plot([cx_main, cx_excl - w_excl / 2], [y_ex1, y_ex1], color="black", lw=1.0, zorder=2)
        draw_arrow(cx_excl - w_excl / 2 - 2, y_ex1, cx_excl - w_excl / 2, y_ex1)
        draw_box(cx_excl, y_ex1, w_excl, h_excl, "Excluded: incomplete records",
                 "n = 4,855,133", lw=0.9, title_size=8.6, sub_size=8.2)

        draw_box(cx_main, y2, w_main, h_box, "Records available after exclusions",
                 "n = 1,978,032", lw=1.1)
        draw_arrow(cx_main, y2 - h_box / 2, cx_main, y3 + h_box / 2)

        ax.plot([cx_main, cx_excl - w_excl / 2], [y_ex2, y_ex2], color="black", lw=1.0, zorder=2)
        draw_arrow(cx_excl - w_excl / 2 - 2, y_ex2, cx_excl - w_excl / 2, y_ex2)
        draw_box(cx_excl, y_ex2, w_excl, h_excl, "Excluded: aged <65 years",
                 "n = 1,312,128", lw=0.9, title_size=8.6, sub_size=8.2)

        cx_full, w_full = 50, 68
        draw_box(cx_full, y3, w_full, h_box, "Linked analytic sample (aged ≥65 years)",
                 "n = 665,904", lw=1.4, facecolor="#EAEAEA")

        w_split, cx_left, cx_right = 41, 27.5, 72.5
        y_split1 = (y3 - h_box / 2 + y4 + h_box / 2) / 2
        ax.plot([cx_full, cx_full], [y3 - h_box / 2, y_split1], color="black", lw=1.0, zorder=2)
        ax.plot([cx_left, cx_right], [y_split1, y_split1], color="black", lw=1.0, zorder=2)
        draw_arrow(cx_left, y_split1, cx_left, y4 + h_box / 2)
        draw_arrow(cx_right, y_split1, cx_right, y4 + h_box / 2)

        draw_box(cx_left, y4, w_split, h_box, "Recorded fracture (cases)",
                 "n = 163,611 (24.6%)", lw=1.1, title_size=9.2, sub_size=8.3)
        draw_box(cx_right, y4, w_split, h_box, "No qualifying code (controls)",
                 "n = 502,293 (75.4%)", lw=1.1, title_size=9.2, sub_size=8.3)

        y_mid_label = (y4 - h_box / 2 + y5 + h_box / 2) / 2 + 1.0
        ax.plot([cx_left, cx_left], [y4 - h_box / 2, y_mid_label + 2.2], color="black", lw=1.0, zorder=2)
        ax.plot([cx_right, cx_right], [y4 - h_box / 2, y_mid_label + 2.2], color="black", lw=1.0, zorder=2)
        ax.plot([cx_left, cx_right], [y_mid_label + 2.2, y_mid_label + 2.2], color="black", lw=1.0, zorder=2)
        ax.text(cx_full, y_mid_label - 0.1, "Stratified random split (80% / 20%)",
                ha="center", va="center", fontsize=8.4, color="black",
                bbox=dict(boxstyle="square,pad=0.2", facecolor="white", edgecolor="none"), zorder=4)
        draw_arrow(cx_left, y_mid_label + 2.2, cx_left, y5 + h_box / 2)
        draw_arrow(cx_right, y_mid_label + 2.2, cx_right, y5 + h_box / 2)

        draw_box(cx_left, y5, w_split, h_box + 0.8, "Development set  |  n = 532,723",
                 "130,889 cases · 401,834 controls", lw=1.3, facecolor="#F2F2F2", title_size=9.0, sub_size=8.0)
        draw_box(cx_right, y5, w_split, h_box + 0.8, "Held-out test set  |  n = 133,181",
                 "32,722 cases · 100,459 controls", lw=1.3, facecolor="#F2F2F2", title_size=9.0, sub_size=8.0)

        plt.tight_layout(pad=0.3)
        fig.savefig(out / "Fig1_flowchart_BW.pdf", format="pdf", bbox_inches="tight", pad_inches=0.12)
        fig.savefig(out / "Fig1_flowchart_BW.png", format="png", dpi=600, bbox_inches="tight", pad_inches=0.12)
        plt.close(fig)


# ------------------------------------------------------------------
# Fig. 2: Combined 1x3 ROC curves (a) + Incremental AUROC forest (b)
# ------------------------------------------------------------------
def plot_fig2_combined(table, curves, out):
    out = Path(out)
    algos = ["LR", "RF", "XGB"]
    algo_titles = ["Ridge logistic regression", "Random forest", "XGBoost"]
    curve_specs = [
        ("G",   "G  All three domains",        "#111827", "-",                     1.85, 9),
        ("F",   "F  Comorbidities + meds",     "#334155", (0, (5.5, 2.0)),         1.35, 8),
        ("D",   "D  Checkups + comorbidities", "#0f766e", "-",                     1.35, 7),
        ("B",   "B  Comorbidities",            "#14b8a6", (0, (3.8, 1.8)),         1.35, 6),
        ("E",   "E  Checkups + meds",          "#9a3412", (0, (3.0, 1.4, 1.0, 1.4)), 1.25, 5),
        ("C",   "C  Medications",              "#ea580c", (0, (1.1, 1.3)),         1.35, 4),
        ("A",   "A  Checkups",                 "#64748b", (0, (4.0, 1.8, 1.0, 1.8)), 1.15, 3),
        ("Ref", "Ref. Age and sex only",       "#94a3b8", "-",                     1.05, 2),
    ]

    sub_all = table[table.sex == "All"]
    scores = sub_all.pivot(index="model", columns="algorithm", values="estimate")
    lows = sub_all.pivot(index="model", columns="algorithm", values="low")
    highs = sub_all.pivot(index="model", columns="algorithm", values="high")
    trapz_fn = getattr(np, "trapezoid", np.trapz)

    domains = ["+ Comorbidities\n(G − E)", "+ Medications\n(G − D)", "+ Checkups\n(G − F)"]
    diff_keys = ["G-E", "G-D", "G-F"]
    forest_algos = ["Ridge LR", "Random forest", "XGBoost"]
    forest_colors = ["#1264ad", "#b45309", "#0f766e"]
    forest_markers = ["o", "s", "^"]
    forest_offsets = [0.23, 0.0, -0.23]

    rc = dict(BASE_RC)
    rc.update({
        "font.size": 8.8,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": SPINE_COLOR,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
    })

    with plt.rc_context(rc):
        fig = plt.figure(figsize=(11.8, 7.6), facecolor="white")
        outer_gs = gridspec.GridSpec(
            2, 1, height_ratios=[1.12, 0.92], hspace=0.34,
            left=0.065, right=0.985, top=0.935, bottom=0.075,
        )

        # Panel a: 1x3 ROC curves
        roc_gs = outer_gs[0].subgridspec(1, 3, wspace=0.11)
        roc_axes = [fig.add_subplot(roc_gs[0, i]) for i in range(3)]
        for i, (alg, ax) in enumerate(zip(algos, roc_axes)):
            ax.set_facecolor("white")
            ax.set_title(algo_titles[i], fontsize=10.2, fontweight="bold", pad=8)
            ax.plot([0, 1], [0, 1], color="#d5dce2", ls=":", lw=0.9, zorder=1)
            for key, label, color, ls, lw, zo in curve_specs:
                fpr, tpr = curves[alg][key]
                auc_val = scores.loc[key, alg]
                assert abs(trapz_fn(tpr, fpr) - auc_val) < 1e-6
                ax.plot(fpr, tpr, color=color, ls=ls, lw=lw, zorder=zo,
                        label=f"{label} ({auc_val:.4f})")
            ax.set(xlim=(0, 1), ylim=(0, 1),
                   xticks=np.linspace(0, 1, 6), yticks=np.linspace(0, 1, 6),
                   xlabel="1 − specificity")
            if i == 0:
                ax.set_ylabel("Sensitivity", labelpad=5)
            else:
                ax.tick_params(axis="y", labelleft=False)
            ax.grid(color=GRID_COLOR, lw=0.45, zorder=0)
            ax.set_axisbelow(True)
            ax.tick_params(length=3, pad=3)
            ax.legend(loc="lower right", fontsize=6.5, frameon=False,
                      handlelength=2.2, labelspacing=0.33, borderaxespad=0.35)
        fig.text(0.015, 0.962, "a", fontsize=13.5, fontweight="bold", va="top", ha="left")

        # Panel b: Incremental AUROC forest plot
        ax_f = fig.add_subplot(outer_gs[1])
        ax_f.set_facecolor("white")
        pos = ax_f.get_position()
        ax_f.set_position([0.165, pos.y0, 0.78, pos.height])
        ax_f.axvline(0, color=SPINE_COLOR, ls="--", lw=0.9, zorder=1)
        for sep_y in [0.5, 1.5]:
            ax_f.axhline(sep_y, color="#e6ebf0", lw=0.75, zorder=0)

        y_base = np.array([2, 1, 0])
        for a_idx, (alg_code, alg_label) in enumerate(zip(algos, forest_algos)):
            c = forest_colors[a_idx]
            m = forest_markers[a_idx]
            off = forest_offsets[a_idx]
            for d_idx, dk in enumerate(diff_keys):
                est = scores.loc[dk, alg_code]
                lo = lows.loc[dk, alg_code]
                hi = highs.loc[dk, alg_code]
                y = y_base[d_idx] + off
                ax_f.errorbar(est, y, xerr=[[est - lo], [hi - est]], fmt=m, color=c,
                              ecolor=c, elinewidth=1.35, capsize=2.8, capthick=1.1,
                              markersize=6.0, markeredgecolor="white", markeredgewidth=0.5, zorder=3)
                ax_f.text(hi + 0.0010, y, f"{est:+.4f}".replace("-", "−"),
                          va="center", ha="left", fontsize=8.2, color=TEXT_COLOR)

        ax_f.set_yticks(y_base)
        ax_f.set_yticklabels(domains, fontsize=9.2, fontweight="bold", color=TEXT_COLOR)
        ax_f.set_ylim(-0.58, 2.58)
        ax_f.set_xlim(-0.0048, 0.0485)
        ax_f.set_xticks([0.00, 0.01, 0.02, 0.03, 0.04])
        ax_f.set_xticklabels(["0.00", "0.01", "0.02", "0.03", "0.04"])
        ax_f.set_xlabel("Incremental AUROC (ΔAUROC, 95% CI)", fontsize=9.4, labelpad=6)
        ax_f.grid(axis="x", color=GRID_COLOR, lw=0.55, zorder=0)
        ax_f.set_axisbelow(True)
        ax_f.tick_params(axis="y", length=0, pad=10)
        ax_f.tick_params(axis="x", length=3, pad=3)

        handles = [
            Line2D([0], [0], marker=forest_markers[i], color=forest_colors[i], lw=1.35,
                   markersize=6.0, markeredgecolor="white", markeredgewidth=0.5,
                   label=forest_algos[i])
            for i in range(len(forest_algos))
        ]
        ax_f.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.48, 1.02),
                    ncol=3, frameon=False, fontsize=9.0, handletextpad=0.5, columnspacing=2.0)
        fig.text(0.015, pos.y1 + 0.028, "b", fontsize=13.5, fontweight="bold", va="top", ha="left")

        fig.savefig(out / "Fig2.pdf", format="pdf", bbox_inches="tight", pad_inches=0.08)
        fig.savefig(out / "Fig2.png", format="png", dpi=400, bbox_inches="tight", pad_inches=0.08)
        plt.close(fig)


# ------------------------------------------------------------------
# Fig. 3: SHAP beeswarm + mean |SHAP| bar plot (models B, C, G)
# ------------------------------------------------------------------
def plot_fig3_shap(plots, out):
    out = Path(out)
    short_names = dict(
        age="Age",
        sex_code="Sex",
        M81="Osteoporosis (M81)",
        M01="Anti-inflammatory drugs (M01)",
        N02="Analgesics (N02)",
        I50="Heart failure (I50)",
        M16="Hip osteoarthritis (M16)",
        D50="Iron deficiency anaemia (D50)",
        F03="Unspecified dementia (F03)",
        I61="Intracerebral haemorrhage (I61)",
        I63="Cerebral infarction (I63)",
        E11="Type 2 diabetes (E11)",
        I69="Cerebrovascular sequelae (I69)",
        F32="Depressive episode (F32)",
        G20="Parkinson disease (G20)",
        R26="Gait abnormalities (R26)",
        E21="Parathyroid disorders (E21)",
        A02="Acid-related disorders (A02)",
        C09="Renin–angiotensin agents (C09)",
        A06="Laxatives (A06)",
        polypharmacy="Polypharmacy",
        N06="Psychoanaleptics (N06)",
        N03="Antiepileptics (N03)",
        C08="Calcium channel blockers (C08)",
        C03="Diuretics (C03)",
        N05="Psycholeptics (N05)",
        G04="Urologicals (G04)",
        H02="Systemic corticosteroids (H02)",
        suimin_code="Restfulness after sleep",
    )
    rc = dict(BASE_RC)
    rc.update({"font.size": 10, "axes.edgecolor": "#98abba"})
    cm = LinearSegmentedColormap.from_list("feature", ["#176cd8", "#8058bd", "#ed255c"])

    with plt.rc_context(rc):
        with PdfPages(out / "SHAP_BCG.pdf") as pdf:
            for letter in ("B", "C", "G"):
                s, x, fields, w = plots[letter]
                fig, (ax, b) = plt.subplots(
                    1, 2, figsize=(11.4, 7.2), gridspec_kw={"width_ratios": [3.1, 1.15]}
                )
                fig.subplots_adjust(left=0.283, right=0.978, bottom=0.10, top=0.89, wspace=0.10)
                cb = fig.colorbar(
                    ScalarMappable(Normalize(0, 1), cm),
                    cax=fig.add_axes([0.81, 0.922, 0.115, 0.014]),
                    orientation="horizontal",
                )
                cb.outline.set_visible(False)
                cb.set_ticks([])
                fig.text(0.80, 0.93, "Low", ha="right", va="center")
                fig.text(0.934, 0.93, "High", va="center")
                fig.text(0.868, 0.952, "Feature value", ha="center", fontsize=9)
                ax.axvline(0, color="#738596", lw=0.9, zorder=1)
                rng = np.random.default_rng(135)
                for j, f in enumerate(w.index):
                    i = fields.index(f)
                    v = s[:, i]
                    u = x[:, i]
                    c = np.clip((u - 75) / 22, 0, 1) if f == "age" else u
                    bins = np.round(v / 0.012).astype(int)
                    yy = np.zeros(len(v))
                    for bi in np.unique(bins):
                        ix = rng.permutation(np.flatnonzero(bins == bi))
                        count = len(ix)
                        yy[ix] = np.linspace(-1, 1, count) * min(
                            0.37,
                            0.014 * (count - 1),
                            0.37 * np.sqrt(count / np.bincount(bins - bins.min()).max()),
                        )
                    ax.axhline(j, color="#dce4eb", ls=":", lw=0.75, zorder=0)
                    ax.scatter(v, j + yy, c=c, cmap=cm, vmin=0, vmax=1,
                               s=3, alpha=0.68, linewidths=0, rasterized=True)
                    b.text(w.iloc[j] + 0.013, j, f"{w.iloc[j]:.3f}", va="center", fontsize=9)
                ax.set(
                    yticks=range(15),
                    yticklabels=[short_names.get(f, LABELS[f]) for f in w.index],
                    xlabel="SHAP value (log odds)",
                )
                ax.set_xlim(
                    min(-1.02, s[:, [fields.index(f) for f in w.index]].min() - 0.05),
                    max(1.02, s[:, [fields.index(f) for f in w.index]].max() + 0.05),
                )
                b.barh(range(15), w, height=0.47, color="#397e8d")
                b.set(xlim=(0, 0.625), xticks=[0, 0.2, 0.4, 0.6], yticks=[], xlabel="Mean |SHAP value|")
                for p in (ax, b):
                    p.set_ylim(14.6, -0.6)
                    p.spines[["top", "right", "left"]].set_visible(False)
                    p.tick_params(axis="y", length=0, pad=9)
                    p.tick_params(axis="x", length=3, pad=5)
                pdf.savefig(fig, dpi=450)
                fig.savefig(out / f"Fig3_SHAP_{letter}.png", dpi=320)
                plt.close(fig)

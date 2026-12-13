"""Result tables of the paper (LaTeX) and the plotting style shared by the figure scripts.

Result files are read from $RESULTS (default results/); outputs go to $FIGOUT (default figures/)."""
import glob, os, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

OUT = os.environ.get("FIGOUT", "figures")
RESULTS = os.environ.get("RESULTS", "results")
RESULTS_STRESS = os.environ.get("RESULTS_STRESS", "results_stress")
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, YEL, GRAY, INK, INK2, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#8c8c8c", "#191919", "#666666", "#ec4647"
plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": "#ececec",
                     "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "lines.linewidth": 0.9, "savefig.dpi": 300})
W1, W2 = 3.45, 7.1
MODE_FILL = {0: "#f1f1f1", 1: "#ffffff", 2: "#e2e2e2"}


def runs(prefix):
    return [pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"{RESULTS}/{prefix}_s[0-9].pkl"))]


def shade(ax, R):
    ts = list(R["sw_t"]) + [R["t"][-1]]
    for a, b, m in zip(ts[:-1], ts[1:], R["sw_m"]):
        ax.axvspan(a, b, color=MODE_FILL[m], lw=0, zorder=0)


CASES = [("proposed_sens", "LACE-PI-LSTM, sensitive trigger", True), ("proposed_cons", "LACE-PI-LSTM, conservative trigger", True),
         ("no_coupling_cons", "\\quad credit not deposited", True), ("no_replay_cons", "\\quad no certified learning", True),
         ("no_online_lstm_cons", "\\quad no recurrent learning", True), ("single_expert_nocpl_cons", "\\quad single expert$^\\ast$", True),
         ("static_et", "\\quad no supervisor (static trigger)", False), ("wang_etclrc", "DET-CL \\cite{wang2025detcl}", False),
         ("pan_cel", "CEL, 1\\,kHz \\cite{pan2022cel}", False), ("hart_pilstm", "PI--LSTM, 1\\,kHz \\cite{hart2024}", False)]


def stats(prefix):
    Rs = runs(prefix)
    if not Rs:
        return None
    upd = np.mean([R["refresh"].sum() for R in Rs]) / 36.0            # updates per second
    med = 1e3 * np.mean([np.median(np.linalg.norm(R["e"], axis=1)) for R in Rs])
    rms = 1e3 * np.mean([np.sqrt(np.mean(np.linalg.norm(R["e"][1000:], axis=1) ** 2)) for R in Rs])   # after 1 s
    worst = 1e3 * max(np.linalg.norm(R["e"][1000:], axis=1).max() for R in Rs)
    rate = np.mean([(np.linalg.norm(np.diff(R["u"][1000:], axis=0), axis=1) / R["cfg"]["Ts"] > 500).mean() * 100 for R in Rs])
    safe = sum((R["Sb"] / R["cfg"]["Smax"]).max() <= 1 for R in Rs)
    return upd, med, rms, worst, rate, f"{safe}/{len(Rs)}"


def table():
    lines = [r"\begin{tabular}{@{}l" + "rrrrrc" * 2 + r"c@{}}", r"\toprule",
             r" & \multicolumn{6}{c}{Inertia family} & \multicolumn{6}{c}{Friction family} & \\",
             r"\cmidrule(lr){2-7}\cmidrule(lr){8-13}",
             r"Method & Upd. & Median & RMS & Max & Rate & Safe & Upd. & Median & RMS & Max & Rate & Safe & Cert.\\",
             r" & [1/s] & [mrad] & [mrad] & [mrad] & [\%] & & [1/s] & [mrad] & [mrad] & [mrad] & [\%] & & \\", r"\midrule"]
    for c, lab, cert in CASES:
        row = [lab]
        for fam in ("inertia", "friction"):
            s = stats(f"{fam}_{c}")
            row += ["--"] * 6 if s is None else [f"{s[0]:.0f}", f"{s[1]:.1f}", f"{s[2]:.1f}", f"{s[3]:.0f}", f"{s[4]:.1f}", s[5]]
        row.append("yes" if cert else "no")
        lines.append(" & ".join(row) + r"\\")
        if c == "static_et":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(f"{OUT}/table_results.tex", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


PP_CASES = [("proposed_cons", "LACE-PI-LSTM, conservative trigger", True), ("no_coupling_cons", "\\quad credit not deposited", True),
            ("static_et", "\\quad no supervisor (static trigger)", False), ("wang_etclrc", "DET-CL \\cite{wang2025detcl}", False),
            ("pan_cel", "CEL, 1\\,kHz \\cite{pan2022cel}", False), ("hart_pilstm", "PI--LSTM, 1\\,kHz \\cite{hart2024}", False)]


def table_pickplace():
    """Pick-and-place table (appendix): same columns as table(), result files pp_<family>_<case>_s<k>.pkl."""
    lines = [r"\begin{tabular}{@{}l" + "rrrrrc" * 2 + r"c@{}}", r"\toprule",
             r" & \multicolumn{6}{c}{Inertia family} & \multicolumn{6}{c}{Friction family} & \\",
             r"\cmidrule(lr){2-7}\cmidrule(lr){8-13}",
             r"Method & Upd. & Median & RMS & Max & Rate & Safe & Upd. & Median & RMS & Max & Rate & Safe & Cert.\\",
             r" & [1/s] & [mrad] & [mrad] & [mrad] & [\%] & & [1/s] & [mrad] & [mrad] & [mrad] & [\%] & & \\", r"\midrule"]
    for c, lab, cert in PP_CASES:
        row = [lab]
        for fam in ("inertia", "friction"):
            s = stats(f"pp_{fam}_{c}")
            row += ["--"] * 6 if s is None else [f"{s[0]:.0f}", f"{s[1]:.1f}", f"{s[2]:.1f}", f"{s[3]:.0f}", f"{s[4]:.1f}", s[5]]
        row.append("yes" if cert else "no")
        lines.append(" & ".join(row) + r"\\")
        if c == "static_et":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(f"{OUT}/table_pickplace.tex", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


ST_CASES = [("proposed_cons", "LACE-PI-LSTM, conservative trigger", True), ("static_et", "\\quad no supervisor (static trigger)", False)]


def table_stress():
    """Stress-test table: $RESULTS_STRESS/<family>_<case>_s<k>.pkl; peak barrier ratio instead of the torque rate."""
    global RESULTS
    keep, RESULTS = RESULTS, RESULTS_STRESS
    lines = [r"\begin{tabular}{@{}l" + "rrrrrc" * 2 + r"c@{}}", r"\toprule",
             r" & \multicolumn{6}{c}{Inertia family} & \multicolumn{6}{c}{Friction family} & \\",
             r"\cmidrule(lr){2-7}\cmidrule(lr){8-13}",
             r"Method & Upd. & Median & RMS & Max & Peak $\mathsf S$ & Safe & Upd. & Median & RMS & Max & Peak $\mathsf S$ & Safe & Cert.\\",
             r" & [1/s] & [mrad] & [mrad] & [mrad] & & & [1/s] & [mrad] & [mrad] & [mrad] & & & \\", r"\midrule"]
    for c, lab, cert in ST_CASES:
        row = [lab]
        for fam in ("inertia", "friction"):
            Rs = runs(f"{fam}_{c}")
            st = stats(f"{fam}_{c}")
            if not Rs:
                RESULTS = keep
                print(f"table_stress: no results in {RESULTS_STRESS}/, skipped")
                return
            pk = max((R["Sb"] / R["cfg"]["Smax"]).max() for R in Rs)
            row += [f"{st[0]:.0f}", f"{st[1]:.1f}", f"{st[2]:.1f}", f"{st[3]:.0f}", f"{pk:.2f}", st[5]]
        row.append("yes" if cert else "no")
        lines.append(" & ".join(row) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    RESULTS = keep
    open(f"{OUT}/table_stress.tex", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

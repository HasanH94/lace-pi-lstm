"""Bar charts of Section VII (fig_main, fig_sensitivity): mean +- one standard deviation over the five test sequences.

Accuracy: RMS of ||e|| after the first second, temporal median of ||e||, maximum of ||e|| after the first second, peak barrier S/Smax (per run).
Efficiency: torque updates per second, share of samples after 1 s with torque slew > 500 N m/s.
Sensitivity: updates per second of certified operation (counted up to t_f) against the reserve offset eta, with and
without depositing the learning credit; ablation of LACE-PI-LSTM (conservative trigger).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analysis.tables import runs, OUT, W1, W2, BLUE, ORANGE, INK, INK2

FAMS = (("inertia", "inertia family", BLUE), ("friction", "friction family", ORANGE))
LIGHT = {BLUE: "#a9cdf4", ORANGE: "#f9c3a6"}
METHODS = [("proposed_sens", "LACE-PI-LSTM\nsens."), ("proposed_cons", "LACE-PI-LSTM\ncons."), ("static_et", "no\nsuperv."),
           ("wang_etclrc", "DET-\nCL"), ("pan_cel", "CEL"), ("hart_pilstm", "PI-\nLSTM")]
ABL = [("proposed_cons", "LACE-PI-LSTM"), ("no_coupling_cons", "no\ndeposit"), ("no_replay_cons", "no cert.\nlearn."),
       ("no_online_lstm_cons", "no rec.\nlearn."), ("single_expert_nocpl_cons", "single\nexpert")]
ETAS = (0.05, 0.02, 0.01, 0.005)


def med(R): return 1e3 * np.median(np.linalg.norm(R["e"], axis=1))
def rms(R): return 1e3 * np.sqrt(np.mean(np.linalg.norm(R["e"], axis=1)[R["t"] >= 1.0] ** 2))
def mx(R): return 1e3 * np.linalg.norm(R["e"], axis=1)[R["t"] >= 1.0].max()
def peak(R): return float((R["Sb"] / R["cfg"]["Smax"]).max())
def ups(R): return R["refresh"].sum() / 36.0
def ups_cert(R):
    tf = 36.0 if R["tf"] is None else R["tf"]
    return R["refresh"][R["t"] < tf].sum() / tf
def slew(R):
    du = np.linalg.norm(np.diff(R["u"][1000:], axis=0), axis=1) / R["cfg"]["Ts"]
    return 100 * (du > 500).mean()


def stat(prefix, f):
    v = np.array([f(R) for R in runs(prefix)])
    assert len(v) == 5, prefix
    return v.mean(), v.std(ddof=1)


def bars(ax, cases, f, ylabel, log=False, pre=""):
    x = np.arange(len(cases)); w = 0.38
    for k, (fam, lab, col) in enumerate(FAMS):
        m, s = zip(*[stat(f"{pre}{fam}_{c}", f) for c, _ in cases])
        ax.bar(x + (k - 0.5) * w, m, w * 0.92, color=col, label=lab, zorder=2)
        lo = np.minimum(s, np.array(m) * 0.95) if log else s       # keep log-scale bars above zero
        ax.errorbar(x + (k - 0.5) * w, m, yerr=[lo, s], fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.6, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in cases], fontsize=6.2, linespacing=0.95)
    ax.set_ylabel(ylabel)
    if log: ax.set_yscale("log")
    ax.grid(axis="x", visible=False)
    return x


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf"); fig.savefig(f"{OUT}/{name}_preview.png", dpi=200); plt.close(fig)


def fig_sensitivity():
    fig, ax = plt.subplots(1, 4, figsize=(W2, 2.2))
    x = np.arange(len(ETAS)); w = 0.38
    for a, (fam, lab, col) in zip(ax[:2], FAMS):
        for k, (tag, name, c) in enumerate((("uncoupled", "credit not deposited", LIGHT[col]),
                                            ("coupled", "credit deposited", col))):
            Rs = [runs(f"curve_{fam}_eta{e}_{tag}") for e in ETAS]
            v = [np.array([ups_cert(R) for R in rr]) for rr in Rs]
            m = [z.mean() for z in v]; s = [z.std(ddof=1) for z in v]
            a.bar(x + (k - 0.5) * w, m, w * 0.92, color=c, label=name, zorder=2)
            a.errorbar(x + (k - 0.5) * w, m, yerr=s, fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.6, zorder=3)
            for xi, rr, mm, ss in zip(x, Rs, m, s):
                nf = sum(R["tf"] is not None for R in rr)
                if nf:
                    a.text(xi + (k - 0.5) * w, mm + ss + 8, f"{nf}", fontsize=5.8, ha="center", color=INK2)
        a.set_xticks(x); a.set_xticklabels([f"{e:g}" for e in ETAS]); a.set_xlabel("reserve offset $\\eta$")
        a.set_title(f"({'ab'[FAMS.index((fam, lab, col))]}) {lab}", fontsize=7.5, loc="left")
        a.grid(axis="x", visible=False); a.set_ylim(0, 560)
        a.legend(fontsize=5.8, loc="upper left", handlelength=1.2)
    ax[0].set_ylabel("updates per certified second")
    bars(ax[2], ABL, ups, "updates per second")
    bars(ax[3], ABL, rms, "RMS $\\|e\\|$ [mrad]")
    for a in ax[2:]:
        a.set_xticklabels([l.replace("\n", " ") for _, l in ABL], rotation=35, ha="right", rotation_mode="anchor", fontsize=6)
    ax[2].legend(fontsize=5.8, loc="upper left", handlelength=1.2)
    ax[2].set_ylim(0, 125)
    ax[2].set_title("(c) ablation: updates", fontsize=7.5, loc="left"); ax[3].set_title("(d) ablation: tracking", fontsize=7.5, loc="left")
    fig.tight_layout(w_pad=0.8); save(fig, "fig_sensitivity")


def fig_main():
    fig, ax = plt.subplots(1, 5, figsize=(W2, 2.3))
    bars(ax[0], METHODS, rms, "RMS $\\|e\\|$ [mrad]")
    bars(ax[1], METHODS, med, "median $\\|e\\|$ [mrad]")
    bars(ax[2], METHODS, peak, "peak $\\mathsf{S}/S_{\\max}$")
    ax[2].axhline(1.0, color=INK, lw=0.8, ls="--", zorder=4)
    ax[2].text(-0.4, 1.12, "safe-set boundary", fontsize=6, ha="left", va="bottom")
    bars(ax[3], METHODS, ups, "updates per second", log=True)
    ax[3].set_ylim(20, 2000)
    bars(ax[4], METHODS, slew, "torque jumps [% of samples]")
    for a, t in zip(ax, ["(a) RMS error", "(b) median error", "(c) safety", "(d) torque updates", "(e) torque jumps"]):
        a.set_title(t, fontsize=7.5, loc="left")
        a.set_xticklabels(["LACE-PI-LSTM-S", "LACE-PI-LSTM-C", "no superv.", "DET-CL", "CEL", "PI-LSTM"], rotation=55, ha="right",
                          rotation_mode="anchor", fontsize=5.6)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=6.8, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, 0.92)); save(fig, "fig_main")

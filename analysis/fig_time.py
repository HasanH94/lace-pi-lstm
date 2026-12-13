"""Time-domain figures: tracking of all controllers over one run (fig_tracking_all) and the stress-test run
where the static rule leaves the safe set (fig_supervisor; uses the stress-test results)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analysis.tables import runs, shade, OUT, W1, W2, BLUE, ORANGE, AQUA, YEL, GRAY, INK, INK2, RED

def smax(Rs):
    return np.array([(R["Sb"] / R["cfg"]["Smax"]).max() for R in Rs])


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf")
    fig.savefig(f"{OUT}/{name}_preview.png", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------ tracking overlay of all controllers
TRK = [("hart_pilstm", "PI-LSTM, 1 kHz", ORANGE),
       ("pan_cel", "CEL, 1 kHz", YEL),
       ("wang_etclrc", "DET-CL", AQUA),
       ("proposed_sens", "LACE-PI-LSTM, sensitive", "#0b3d91"),
       ("proposed_cons", "LACE-PI-LSTM, conservative", BLUE)]


def fig_tracking_all(fam="inertia", k=0):
    plt.rcParams.update({"font.size": 8})
    Rs = {c: runs(f"{fam}_{c}")[k] for c, _, _ in TRK}
    R0 = Rs["proposed_cons"]
    t, qd = R0["t"], R0["qdes"]
    tz = [s for s in R0["sw_t"][1:] if 5 < s < t[-1] - 5][0]          # a mode switch mid-run
    fig = plt.figure(figsize=(W2, 3.9))
    gs = fig.add_gridspec(2, 3, width_ratios=[3.2, 1, 1], wspace=0.28, hspace=0.25)
    for i in range(2):
        a = fig.add_subplot(gs[i, 0])
        shade(a, R0)
        # zoom windows: start-up, and the first peak of q_d,i after the switch
        dq = np.diff(qd[:, i])
        pk = np.where((t[1:-1] > tz + 0.15) & (np.sign(dq[:-1]) != np.sign(dq[1:])))[0][0] + 1
        wins = [(0.0, 1.0, "start-up"), (t[pk] - 0.25, t[pk] + 0.25, "after a mode switch")]
        a.plot(t, qd[:, i], color=INK, lw=2.0, ls=(0, (3, 2)), label="desired", zorder=5)
        for c, lab, col in TRK:
            a.plot(t, Rs[c]["q"][:, i], color=col, lw=0.8, label=lab, zorder=6)
        a.axvline(tz, color=RED, lw=0.6)
        for w0, w1, _ in wins:
            a.axvspan(w0, w1, fc="none", ec=RED, lw=0.6, zorder=7)
        a.set_ylabel(f"joint {i + 1} [rad]")
        if i == 1:
            a.set_xlabel("time [s]")
        else:
            a.tick_params(labelbottom=False)
            h, l = a.get_legend_handles_labels()
        for j, (w0, w1, ttl) in enumerate(wins):
            z = fig.add_subplot(gs[i, 1 + j])
            m = (t >= w0) & (t <= w1)
            z.plot(t[m], qd[m, i], color=INK, lw=2.0, ls=(0, (3, 2)), zorder=5)
            for c, _, col in TRK:
                z.plot(t[m], Rs[c]["q"][m, i], color=col, lw=0.9, zorder=6)
            if j == 1:
                lo, hi = qd[m, i].min(), qd[m, i].max()
                pad = 0.012
                z.set_ylim(lo - pad, hi + pad)
            z.tick_params(labelsize=6)
            z.set_xticks([round(w0 + 0.05, 1), round(w1 - 0.05, 1)] if j else [0, 0.5, 1])
            if i == 0:
                z.set_title("zoom: " + ttl, fontsize=6.5)
            else:
                z.set_xlabel("time [s]", fontsize=7)
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.8, bbox_to_anchor=(0.5, 0.0), handlelength=1.6)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.93, bottom=0.25)
    save(fig, f"fig_tracking_all_{fam}")


# ------------------------------------------------------------ what the supervisor prevents (trajectories)
def fig_supervisor(fam="friction"):
    """Run with the largest S/Smax of the static rule (call with the stress-test results).
    Top: joint 1 over the run; bottom: barrier S/Smax of both controllers; right: zoom on the excursion."""
    plt.rcParams.update({"font.size": 8})
    k = int(np.argmax(smax(runs(f"{fam}_static_et"))))
    P, S = runs(f"{fam}_proposed_cons")[k], runs(f"{fam}_static_et")[k]
    t, qd = P["t"], P["qdes"]
    e = np.linalg.norm(S["e"], axis=1)
    tl = t[np.argmax((e > 0.03) & (t > 1.0))]                               # where the unsupervised run starts to drift
    w0, w1 = tl - 1.0, tl + 1.5
    Smax_ = P["cfg"]["Smax"]
    fig = plt.figure(figsize=(W2, 2.7))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.4, 1], wspace=0.22, hspace=0.25)
    for i in range(2):
        a = fig.add_subplot(gs[i, 0])
        z = fig.add_subplot(gs[i, 1])
        shade(a, P)
        m = (t >= w0) & (t <= w1)
        if i == 0:
            a.plot(t, qd[:, 0], color=INK, lw=2.0, ls=(0, (3, 2)), label="desired", zorder=5)
            a.plot(t, S["q"][:, 0], color=RED, lw=0.9, label="LACE-PI-LSTM experts, no supervisor", zorder=6)
            a.plot(t, P["q"][:, 0], color=BLUE, lw=0.9, label="LACE-PI-LSTM", zorder=7)
            a.set_ylabel("joint 1 [rad]")
            a.tick_params(labelbottom=False)
            h, l = a.get_legend_handles_labels()
            z.plot(t[m], qd[m, 0], color=INK, lw=2.0, ls=(0, (3, 2)), zorder=5)
            z.plot(t[m], S["q"][m, 0], color=RED, lw=0.9, zorder=6)
            z.plot(t[m], P["q"][m, 0], color=BLUE, lw=0.9, zorder=7)
            z.set_title("zoom", fontsize=6.8, pad=2)
        else:
            a.plot(t, S["Sb"] / Smax_, color=RED, lw=0.9, zorder=6)
            a.plot(t, P["Sb"] / Smax_, color=BLUE, lw=0.9, zorder=7)
            a.axhline(1.0, color=INK, lw=0.8, ls=":", zorder=5)
            a.set_ylabel(r"$\mathsf{S}/S_{\max}$")
            a.set_xlabel("time [s]")
            z.plot(t[m], S["Sb"][m] / Smax_, color=RED, lw=0.9, zorder=6)
            z.plot(t[m], P["Sb"][m] / Smax_, color=BLUE, lw=0.9, zorder=7)
            z.axhline(1.0, color=INK, lw=0.8, ls=":", zorder=5)
            z.set_xlabel("time [s]", fontsize=7)
        a.axvspan(w0, w1, fc="none", ec=INK2, lw=0.6, zorder=8)
        z.tick_params(labelsize=6)
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=6.8, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.86, bottom=0.14)
    save(fig, "fig_supervisor")
    print("supervisor fig: run", k, "drift starts at", round(tl, 2), "s; max err", round(1e3 * e.max()), "mrad")

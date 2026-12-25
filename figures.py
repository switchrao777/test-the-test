"""Figures for the write-up, drawn only from the files in results/.

    python figures.py
"""
import csv
import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
R = HERE / "results"
MODELS = ("cbramod", "labram", "biot")
BLUE, ORANGE, INK, SOFT, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 9, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": INK, "axes.edgecolor": "#c4c4c4",
                     "pdf.fonttype": 42})


def shares(name, target, test):
    """Percent of wrong pairs called significant, with a driver-resampled 95% interval."""
    f = R / f"{name}.csv"
    if not f.exists():
        return None
    rows = []
    for r in csv.DictReader(open(f)):
        a, b = r.get("a") or r["brain"], r.get("b") or r["reactions"]
        if a != b and r["target"] == target:
            rows.append((a[:3], b[:3], r[test] == "True"))
    who = sorted({x for r in rows for x in r[:2]})
    ix, hit, n = {w: k for k, w in enumerate(who)}, np.zeros((len(who),) * 2), np.zeros((len(who),) * 2)
    for a, b, h in rows:
        hit[ix[a], ix[b]] += h
        n[ix[a], ix[b]] += 1
    rng, boot = np.random.default_rng(0), []
    for _ in range(2000):
        s = rng.integers(len(who), size=len(who))
        boot.append(hit[np.ix_(s, s)].sum() / max(n[np.ix_(s, s)].sum(), 1))
    return (100 * hit.sum() / n.sum(), *(100 * np.percentile(boot, [2.5, 97.5])))


def clean(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


def fix_alarms(name, target):
    """False alarms of the rank version of own_vs_stranger.py."""
    f = R / f"own_vs_stranger_{name}.txt"
    part = f.read_text().split(target)[1].split("rank:")[1] if f.exists() else ""
    return float(re.search(r"false alarms (\d+)%", part).group(1)) if part else None


def main_figure():
    rows = [("The usual test: better than shuffled?", None, None),
            ("Simple features", "ridge_real", "standard"),
            ("Same, nearest neighbours", "neighbours_real", "standard"),
            ("Pretrained EEG model, CBraMod", "cbramod", "standard"),
            ("Pretrained EEG model, LaBraM", "labram", "standard"),
            ("Pretrained EEG model, BIOT", "biot", "standard"),
            ("Small network, trained here", "network", "standard"),
            ("No signal, just the time", "ridge_clock", "standard"),
            ("No signal, random numbers", "ridge_noise", "standard"),
            ("Stricter versions, simple features", None, None),
            ("Outcomes rolled in time", "ridge_real", "circular"),
            ("Tested on separate blocks of time", "ridge_real", "blocked"),
            ("The fix, simple features", None, None),
            ("Better than strangers? (rank)", "fix", None)]
    fig, axes = plt.subplots(1, 5, figsize=(10.4, 5.4), sharey=True)
    ys, y = [], 0.0
    for name, src, _ in rows:
        y -= 1.0 if src else 1.15
        ys.append(y)
    panels = (("log reaction", "Brain waves to\neach reaction", None), ("90 s average", "Brain waves to\n90 s average", None),
              ("log glucose", "Wristband to\nblood sugar", "wristband"), ("response", "Mouse neurons to\nresponse time", "mouse"),
              ("pupil", "Mouse neurons to\npupil size", "mouse"))
    for ax, (target, title, other) in zip(axes, panels):
        ax.axvline(5, color=SOFT, lw=1.5, ls=(0, (4, 2.7)), zorder=1)
        for (name, src, test), y in zip(rows, ys):
            if not src:
                continue
            sets = (("data", ORANGE, "o", 0),) if other else (("data", ORANGE, "o", 0.17), ("confirm", "white", "D", -0.17))
            for folder, fill, mark, dy in sets:
                if src == "fix":
                    v = fix_alarms(f"{other}_ridge" if other else f"drivers_{folder}", target)
                    s = (v, v, v) if v is not None else None
                elif other:
                    s = shares(f"{other}_{src}", target, test)
                else:
                    s = shares(f"network_{folder}" if src == "network" else f"stress_{folder}_{src}_ridge_real" if src in MODELS
                               else f"stress_{folder}_{src}", target, test)
                if s:
                    ax.plot(s[1:], [y + dy] * 2, color=ORANGE, lw=2, solid_capstyle="round", zorder=2)
                    ax.plot(s[0], y + dy, mark, color=fill, ms=7 if mark == "o" else 5.5, mec=ORANGE, mew=1.5, zorder=3, clip_on=False)
            if other and src in (*MODELS, "network"):
                ax.text(50, y, "not run", color=SOFT, fontsize=7.5, ha="center", va="center")
        ax.set(xlim=(-4, 104), ylim=(ys[-1] - 0.7, -0.5), xticks=(0, 50, 100))
        ax.set_xticklabels(["0%", "50%", "100%"])
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold")
        clean(ax)
    axes[2].set_xlabel("False alarms: how often the test says yes when the signal comes from the wrong individual")
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([r[0] for r in rows])
    for lab, r in zip(axes[0].get_yticklabels(), rows):
        lab.set_fontweight("normal" if r[1] else "bold")
    axes[0].text(8, ys[0], "5%: a sound test", color=SOFT, fontsize=8, va="center")
    for c, m, s in ((ORANGE, "o", "First session of 27 drivers, 16 wristband wearers, 10 mice"),
                    ("white", "D", "35 other driving sessions, untouched until the rules were set")):
        axes[1].plot([], [], m, color=c, ms=6, mec=ORANGE, mew=1.5, label=s)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.008, 0.945), ncol=2,
               frameon=False, handletextpad=0.2, columnspacing=1.4, fontsize=8.5)
    fig.text(0.015, 0.955, "Signals from one individual “predict” another's behaviour, blood sugar and pupils", fontsize=12.5, fontweight="bold")
    fig.subplots_adjust(left=0.232, right=0.985, top=0.80, bottom=0.10, wspace=0.17)
    save(fig, "fig1_impossible_pairs")


def second_figure():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.9))
    marks = {"right brain": (BLUE, "o"), "wrong brain": (ORANGE, "D"), "clock, no brain": ("#00b894", "s")}
    for y, folder in ((1, "data"), (0, "confirm")):
        text = (R / f"new_driver_{folder}.txt").read_text()
        for dy, (name, (c, m)) in zip((0.2, 0, -0.2), marks.items()):
            v, lo, hi = map(float, re.search(name + r"\s+([\d.]+)%\s+\(([\d.]+) to ([\d.]+)\)", text).groups())
            a.plot([lo, hi], [y + dy] * 2, color=c, lw=2, solid_capstyle="round")
            a.plot(v, y + dy, m, color=c, ms=7, mec="white", mew=1.2)
    a.axvline(50, color=SOFT, lw=1.5, ls=(0, (4, 2.7)), zorder=1)
    a.text(49.2, 1.44, "chance", color=SOFT, fontsize=8, va="center", ha="right")
    a.set(xlim=(38, 82), ylim=(-0.5, 1.58), yticks=(1, 0), xticks=range(40, 81, 10),
          xlabel="Alert or drowsy: balanced accuracy")
    a.set_yticklabels(["First\nsessions", "Other\nsessions"])
    a.set_xticklabels([f"{k}%" for k in range(40, 81, 10)])
    a.set_title("a  Tested on a driver it never saw", loc="left", fontsize=9.5, fontweight="bold")
    rows = list(csv.DictReader(open(R / "brain_agent_worker.csv")))
    y, ys, names = 0.0, [], []
    for target, label in (("log reaction", "Each reaction"), ("90 s average", "90 s average")):
        for gate in ("False", "True"):
            y -= 1.0 if gate == "True" else 1.35
            v = {same: 100 * np.mean([r["answer"] == "yes" for r in rows if r["target"] == target and r["gate"] == gate
                                      and r["same_person"] == same]) for same in ("True", "False")}
            b.plot(list(v.values()), [y] * 2, color="#c4c4c4", lw=2, zorder=1)
            b.plot(v["True"], y, "o", color=BLUE, ms=7.5, mec="white", mew=1.2)
            b.plot(v["False"], y, "D", color=ORANGE, ms=6.5, mec="white", mew=1.2)
            ys.append(y)
            names.append(f"{label}, {'gate' if gate == 'True' else 'no gate'}")
    b.set(xlim=(-3, 104), ylim=(y - 0.7, -0.6), yticks=ys, xticks=range(0, 101, 25), xlabel="Studies where the worker claims an effect")
    b.set_yticklabels(names)
    b.set_xticklabels([f"{k}%" for k in range(0, 101, 25)])
    b.set_title("b  With and without the gate", loc="left", fontsize=9.5, fontweight="bold")
    for ax in (a, b):
        ax.grid(axis="x", color=GRID, lw=0.8)
        clean(ax)
    for name, (c, m) in marks.items():
        a.plot([], [], m, color=c, ms=6.5, mec="white", label=name.capitalize())
    fig.legend(*a.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False,
               handletextpad=0.2, columnspacing=1.4, fontsize=8.5)
    fig.subplots_adjust(left=0.10, right=0.985, top=0.80, bottom=0.17, wspace=0.62)
    save(fig, "fig2_unseen_driver_and_gate")


def drift_figure():
    rows = [[float(x) for x in r] for r in list(csv.reader(open(R / "drift.csv")))[1:]]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    ax.plot([-0.3, len(rows) - 0.95], [5, 5], color=SOFT, lw=1.5, ls=(0, (4, 2.7)), zorder=1)
    ax.text(len(rows) - 0.82, 5, "5%: a sound test", color=SOFT, fontsize=8, va="center")
    for k, (name, style, mark) in enumerate((("Usual test", "-", "o"), ("Separate blocks", "--", "s"),
                                             ("Rolled in time", ":", "D"))):
        y = [r[k + 1] for r in rows]
        ax.plot(x, y, style, color=ORANGE, lw=2)
        ax.plot(x, y, mark, color=ORANGE if k == 0 else "white", mec=ORANGE, mew=1.5, ms=6 if mark != "D" else 5.5)
        ax.text(x[-1] + 0.18, y[-1], name, va="center", fontsize=8.5)
    ax.set(xlim=(-0.3, len(x) + 1.0), ylim=(-3, 106), xticks=x, yticks=(0, 25, 50, 75, 100),
           xlabel="How many samples back each value remembers (simulated, 360 samples)")
    ax.set_xticklabels([f"{r[0]:.0f}" for r in rows])
    ax.set_yticklabels([f"{k}%" for k in (0, 25, 50, 75, 100)])
    ax.xaxis.set_label_coords(0.42, -0.13)
    ax.set_title("False alarms when signal and outcome are unrelated but drift", loc="left", fontsize=9.5, fontweight="bold")
    ax.grid(axis="y", color=GRID, lw=0.8)
    clean(ax)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.90, bottom=0.15)
    save(fig, "fig3_drift_simulation")


def checks_figure():
    """What gets past each check, from the .txt files of what_gets_past.py."""
    rows = [("Brain waves to each reaction", "drivers_data", "log reaction"), ("  35 sessions kept aside", "drivers_confirm", "log reaction"),
            ("Brain waves to 90 s average", "drivers_data", "90 s average"), ("  35 sessions kept aside", "drivers_confirm", "90 s average"),
            ("Wristband to blood sugar", "wristband_ridge", "log glucose"), ("Mouse neurons to response time", "mouse_ridge", "response"),
            ("Mouse neurons to pupil size", "mouse_ridge", "pupil"),
            ("Weather to bike rentals", "weeks_bikes", "cnt"), ("House sensors to power use", "weeks_home", "Appliances"),
            ("Weather to air pollution", "weeks_air", "pm2.5"), ("Weather to highway traffic", "weeks_traffic", "traffic_volume"),
            ("Weather to city power use", "weeks_power", "Zone 1 Power Consumption")]
    fig, ax = plt.subplots(figsize=(5.5, 3.7))
    looks = (("shuffled", ORANGE, ORANGE, "o", 6.5), ("1 time shift", "#00b894", "#00b894", "^", 7), ("1 stranger", BLUE, BLUE, "o", 6.5), ("3 strangers", "white", BLUE, "D", 5), ("5 strangers", "white", BLUE, "s", 5))
    for y, (_, name, target) in enumerate(rows):
        part = (R / f"checks_{name}.txt").read_text().split("  " + target)[1].split("    false claims ")[1]
        v = [float(x) for x in re.findall(r"(\d+)%", part.split("(of")[0])]
        v.insert(1, float(re.search(r"1 shift\s+(\d+)%", part)[1]))
        ax.plot([v[2], v[-1]], [y, y], color=BLUE, lw=1.6, zorder=2)
        for x, (_, fill, edge, mark, ms) in zip(v, looks):
            ax.plot(x, y, mark, color=fill, mec=edge, mew=1.3, ms=ms, zorder=3, clip_on=False)
    for name, fill, edge, mark, ms in looks:
        ax.plot([], [], mark, color=fill, mec=edge, mew=1.3, ms=ms, label=name)
    ax.set(xlim=(-2, 102), ylim=(len(rows) - 0.5, -0.5), yticks=range(len(rows)), xticks=range(0, 101, 25),
           xlabel="False claims that get past the check")
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xticklabels([f"{k}%" for k in range(0, 101, 25)])
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.axhline(6.5, color="#c4c4c4", lw=0.8, zorder=1)                          # people and animals above, everyday tables below
    clean(ax)
    fig.text(0.012, 0.937, "Checked on:", fontsize=8.5, color=SOFT)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.135, 0.99), ncol=5, frameon=False, handletextpad=0.1,
               columnspacing=0.8, fontsize=8.5)
    fig.subplots_adjust(left=0.355, right=0.965, top=0.905, bottom=0.12)
    save(fig, "fig4_checks")


def outside_figure(which="new"):
    """True links kept by the outside check, for one to five drivers in a case: second and third version, and the first with one driver."""
    number = r"(\d+)% \((\d+)-(\d+)\)"
    old = {int(m[0]): [float(x) for x in m[1:]] for m in re.findall(
        rf"^\s+(\d+)\s+{number}\s+{number}\s+\S+ \(.*?\)\s+{number}\s+{number}", (R / f"ranked_{which}.txt").read_text(), re.M)}
    text = (R / f"sharper_{which}.txt").read_text().split("  slowest tenth")[0]
    one = {v: [float(x) for x in m] for v, *m in re.findall(rf"one driver, (\w+) +version: true links kept +{number}, false claims +{number}", text)}
    more = {int(k): [float(x) for x in m] for k, *m in re.findall(rf"(\d) drivers, third version: true links kept +{number}, false claims +{number}", text)}
    k = np.array([1, *more])
    third = np.array([one["third"], *more.values()]).T
    second = np.array([one["second"], *(old[x][3:6] + old[x][9:12] for x in more)]).T
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.axhline(5, color="#9a9a9a", lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.fill_between(k, third[1], third[2], color=BLUE, alpha=0.13, lw=0)
    ax.plot(k, third[0], "-o", color=BLUE, lw=1.8, ms=6.5, zorder=4, clip_on=False, label="Version three: true links kept")
    ax.plot(k, second[0], "-s", color=ORANGE, lw=1.8, ms=6, zorder=3, clip_on=False, label="Version two: true links kept")
    ax.plot(k, third[3], "-o", color=BLUE, mfc="white", mew=1.4, lw=1.8, ms=6.5, zorder=3, clip_on=False, label="Version three: false claims")
    ax.plot([1], one["first"][:1], "D", color=SOFT, ms=6.5, zorder=3, clip_on=False, label="Version one: true links kept")
    for v in (third[0], second[0]):
        for x, y in zip(k, v):
            ax.annotate(f"{y:.0f}%", (x, y), (0, 9), textcoords="offset points", ha="center", color=INK)
    ax.annotate(f"{one['first'][0]:.0f}%", (1, one["first"][0]), (-9, 0), textcoords="offset points", ha="right", va="center", color=INK,
                bbox={"fc": "white", "ec": "none", "pad": 1.5})
    ax.annotate("5% false alarms allowed", (k[-1], 5), (0, 5), textcoords="offset points", ha="right", fontsize=8, color=SOFT)
    ax.set(xlim=(0.55, 5.2), ylim=(0, 108), xticks=k, yticks=range(0, 101, 25), xlabel="Drivers in one case")
    ax.set_yticklabels([f"{x}%" for x in range(0, 101, 25)])
    ax.tick_params(axis="x", pad=6)
    ax.grid(axis="y", color=GRID, lw=0.8)
    clean(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.005, 0.995), ncol=2, frameon=False, handletextpad=0.5, columnspacing=1.4, fontsize=8.5)
    fig.subplots_adjust(left=0.095, right=0.975, top=0.83, bottom=0.145)
    return fig


def save(fig, name):
    out = HERE / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=220)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)
    print("saved", name)


if __name__ == "__main__":
    main_figure()
    second_figure()
    drift_figure()
    checks_figure()
    save(outside_figure(), "fig5_outside")

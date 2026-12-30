"""Summary of the decisions (Table 5): counts of runs that meet each rule, from the per-run results."""
import glob, json, os
from hgm import paths as HP
from hgm.analysis.tables import _utility_rows

OUT = os.path.join(HP.ROOT, "outputs")
SET = [os.path.join(OUT, "results")] + [os.path.join(OUT, "phase4", v, "results") for v in ("titans_H48", "titans_H96", "gdn_H24", "ttt_H24")] \
    + [os.path.join(OUT, "robust", b, "results") for b in ("patchtst", "itransformer")]


def runs(d, prefix, ext="json"): return [f for f in sorted(glob.glob(f"{d}/{prefix}_*_s*.{ext}")) if "WeatherClean" not in f]


def column(d):
    E = [json.load(open(f)) for f in runs(d, "e5")]; S = [json.load(open(f)) for f in runs(d, "stats")]
    h2 = [s["H6"] for s in S if "H6" in s]; h3 = [s["H7"] for s in S]; c = lambda x: f"{sum(x)}/{len(x)}" if x else "--"
    gain = []
    for f in runs(d, "utility", "txt"):
        v = _utility_rows(f); st = [0.0] + [x for k, x in v.items() if k.startswith(("standalone", "avg("))]
        gain.append(min(st) - min(x for k, x in v.items() if k.startswith(("hedge", "bayes", "lcb"))))
    return [c([e["diff_vs_risk"]["surprise"][1] > 0 for e in E]), c([e["diff_vs_risk"]["err_day"][1] > 0 for e in E]),
            c([e["auroc"]["surprise"][2] < 0.55 for e in E]), c([v["tost"] for h in h2 for v in h["pred"].values()]),
            c([all(g["supported"] for g in h["gates"].values()) for h in h2]), c([g <= 1 for g in gain]),
            c([h["coverage_ok"] for h in h3]), c([h["width_ok"] for h in h3])]


RULES = ["H1: risk $>$ surprise", "H1: risk $>$ persistence", "H1: surprise upper bound $<$0.55", "H2: TOST, predictability",
         r"H2: every gate within 0.5\% of the static average", "H2: no gate beats the best static choice by $>$1 pp (post hoc)",
         "H3: coverage during harm", "H3: Winkler ratio below 1.05"]

if __name__ == "__main__":
    rows = list(zip(*[column(d) for d in SET]))
    t = "\n".join([r"\begin{tabular}{p{3.9cm}ccccccc}", r"\toprule", r" & \multicolumn{3}{c}{Titans} & GDN & TTT & PatchTST & iTransf. \\ \cmidrule(lr){2-4}",
                   r"Rule & $H{=}24$ & $H{=}48$ & $H{=}96$ & $H{=}24$ & $H{=}24$ & $H{=}24$ & $H{=}24$ \\", r"\midrule"]
                  + [f"{r} & " + " & ".join(x) + r" \\" for r, x in zip(RULES, rows)] + [r"\bottomrule", r"\end{tabular}"])
    open(os.path.join(HP.TABLES, "tab_decisions.tex"), "w").write(t + "\n"); print(t)

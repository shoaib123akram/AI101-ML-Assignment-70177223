"""Builds report.tex from ../../results/results.json (every number in the report comes from the notebook), then compile with pdflatex."""
import json, subprocess, shutil, os

# ---- student details (edit these two lines, then re-run: python build_report.py) ----
NAME    = "[Student Name]"
SECTION = "[Section]"
ROLL    = "70177223"
REPO    = "https://github.com/shoaib123akram/AI101-ML-Assignment-70177223/tree/main/A1_Breast_Cancer_Diagnosis"

R = json.load(open("../../results/results.json"))
T, TS, CV, DC = R["test"], R["threshold"], R["cv"], R["drop_corr"]
best = R["best_model"]
short = {"Logistic Regression": "Logistic Reg.", "SVM (RBF)": "SVM (RBF)", "Random Forest": "Random Forest", "Gradient Boosting": "Grad. Boosting"}
order = list(T.keys())

f3 = lambda x: f"{x:.3f}"
def sgn(x):  # signed 3-decimals with a proper minus sign
    s = f"{x:+.3f}"; return s.replace("-", "$-$")

# ---------- Table 3 (test results) with best values in bold ----------
cols = ["accuracy", "precision", "recall", "f1", "roc_auc"]
bestv = {c: max(round(T[m][c], 3) for m in order) for c in cols}
minfn = min(T[m]["fn"] for m in order); minfp = min(T[m]["fp"] for m in order)
rows3 = []
for m in order:
    cells = []
    for c in cols:
        v = f3(T[m][c]); cells.append(r"\textbf{%s}" % v if round(T[m][c], 3) == bestv[c] else v)
    fn = str(T[m]["fn"]); fp = str(T[m]["fp"])
    cells.append(r"\textbf{%s}" % fn if T[m]["fn"] == minfn else fn)
    cells.append(r"\textbf{%s}" % fp if T[m]["fp"] == minfp else fp)
    cells.append("%.3f$\\pm$%.3f" % tuple(CV[m]["f1"]))
    name = short[m] + (r"$^{*}$" if m == best else "")
    rows3.append(name + " & " + " & ".join(cells) + r" \\")
TABLE3 = "\n".join(rows3)

# ---------- Table 2 (hyper-parameters) ----------
nm = {"C": r"$C$", "gamma": r"$\gamma$", "n_estimators": "trees", "max_depth": "depth", "min_samples_leaf": "leaf", "learning_rate": "lr"}
def fmt_space(d): return "; ".join(f"{nm[k]} \\{{{', '.join(v)}\\}}".replace("\\{", r"$\{$").replace("\\}", r"$\}$") for k, v in d.items())
def fmt_sel(d): return ", ".join(f"{nm[k]}={v}" for k, v in d.items())
TABLE2 = "\n".join(f"{short[m]} & {fmt_space(R['search_space'][m])} & {fmt_sel(R['best_params'][m])} \\\\" for m in order)

# ---------- Table 4 (threshold study) ----------
def row4(lbl, m): return f"{lbl} & {f3(m['precision'])} & {f3(m['recall'])} & {f3(m['f1'])} & {m['fn']} & {m['fp']} \\\\"
TABLE4 = "\n".join([row4("0.500 (default)", TS["default"]),
                    row4(f"{TS['t_star']:.3f} (train-OOF rule)", TS["star"]),
                    row4(f"{TS['t_oracle']:.3f}$^{{\\dagger}}$ (lowered until recall$\\geq$0.95)", TS["oracle"])])

# ---------- numbers used in the text ----------
b = T[best]; d0, do, ds = TS["default"], TS["oracle"], TS["star"]
cvf1 = {m: CV[m]["f1"] for m in order}
cvmin, cvmax = min(v[0] for v in cvf1.values()), max(v[0] for v in cvf1.values())
stdmax = max(v[1] for v in cvf1.values()); stdmin = min(v[1] for v in cvf1.values())
auc_min = min(T[m]["roc_auc"] for m in order); auc_max = max(T[m]["roc_auc"] for m in order)
acc_min = min(T[m]["accuracy"] for m in order); acc_max = max(T[m]["accuracy"] for m in order)
fn_min = min(T[m]["fn"] for m in order); fn_max = max(T[m]["fn"] for m in order)
dres = DC["results"]
dcv = [dres[m]["cv_f1"] - dres[m]["cv_f1_full"] for m in order]
dtest = {m: dres[m]["test_f1"] - dres[m]["test_f1_full"] for m in order}
nchg = {m: abs(dres[m]["fn"] - T[m]["fn"]) + abs(dres[m]["fp"] - T[m]["fp"]) for m in order}
lr = list(R["top_lr_coef"].items()); rf = list(R["top_rf_imp"].items()); sp = list(R["top_separating_features"].items())

V = dict(
    NAME=NAME, SECTION=SECTION, ROLL=ROLL, REPO=REPO, SEED=str(R["seed"]),
    N=str(R["n_samples"]), NF=str(R["n_features"]), NMAL=str(R["n_malignant"]), NBEN=str(R["n_benign"]),
    PMAL=f"{R['pct_malignant']:.1f}", PBEN=f"{100 - R['pct_malignant']:.1f}",
    NTR=str(R["n_train"]), NTE=str(R["n_test"]), MTR=str(R["mal_train"]), MTE=str(R["mal_test"]),
    DUMMY=f3(R["dummy_accuracy_test"]),
    BEST=short[best], BACC=f3(b["accuracy"]), BPREC=f3(b["precision"]), BREC=f3(b["recall"]), BF1=f3(b["f1"]), BAUC=f3(b["roc_auc"]),
    BFN=str(b["fn"]), BCVF1="%.3f$\\pm$%.3f" % tuple(cvf1[best]),
    TOR=f"{TS['t_oracle']:.3f}", TSTAR=f"{TS['t_star']:.3f}",
    R0=f3(d0["recall"]), R1=f3(do["recall"]), P0=f3(d0["precision"]), P1=f3(do["precision"]), DP=f"{(d0['precision'] - do['precision']) * 100:.1f}",
    F0=f3(d0["f1"]), F1=f3(do["f1"]), FN0=str(d0["fn"]), FN1=str(do["fn"]), FP0=str(d0["fp"]), FP1=str(do["fp"]),
    RSTAR=f3(ds["recall"]), OOF05=f3(TS["oof_recall_at_05"]), OOFT=f3(TS["oof_recall_at_t"]),
    ONECASE=f"{100 / R['mal_test']:.1f}", FNPCT_MIN=f"{fn_min / R['mal_test'] * 100:.0f}", FNPCT_MAX=f"{fn_max / R['mal_test'] * 100:.0f}",
    NPAIRS=str(R["n_corr_pairs_gt09"]), RRP=f"{R['r_radius_perimeter']:.3f}",
    CVMIN=f3(cvmin), CVMAX=f3(cvmax), STDMIN=f3(stdmin), STDMAX=f3(stdmax),
    AUCMIN=f3(auc_min), AUCMAX=f3(auc_max), ACCMIN=f3(acc_min), ACCMAX=f3(acc_max), FNMIN=str(fn_min), FNMAX=str(fn_max),
    LR1=lr[0][0], LR1V=f"{lr[0][1]:.2f}", LR2=lr[1][0], LR2V=f"{lr[1][1]:.2f}", LR3=lr[2][0], LR3V=f"{lr[2][1]:.2f}",
    RF1=rf[0][0], RF1V=f"{rf[0][1]:.3f}", RF2=rf[1][0], RF2V=f"{rf[1][1]:.3f}", RF3=rf[2][0], RF3V=f"{rf[2][1]:.3f}",
    SP1=sp[0][0], SP1V=f"{sp[0][1]:.2f}",
    NDROP=str(DC["n_dropped"]), DCVMIN=sgn(min(dcv)), DCVMAX=sgn(max(dcv)),
    DLR=sgn(dtest["Logistic Regression"]), DSVM=sgn(dtest["SVM (RBF)"]), DRF=sgn(dtest["Random Forest"]), DGB=sgn(dtest["Gradient Boosting"]),
    NCHGMIN=str(min(nchg.values())), NCHGMAX=str(max(nchg.values())),
    TABLE2=TABLE2, TABLE3=TABLE3, TABLE4=TABLE4,
)

TEX = open("template.tex").read()
for k, v in V.items(): TEX = TEX.replace("@@" + k + "@@", str(v).replace("_", r"\_") if k.startswith(("LR", "RF", "SP")) and k[-1] != "V" else str(v))
assert "@@" not in TEX, [l for l in TEX.splitlines() if "@@" in l][:3]
open("report.tex", "w").write(TEX)
for _ in range(2): subprocess.run(["pdflatex", "-interaction=nonstopmode", "report.tex"], stdout=subprocess.DEVNULL, check=False)
shutil.copy("report.pdf", f"../{ROLL}_A1_Report.pdf")
print("report built ->", f"../{ROLL}_A1_Report.pdf")

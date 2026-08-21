"""
AI Pathology Reimbursement Model — Full Run v3 (Publication Figure Edition)

All figure styling converted to greyscale with no embedded titles.
Titles belong in the LaTeX caption, not in the figure file.
Legends are retained only where necessary to distinguish data series;
single-series plots have no legend.

Run:
    python3 AI_Pathology_Model_paper.py

Outputs are saved to the Model Output folder.
"""

import os, time, itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
from scipy.optimize import differential_evolution

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Model Output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Global publication style ────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":       "serif",
    "font.size":         9,
    "axes.linewidth":    0.8,
    "axes.edgecolor":    "black",
    "xtick.direction":   "out",
    "ytick.direction":   "out",
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "legend.frameon":    True,
    "legend.edgecolor":  "black",
    "legend.framealpha": 1.0,
    "figure.dpi":        150,
})

# Greyscale palette — from black to light grey
GS = {
    "black":      "#000000",
    "dark":       "#2b2b2b",
    "mid_dark":   "#555555",
    "mid":        "#888888",
    "mid_light":  "#aaaaaa",
    "light":      "#cccccc",
    "very_light": "#e8e8e8",
    "white":      "#ffffff",
}

# ── Parameters ───────────────────────────────────────────────────────────────
BASE = {
    "N":              30,
    "alpha":          1.37,
    "phi":            0.25,
    "r_urban":        60.43,
    "V_base":         20_000,
    "C_urban":        350_000,
    "cases_per_FTE":  4_000,
    "r_CAH_medicare": 34.80,
    "medicare_share": 0.60,
    "V_rural":        9_500,
    "delta_HPSA":     0.0,
    "P_AI_cost":      1_500_000,
    "P_rural_AI":     200_000,
    "C_infra":        400_000,
    "R_CAH_cap":      0.645,
    "G_federal":      150_000,
    "discount_rate":  0.05,
    "years":          5,
}

DISTRIBUTIONS = {
    "alpha":          ("triangular", 1.15, 1.37, 1.84),
    "phi":            ("uniform",    0.15, 0.35),
    "N":              ("uniform",    15,   60),
    "r_urban":        ("triangular", 51.0,  60.43, 70.0),
    "V_base":         ("triangular", 12_000, 20_000, 35_000),
    "cases_per_FTE":  ("triangular", 3_000, 4_000, 5_000),
    "C_urban":        ("normal",     350_000, 30_000),
    "r_CAH_medicare": ("triangular", 28.0,  34.80, 42.0),
    "medicare_share": ("uniform",    0.45,  0.75),
    "V_rural":        ("triangular", 6_000, 9_500, 15_000),
    "delta_HPSA":     ("triangular", 0.0,   0.034, 0.10),
    "P_AI_cost":      ("triangular", 500_000,  1_500_000, 3_000_000),
    "P_rural_AI":     ("triangular", 80_000,   200_000,   500_000),
    "C_infra":        ("triangular", 150_000,  400_000,   600_000),
    "R_CAH_cap":      ("uniform",    0.449, 0.90),
    "G_federal":      ("uniform",    50_000, 250_000),
}

GRID = {
    "alpha": [1.15, 1.25, 1.37, 1.50, 1.65, 1.84],
    "phi":   [0.10, 0.15, 0.20, 0.25, 0.30, 0.35],
    "N":     [10, 20, 30, 50, 75, 100],
}

# ── Model equations ──────────────────────────────────────────────────────────
def blended_r_cah(p):
    r_m = float(p["r_CAH_medicare"])
    ms  = float(p["medicare_share"])
    return r_m * ms + r_m * 1.20 * (1 - ms)


def evaluate(p):
    alpha         = float(p["alpha"])
    phi           = float(p["phi"])
    N             = float(p["N"])
    r_urban       = float(p["r_urban"])
    V_base        = float(p["V_base"])
    C_urban       = float(p["C_urban"])
    cases_per_FTE = float(p["cases_per_FTE"])
    V_rural       = float(p["V_rural"])
    delta_HPSA    = float(p["delta_HPSA"])
    P_AI_cost     = float(p["P_AI_cost"])
    P_rural_AI    = float(p["P_rural_AI"])
    C_infra       = float(p["C_infra"])
    R_CAH_cap     = float(p["R_CAH_cap"])
    G_federal     = float(p["G_federal"])

    r_CAH = blended_r_cah(p)

    R             = N * (1.0 - 1.0 / alpha)
    delta_revenue = (alpha - 1) * N * r_urban * V_base

    AI_payment_L1 = phi * delta_revenue
    hospital_gain = (1 - phi) * delta_revenue

    rural_demand       = V_rural
    rural_capacity     = R * cases_per_FTE
    rural_cases_served = min(rural_demand, rural_capacity)
    capacity_binding   = rural_capacity < rural_demand

    I_rural_base = r_CAH * rural_cases_served
    I_rural_full = I_rural_base * (1 + delta_HPSA)
    income_delta = I_rural_full - C_urban

    AI_revenue = AI_payment_L1 + P_rural_AI
    AI_net     = AI_revenue - P_AI_cost

    net_infra = C_infra - (C_infra * R_CAH_cap) - G_federal

    feas_AI     = AI_payment_L1 >= P_AI_cost
    feas_income = I_rural_full  >= C_urban
    feas_infra  = net_infra     <= 0
    feas_all    = feas_AI and feas_income and feas_infra

    obj_hospital    = hospital_gain / 1e6
    obj_pathologist = income_delta  / 1e6
    obj_AI          = AI_net        / 1e6
    strategic_value = obj_hospital + obj_AI + obj_pathologist
    path_nondecreasing = income_delta >= 0

    return {
        "R": R, "R_int": int(np.floor(R)),
        "rural_capacity":     rural_capacity,
        "rural_cases_served": rural_cases_served,
        "capacity_binding":   capacity_binding,
        "r_CAH_blended":      r_CAH,
        "delta_revenue":      delta_revenue,
        "AI_payment_L1":      AI_payment_L1,
        "hospital_gain":      hospital_gain,
        "I_rural_base":       I_rural_base,
        "I_rural_full":       I_rural_full,
        "income_delta":       income_delta,
        "AI_net":             AI_net,
        "AI_revenue":         AI_revenue,
        "net_infra":          net_infra,
        "feas_AI":            feas_AI,
        "feas_income":        feas_income,
        "feas_infra":         feas_infra,
        "feas_all":           feas_all,
        "path_nondecreasing": path_nondecreasing,
        "obj_hospital":       obj_hospital,
        "obj_pathologist":    obj_pathologist,
        "obj_AI":             obj_AI,
        "strategic_value":    strategic_value,
        "obj_pareto":         strategic_value,
    }


def sample_params(rng):
    p = dict(BASE)
    for key, spec in DISTRIBUTIONS.items():
        d, *args = spec
        if d == "uniform":
            p[key] = rng.uniform(args[0], args[1])
        elif d == "triangular":
            p[key] = rng.triangular(args[0], args[1], args[2])
        elif d == "normal":
            p[key] = rng.normal(args[0], args[1])
    return p


# ── Component 1: Scenario Grid ───────────────────────────────────────────────
def run_scenario_grid():
    print("\n" + "─"*60)
    print("Component 1: Scenario Grid  (α × φ × N)")
    print("─"*60)
    t0 = time.time()

    records = []
    for alpha, phi, N in itertools.product(GRID["alpha"], GRID["phi"], GRID["N"]):
        p = dict(BASE); p["alpha"] = alpha; p["phi"] = phi; p["N"] = N
        r = evaluate(p)
        records.append({
            "alpha": alpha, "phi": phi, "N": N,
            "R_reallocated":     round(r["R"], 1),
            "r_CAH_blended":     round(r["r_CAH_blended"], 2),
            "delta_rev_M":       round(r["delta_revenue"] / 1e6, 2),
            "AI_payment_M":      round(r["AI_payment_L1"] / 1e6, 2),
            "hospital_gain_M":   round(r["hospital_gain"] / 1e6, 2),
            "rural_income_k":    round(r["I_rural_full"] / 1e3, 1),
            "rural_capacity":    round(r["rural_capacity"], 0),
            "rural_served":      round(r["rural_cases_served"], 0),
            "capacity_binds":    int(r["capacity_binding"]),
            "income_delta_k":    round(r["income_delta"] / 1e3, 1),
            "AI_net_M":          round(r["AI_net"] / 1e6, 2),
            "net_infra_k":       round(r["net_infra"] / 1e3, 1),
            "feas_AI":           r["feas_AI"],
            "feas_income":       r["feas_income"],
            "feas_infra":        r["feas_infra"],
            "feas_all":          r["feas_all"],
            "path_nondecr":      int(r["path_nondecreasing"]),
            "strategic_value_M": round(r["strategic_value"], 3),
        })

    df = pd.DataFrame(records)
    df.to_csv(os.path.join(OUTPUT_DIR, "scenario_grid.csv"), index=False)

    total = len(df); n_feas = df["feas_all"].sum()
    print(f"  Scenarios: {total}  |  Fully feasible: {n_feas} ({100*n_feas/total:.1f}%)")
    n_bind = int(df["capacity_binds"].sum())
    print(f"  Capacity constraint binds in {n_bind}/{total} scenarios ({100*n_bind/total:.1f}%)")

    alphas = GRID["alpha"]; phis = GRID["phi"]; N_vals = GRID["N"]
    n_cols = 3; n_rows = int(np.ceil(len(N_vals) / n_cols))

    # Greyscale: white = all fail, light grey = 1/3, mid grey = 2/3, dark = fully feasible
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "gs_feas", [GS["very_light"], GS["mid_light"], GS["mid"], GS["dark"]], N=4)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows),
                             constrained_layout=True)
    axes = axes.flatten()

    for idx, N_val in enumerate(N_vals):
        ax = axes[idx]
        sub = df[df["N"] == N_val]
        matrix = np.zeros((len(alphas), len(phis)))
        for i, a in enumerate(alphas):
            for j, ph in enumerate(phis):
                row = sub[(sub["alpha"] == a) & (sub["phi"] == ph)]
                if len(row):
                    r = row.iloc[0]
                    matrix[i, j] = (int(r["feas_infra"]) +
                                    int(r["feas_AI"]) +
                                    int(r["feas_income"]))
        ax.imshow(matrix, vmin=0, vmax=3, cmap=cmap, aspect="auto", origin="lower")
        ax.set_xticks(range(len(phis)))
        ax.set_xticklabels([f"{p:.2f}" for p in phis], fontsize=8)
        ax.set_yticks(range(len(alphas)))
        ax.set_yticklabels([f"{a:.2f}" for a in alphas], fontsize=8)
        ax.set_xlabel(r"$\phi$ (SSC share)", fontsize=9)
        ax.set_ylabel(r"$\alpha$ (efficiency multiplier)", fontsize=9)
        ax.set_title(f"N = {N_val}", fontsize=9)
        for i in range(len(alphas)):
            for j in range(len(phis)):
                row = sub[(sub["alpha"] == alphas[i]) & (sub["phi"] == phis[j])]
                if len(row):
                    val = row.iloc[0]["strategic_value_M"]
                    # white text on dark cells, black on light
                    n_feas_cell = int(row.iloc[0]["feas_infra"]) + int(row.iloc[0]["feas_AI"]) + int(row.iloc[0]["feas_income"])
                    tc = GS["white"] if n_feas_cell >= 2 else GS["black"]
                    ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                            fontsize=6.5, color=tc)

    for k in range(len(N_vals), len(axes)):
        axes[k].set_visible(False)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(0, 3))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes[:len(N_vals)], shrink=0.6, pad=0.02)
    cbar.set_ticks([0, 1, 2, 3])
    cbar.set_ticklabels(["No conditions met", "1 of 3", "2 of 3", "Fully feasible"])
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label("Number of feasibility conditions satisfied", fontsize=8)

    fig.savefig(os.path.join(OUTPUT_DIR, "scenario_heatmap.png"),
                dpi=300, bbox_inches="tight")
    plt.close()

    print("\n  Top 10 fully-feasible scenarios by strategic value ($M):")
    top = (df[df["feas_all"]].sort_values("strategic_value_M", ascending=False).head(10)
           [["alpha","phi","N","strategic_value_M","hospital_gain_M",
             "rural_income_k","income_delta_k","AI_net_M","capacity_binds"]])
    if len(top):
        print(top.to_string(index=False))
    print(f"\n  Saved: scenario_grid.csv, scenario_heatmap.png  [{time.time()-t0:.1f}s]")


# ── Component 2: Optimizer ───────────────────────────────────────────────────
def run_optimizer():
    print("\n" + "─"*60)
    print("Component 2: Optimizer  (breakeven + strategic-value frontier)")
    print("─"*60)
    t0 = time.time()

    alpha_break_AI = 1 + BASE["P_AI_cost"] / (
        BASE["phi"] * BASE["N"] * BASE["r_urban"] * BASE["V_base"])
    r_cah_base    = blended_r_cah(BASE)
    v_rural_break = BASE["C_urban"] / (r_cah_base * (1 + BASE["delta_HPSA"]))
    R_base        = BASE["N"] * (1 - 1.0 / BASE["alpha"])
    capacity_base = R_base * BASE["cases_per_FTE"]
    r_cap_break   = 1 - BASE["G_federal"] / BASE["C_infra"]

    print(f"\n  Min α for AI financing: α ≥ {alpha_break_AI:.3f}  "
          f"(base={BASE['alpha']}, margin={BASE['alpha']-alpha_break_AI:.3f})")
    print(f"  Min rural cases for income parity: {v_rural_break:,.0f}  "
          f"(base demand={BASE['V_rural']:,}, capacity={capacity_base:,.0f})")
    print(f"  Min R_CAH_cap for infra: {r_cap_break:.3f}  (base={BASE['R_CAH_cap']})")

    breakeven_df = pd.DataFrame([
        {"condition": "AI financing",  "parameter": "alpha",
         "breakeven_value": round(alpha_break_AI, 4), "base_value": BASE["alpha"],
         "margin_pct": round((BASE["alpha"]/alpha_break_AI - 1)*100, 1)},
        {"condition": "Income parity", "parameter": "V_rural",
         "breakeven_value": round(v_rural_break, 0), "base_value": BASE["V_rural"],
         "margin_pct": round((BASE["V_rural"]/v_rural_break - 1)*100, 1)},
        {"condition": "Infrastructure","parameter": "R_CAH_cap",
         "breakeven_value": round(r_cap_break, 4), "base_value": BASE["R_CAH_cap"],
         "margin_pct": round((BASE["R_CAH_cap"]/r_cap_break - 1)*100, 1)},
    ])
    breakeven_df.to_csv(os.path.join(OUTPUT_DIR, "breakeven_analysis.csv"), index=False)

    FULL_BOUNDS = {
        "alpha":   (1.15, 1.84),
        "phi":     (0.05, 0.35),
        "N":       (5.0, 100.0),
        "V_rural": (1_000.0, 20_000.0),
    }

    def solve(target, active):
        bounds = [FULL_BOUNDS[v] for v in active]
        def objective(xz):
            p = dict(BASE)
            for v, val in zip(active, xz):
                p[v] = val
            r = evaluate(p)
            penalty = 0.0
            if not r["feas_AI"]:
                penalty += abs(r["AI_payment_L1"] - p["P_AI_cost"]) / 1e6 * 10
            if not r["feas_income"]:
                penalty += abs(r["income_delta"]) / 1e6 * 10
            if not r["feas_infra"]:
                penalty += abs(r["net_infra"]) / 1e6 * 5
            return -r[target] + penalty
        res = differential_evolution(objective, bounds, seed=42,
                                     maxiter=600, tol=1e-8, popsize=20,
                                     mutation=(0.5, 1.5), recombination=0.9, workers=1)
        p = dict(BASE)
        for v, val in zip(active, res.x):
            p[v] = val
        return p, evaluate(p)

    ALL_VARS = ["alpha", "phi", "N", "V_rural"]
    results = []
    for target, active, label in [
            ("obj_hospital",    ALL_VARS,                   "Maximise hospital gain"),
            ("obj_pathologist", ["alpha", "N", "V_rural"],  "Maximise pathologist income"),
            ("strategic_value", ALL_VARS,                   "Maximise total strategic value")]:
        print(f"\n  Optimising: {label}")
        p, r = solve(target, active)
        print(f"    α*={p['alpha']:.3f}  φ*={p['phi']:.3f}  "
              f"N*={p['N']:.0f}  V_rural*={p['V_rural']:.0f}  "
              f"served={r['rural_cases_served']:.0f}")
        print(f"    Hospital=${r['hospital_gain']/1e6:.2f}M  "
              f"Path Δ=${r['income_delta']/1e3:.0f}k  "
              f"AI net=${r['AI_net']/1e6:.2f}M  Feasible={r['feas_all']}")
        results.append({
            "objective":       label,
            "free_vars":       "|".join(active),
            "alpha_star":      round(p["alpha"], 4),
            "phi_star":        round(p["phi"], 4),
            "N_star":          round(p["N"], 1),
            "V_rural_star":    round(p["V_rural"], 0),
            "rural_served":    round(r["rural_cases_served"], 0),
            "hospital_gain_M": round(r["hospital_gain"] / 1e6, 3),
            "income_delta_k":  round(r["income_delta"] / 1e3, 1),
            "AI_net_M":        round(r["AI_net"] / 1e6, 3),
            "strategic_value": round(r["strategic_value"], 3),
            "feas_all":        r["feas_all"],
        })

    df_opt = pd.DataFrame(results)
    df_opt.to_csv(os.path.join(OUTPUT_DIR, "optimizer_results.csv"), index=False)

    # ── Figure: two-panel trade-off plots ──────────────────────────────────
    # Line styles and markers for greyscale differentiation
    alpha_sweep  = [1.15, 1.25, 1.37, 1.50, 1.84]
    line_styles  = ["-", "--", "-.", ":", (0,(3,1,1,1))]
    markers      = ["o", "s", "^", "D", "v"]
    grey_levels  = [GS["black"], GS["dark"], GS["mid_dark"], GS["mid"], GS["mid_light"]]
    phi_sweep    = np.linspace(0.05, 0.35, 100)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

    # Panel A: hospital gain vs pathologist income delta across alpha levels
    ax = axes[0]
    for alpha_val, ls, mk, col in zip(alpha_sweep, line_styles, markers, grey_levels):
        hv, pv, fv = [], [], []
        for ph in phi_sweep:
            p2 = dict(BASE); p2["alpha"] = alpha_val; p2["phi"] = ph
            r2 = evaluate(p2)
            hv.append(r2["hospital_gain"] / 1e6)
            pv.append(r2["income_delta"]  / 1e3)
            fv.append(r2["feas_all"])
        hv = np.array(hv); pv = np.array(pv); fv = np.array(fv)
        ax.plot(hv, pv, color=col, lw=1.5, ls=ls,
                label=f"\u03b1 = {alpha_val}")
        if fv.any():
            ax.scatter(hv[fv], pv[fv], color=col, marker=mk, s=25, zorder=5)

    ax.axhline(0, color=GS["black"], lw=1.0, ls="--", alpha=0.7,
               label="Income parity threshold")
    ax.set_xlabel("Hospital net gain ($M)", fontsize=9)
    ax.set_ylabel("Pathologist income delta ($k)", fontsize=9)
    ax.legend(fontsize=7, loc="lower right", title=r"$\alpha$ level")

    # Panel B: all three outcomes vs phi
    ax2 = axes[1]
    phi_fine = np.linspace(0.05, 0.35, 200)
    hv2, av2, pv2, fv2 = [], [], [], []
    for ph in phi_fine:
        p2 = dict(BASE); p2["phi"] = ph
        r2 = evaluate(p2)
        hv2.append(r2["hospital_gain"] / 1e6)
        av2.append(r2["AI_net"]        / 1e6)
        pv2.append(r2["income_delta"]  / 1e3)
        fv2.append(r2["feas_all"])

    ax2.plot(phi_fine, hv2, color=GS["black"],    lw=2,   ls="-",
             label="Hospital gain ($M)")
    ax2.plot(phi_fine, av2, color=GS["mid_dark"], lw=2,   ls="--",
             label="AI company net ($M)")
    ax2.plot(phi_fine, [v/100 for v in pv2], color=GS["mid"], lw=1.5, ls="-.",
             label="Pathologist delta ($100k)")

    feas_phi = phi_fine[np.array(fv2)]
    if len(feas_phi) > 1:
        ax2.axvspan(feas_phi.min(), feas_phi.max(), alpha=0.12,
                    color=GS["mid"], label="Jointly feasible \u03c6 range")

    ax2.axhline(0, color=GS["mid_light"], lw=0.8, ls=":")
    ax2.set_xlabel(r"$\phi$ (SSC share to AI company)", fontsize=9)
    ax2.set_ylabel("Outcome ($M  or  $100k)", fontsize=9)
    ax2.legend(fontsize=7)

    ax.text(0.04, 0.97, "(a)", transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="top")
    ax2.text(0.04, 0.97, "(b)", transform=ax2.transAxes,
             fontsize=9, fontweight="bold", va="top")

    fig.savefig(os.path.join(OUTPUT_DIR, "optimizer_frontier.png"),
                dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\n  Saved: optimizer_results.csv, breakeven_analysis.csv, "
          f"optimizer_frontier.png  [{time.time()-t0:.1f}s]")


# ── Component 3: Sensitivity ─────────────────────────────────────────────────
def run_sensitivity():
    print("\n" + "─"*60)
    print("Component 3: Sensitivity  (tornado chart)")
    print("─"*60)
    t0 = time.time()

    N_SAMPLES = 10_000
    rng = np.random.default_rng(42)

    def dist_pct(spec, lo=0.10, hi=0.90):
        d, *args = spec
        if d == "uniform":
            s = rng.uniform(args[0], args[1], N_SAMPLES)
        elif d == "triangular":
            s = rng.triangular(args[0], args[1], args[2], N_SAMPLES)
        elif d == "normal":
            s = rng.normal(args[0], args[1], N_SAMPLES)
        else:
            s = np.full(N_SAMPLES, args[0])
        return float(np.percentile(s, lo*100)), float(np.percentile(s, hi*100))

    base_r = evaluate(BASE)
    targets = {
        "Strategic value ($M)": "strategic_value",
        "Hospital gain ($M)":   "obj_hospital",
        "AI net ($M)":          "obj_AI",
        "Pathologist income ($M)": "obj_pathologist",
    }
    PARAM_LABELS = {
        "alpha":          r"$\alpha$ (efficiency multiplier)",
        "phi":            r"$\phi$ (SSC share)",
        "N":              "N (pathologist FTEs)",
        "r_urban":        r"$r_{\mathrm{urban}}$ (Medicare rate, office)",
        "V_base":         r"$V_{\mathrm{base}}$ (billable units per FTE)",
        "cases_per_FTE":  "Cases per FTE (sign-outs)",
        "C_urban":        r"$C_{\mathrm{urban}}$ (urban salary)",
        "r_CAH_medicare": r"$r_{\mathrm{Medicare}}$ (CAH facility rate)",
        "medicare_share": "Medicare payer share",
        "V_rural":        r"$V_{\mathrm{rural}}$ (rural demand)",
        "delta_HPSA":     r"$\delta_{\mathrm{HPSA}}$ (shortage bonus)",
        "P_AI_cost":      r"$P_{\mathrm{AI}}$ (platform cost)",
        "P_rural_AI":     r"$P_{\mathrm{rural,AI}}$ (rural deployment fee)",
        "C_infra":        r"$C_{\mathrm{infra}}$ (infrastructure cost)",
        "R_CAH_cap":      r"$R_{\mathrm{CAH,cap}}$ (capital reimbursement fraction)",
        "G_federal":      r"$G_{\mathrm{federal}}$ (federal grants)",
    }

    records = []
    for param, spec in DISTRIBUTIONS.items():
        lo_val, hi_val = dist_pct(spec)
        row = {"parameter": param, "lo_input": lo_val, "hi_input": hi_val}
        for label, key in targets.items():
            p_lo = dict(BASE); p_lo[param] = lo_val
            p_hi = dict(BASE); p_hi[param] = hi_val
            lo_out   = evaluate(p_lo)[key]
            hi_out   = evaluate(p_hi)[key]
            base_out = base_r[key]
            row[f"{label}_lo"]    = round(lo_out,   4)
            row[f"{label}_hi"]    = round(hi_out,   4)
            row[f"{label}_base"]  = round(base_out, 4)
            row[f"{label}_swing"] = round(abs(hi_out - lo_out), 4)
        records.append(row)

    df_sens = pd.DataFrame(records)
    df_sens.to_csv(os.path.join(OUTPUT_DIR, "sensitivity_results.csv"), index=False)

    panel_labels = ["(a)", "(b)", "(c)", "(d)"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 11), constrained_layout=True)
    axes = axes.flatten()

    for ax_idx, (label, key) in enumerate(targets.items()):
        ax = axes[ax_idx]
        swing_col = f"{label}_swing"
        lo_col    = f"{label}_lo"
        hi_col    = f"{label}_hi"
        base_val  = base_r[key]

        sub = (df_sens[["parameter", lo_col, hi_col, swing_col]]
               .sort_values(swing_col, ascending=True))
        params = [PARAM_LABELS.get(p, p) for p in sub["parameter"]]
        y_pos  = np.arange(len(params))
        lows   = sub[lo_col].values
        highs  = sub[hi_col].values

        for i in range(len(params)):
            lo = lows[i]; hi = highs[i]
            left  = min(lo, hi); right = max(lo, hi)
            # Dark bar = direction that increases outcome; light = decreases
            col_left  = GS["mid_light"] if lo < base_val else GS["dark"]
            col_right = GS["dark"]      if hi > base_val else GS["mid_light"]
            ax.barh(y_pos[i], left  - base_val, left=base_val,
                    color=col_left,  height=0.6, alpha=0.9, edgecolor="none")
            ax.barh(y_pos[i], right - base_val, left=base_val,
                    color=col_right, height=0.6, alpha=0.9, edgecolor="none")

        ax.axvline(base_val, color=GS["black"], lw=1.2, zorder=5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(params, fontsize=7)
        ax.set_xlabel(label, fontsize=9)
        ax.legend(
            handles=[
                Patch(facecolor=GS["dark"],      alpha=0.9, label="Increases outcome"),
                Patch(facecolor=GS["mid_light"], alpha=0.9, label="Decreases outcome"),
            ],
            fontsize=7, loc="lower right"
        )
        ax.text(0.02, 0.98, panel_labels[ax_idx], transform=ax.transAxes,
                fontsize=9, fontweight="bold", va="top")

    fig.savefig(os.path.join(OUTPUT_DIR, "tornado_chart.png"),
                dpi=300, bbox_inches="tight")
    plt.close()

    print("  Top 5 parameters by strategic-value swing:")
    top5 = df_sens.sort_values("Strategic value ($M)_swing", ascending=False).head(5)
    for _, row in top5.iterrows():
        print(f"    {PARAM_LABELS.get(row['parameter'], row['parameter']):<45} "
              f"swing={row['Strategic value ($M)_swing']:.3f}")

    # Infrastructure feasibility heatmap
    r_cap_vals   = np.linspace(0.30, 0.95, 50)
    c_infra_vals = np.linspace(100_000, 700_000, 50)
    infra_matrix = np.zeros((len(c_infra_vals), len(r_cap_vals)))
    for i, ci in enumerate(c_infra_vals):
        for j, rc in enumerate(r_cap_vals):
            p2 = dict(BASE); p2["C_infra"] = ci; p2["R_CAH_cap"] = rc
            infra_matrix[i, j] = 1 if evaluate(p2)["feas_infra"] else 0

    fig2, ax2 = plt.subplots(figsize=(7, 5), constrained_layout=True)
    cmap_infra = mcolors.LinearSegmentedColormap.from_list(
        "infra_gs", [GS["very_light"], GS["dark"]])
    im = ax2.imshow(infra_matrix, origin="lower", aspect="auto", cmap=cmap_infra,
                    extent=[r_cap_vals[0], r_cap_vals[-1],
                            c_infra_vals[0]/1e3, c_infra_vals[-1]/1e3])
    ax2.axvline(BASE["R_CAH_cap"], color=GS["black"], lw=1.5, ls="--",
                label=f"Base $R_{{\\mathrm{{CAH,cap}}}}$ = {BASE['R_CAH_cap']}")
    ax2.axhline(BASE["C_infra"]/1e3, color=GS["black"], lw=1.5, ls=":",
                label=f"Base $C_{{\\mathrm{{infra}}}}$ = \${BASE['C_infra']/1e3:.0f}k")
    ax2.set_xlabel(r"$R_{\mathrm{CAH,cap}}$ (CAH capital reimbursement fraction)",
                   fontsize=9)
    ax2.set_ylabel(r"$C_{\mathrm{infra}}$ — infrastructure cost (\$k)", fontsize=9)
    ax2.legend(fontsize=8, loc="upper left")
    cb = plt.colorbar(im, ax=ax2, shrink=0.8)
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["Infeasible", "Feasible"])
    cb.ax.tick_params(labelsize=8)

    fig2.savefig(os.path.join(OUTPUT_DIR, "infra_feasibility_heatmap.png"),
                 dpi=300, bbox_inches="tight")
    plt.close()

    print(f"  Saved: sensitivity_results.csv, tornado_chart.png, "
          f"infra_feasibility_heatmap.png  [{time.time()-t0:.1f}s]")


# ── Component 4: Monte Carlo ─────────────────────────────────────────────────
def run_monte_carlo():
    print("\n" + "─"*60)
    print("Component 4: Monte Carlo  (50,000 runs)")
    print("─"*60)
    t0 = time.time()

    N_RUNS = 50_000
    rng    = np.random.default_rng(42)
    print(f"  Running {N_RUNS:,} simulations...")

    records = []
    for _ in range(N_RUNS):
        p = sample_params(rng)
        r = evaluate(p)
        records.append({
            "alpha":          p["alpha"],
            "phi":            p["phi"],
            "N":              p["N"],
            "r_urban":        p["r_urban"],
            "V_base":         p["V_base"],
            "r_CAH_medicare": p["r_CAH_medicare"],
            "medicare_share": p["medicare_share"],
            "r_CAH_blended":  r["r_CAH_blended"],
            "V_rural":        p["V_rural"],
            "cases_per_FTE":  p["cases_per_FTE"],
            "rural_capacity": r["rural_capacity"],
            "rural_served":   r["rural_cases_served"],
            "capacity_binds": int(r["capacity_binding"]),
            "delta_rev_M":    r["delta_revenue"] / 1e6,
            "AI_pay_M":       r["AI_payment_L1"] / 1e6,
            "hosp_gain_M":    r["hospital_gain"]  / 1e6,
            "path_inc_k":     r["I_rural_full"]   / 1e3,
            "inc_delta_k":    r["income_delta"]   / 1e3,
            "AI_net_M":       r["AI_net"]          / 1e6,
            "net_infra_k":    r["net_infra"]       / 1e3,
            "strategic_value": r["strategic_value"],
            "feas_AI":        int(r["feas_AI"]),
            "feas_income":    int(r["feas_income"]),
            "feas_infra":     int(r["feas_infra"]),
            "feas_all":       int(r["feas_all"]),
        })

    df = pd.DataFrame(records)
    df.to_csv(os.path.join(OUTPUT_DIR, "monte_carlo_results.csv"), index=False)

    feas_rate = df["feas_all"].mean() * 100
    print(f"  Feasibility: {feas_rate:.1f}%  |  "
          f"AI:{df['feas_AI'].mean()*100:.1f}%  "
          f"Income:{df['feas_income'].mean()*100:.1f}%  "
          f"Infra:{df['feas_infra'].mean()*100:.1f}%")
    print(f"  Capacity binds in {df['capacity_binds'].mean()*100:.1f}% of runs  |  "
          f"Pathologist income non-decreasing in {(df['inc_delta_k']>=0).mean()*100:.1f}%")

    # Summary table
    pctiles = [5, 10, 25, 50, 75, 90, 95]
    output_cols = {
        "delta_rev_M":     "Incremental urban revenue ($M)",
        "AI_pay_M":        "AI company SSC payment ($M)",
        "hosp_gain_M":     "Hospital net gain ($M)",
        "path_inc_k":      "Pathologist rural income ($k)",
        "inc_delta_k":     "Pathologist income delta ($k)",
        "AI_net_M":        "AI company net ($M)",
        "net_infra_k":     "Net infrastructure cost ($k)",
        "r_CAH_blended":   "Blended r_CAH ($/case)",
        "strategic_value": "Strategic value ($M)",
    }
    lines = [
        "Monte Carlo Summary — AI Pathology Reimbursement Model",
        f"N={N_RUNS:,}  |  Feasibility: {feas_rate:.1f}%",
        "Alpha: triangular(1.15, 1.37, 1.84) — Steiner 2020, Bogaerts 2024, Cantley 2024",
        "Medicare payer mix: uniform(0.45, 0.75) — blended r_CAH computed per run",
        "="*70,
        f"{'Output':<40} " + " ".join(f"P{p:02d}" for p in pctiles),
        "-"*70,
    ]
    for col, label in output_cols.items():
        vals = [np.percentile(df[col], p) for p in pctiles]
        lines.append(f"{label:<40} " + " ".join(f"{v:6.1f}" for v in vals))

    summary = "\n".join(lines)
    print("\n" + summary)
    with open(os.path.join(OUTPUT_DIR, "monte_carlo_summary.txt"), "w") as f:
        f.write(summary)

    # Output distribution figure — 6 panels, greyscale histograms
    plot_cols = [
        ("hosp_gain_M",    "Hospital net gain ($M)"),
        ("AI_net_M",       "AI company net ($M)"),
        ("inc_delta_k",    "Pathologist income delta ($k)"),
        ("strategic_value","Strategic value ($M)"),
        ("delta_rev_M",    "Incremental urban revenue ($M)"),
        ("net_infra_k",    "Net infrastructure cost ($k)"),
    ]
    panel_labels = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    axes = axes.flatten()
    for idx, (col, label) in enumerate(plot_cols):
        ax = axes[idx]
        data = df[col]
        ax.hist(data, bins=80, color=GS["mid"], alpha=0.85,
                edgecolor="none", density=True)
        for pct, ls, lw in [(5, ":", 0.9), (50, "-", 1.2), (95, ":", 0.9)]:
            v = np.percentile(data, pct)
            ax.axvline(v, color=GS["black"], lw=lw, ls=ls)
            ax.text(v, ax.get_ylim()[1]*0.03, f"P{pct}\n{v:.1f}",
                    fontsize=6, ha="center", va="bottom", color=GS["black"])
        ax.axvline(0, color=GS["black"], lw=0.8, ls="--", alpha=0.6)
        ax.set_xlabel(label, fontsize=8)
        ax.set_ylabel("Density", fontsize=8)
        ax.text(0.03, 0.97, panel_labels[idx], transform=ax.transAxes,
                fontsize=9, fontweight="bold", va="top")
        ax.text(0.97, 0.97,
                f"mean={data.mean():.1f}\nstd={data.std():.1f}",
                transform=ax.transAxes, fontsize=7, ha="right", va="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor=GS["white"],
                          edgecolor=GS["mid_light"], alpha=0.9))

    fig.savefig(os.path.join(OUTPUT_DIR, "monte_carlo_distributions.png"),
                dpi=300, bbox_inches="tight")
    plt.close()

    # Conditional distributions: all runs vs feasible-only subset
    feas_df = df[df["feas_all"] == 1]
    fig2, axes2 = plt.subplots(1, 3, figsize=(11, 3.5), constrained_layout=True)
    cond_labels = ["(a)", "(b)", "(c)"]
    param_xlabels = [r"$\alpha$", r"$\phi$", "N"]
    for idx, (ax2, (param, lab)) in enumerate(
            zip(axes2, [("alpha", r"$\alpha$"),
                        ("phi",   r"$\phi$"),
                        ("N",     "N")])):
        ax2.hist(df[param], bins=40, alpha=0.55, color=GS["mid_light"],
                 label="All runs", density=True, edgecolor="none")
        if len(feas_df) > 10:
            ax2.hist(feas_df[param], bins=40, alpha=0.75, color=GS["dark"],
                     label="Feasible subset", density=True,
                     histtype="step", linewidth=1.2)
        ax2.set_xlabel(lab, fontsize=9)
        ax2.set_ylabel("Density", fontsize=8)
        ax2.legend(fontsize=7)
        ax2.text(0.04, 0.97, cond_labels[idx], transform=ax2.transAxes,
                 fontsize=9, fontweight="bold", va="top")

    if len(feas_df) > 10:
        print(f"\n  Feasible subset ({len(feas_df):,} runs):")
        print(f"    Median α={feas_df['alpha'].median():.3f}  "
              f"φ={feas_df['phi'].median():.3f}  "
              f"N={feas_df['N'].median():.0f}  "
              f"r_CAH=${feas_df['r_CAH_blended'].median():.2f}")

    fig2.savefig(os.path.join(OUTPUT_DIR, "monte_carlo_conditional.png"),
                 dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\n  Saved: monte_carlo_results.csv, monte_carlo_summary.txt, "
          f"monte_carlo_distributions.png, monte_carlo_conditional.png  "
          f"[{time.time()-t0:.1f}s]")


# ── Component 5: NPV ─────────────────────────────────────────────────────────
def run_npv():
    print("\n" + "─"*60)
    print("Component 5: NPV Analysis  (5-year, 5% discount rate)")
    print("─"*60)
    t0 = time.time()

    DISCOUNT = BASE["discount_rate"]
    YEARS    = BASE["years"]
    r        = evaluate(BASE)

    def npv(annual_cashflow, upfront_cost, discount=DISCOUNT, years=YEARS):
        pv = sum(annual_cashflow / (1 + discount)**t for t in range(1, years + 1))
        return pv - upfront_cost

    hosp_upfront = BASE["C_infra"] * (1 - BASE["R_CAH_cap"]) - BASE["G_federal"]
    hosp_annual  = r["hospital_gain"]
    hosp_npv     = npv(hosp_annual, max(hosp_upfront, 0))

    ai_upfront = 0.0
    ai_annual  = r["AI_payment_L1"] + BASE["P_rural_AI"] - BASE["P_AI_cost"]
    ai_npv     = npv(ai_annual, ai_upfront)

    path_annual = r["income_delta"]
    path_npv    = npv(path_annual, 0)

    print(f"\n  Base case 5-year NPV (discount rate={DISCOUNT*100:.0f}%):")
    print(f"    Hospital NPV    : ${hosp_npv/1e6:.2f}M")
    print(f"    AI company NPV  : ${ai_npv/1e6:.2f}M")
    print(f"    Pathologist NPV : ${path_npv/1e3:.0f}k")
    print(f"    Joint NPV       : ${(hosp_npv + ai_npv)/1e6:.2f}M")

    discount_rates = [0.03, 0.05, 0.07, 0.10]
    horizons       = [3, 5, 7, 10]

    npv_records = []
    for dr in discount_rates:
        for yr in horizons:
            hn = npv(hosp_annual, max(hosp_upfront, 0), dr, yr)
            an = npv(ai_annual,   ai_upfront,            dr, yr)
            pn = npv(path_annual, 0,                     dr, yr)
            npv_records.append({
                "discount_rate":      dr, "years": yr,
                "hospital_npv_M":     round(hn / 1e6, 2),
                "ai_npv_M":           round(an / 1e6, 2),
                "pathologist_npv_k":  round(pn / 1e3, 0),
                "joint_npv_M":        round((hn + an) / 1e6, 2),
                "hospital_positive":  hn > 0,
                "ai_positive":        an > 0,
                "all_positive":       hn > 0 and an > 0 and pn > 0,
            })

    df_npv = pd.DataFrame(npv_records)
    df_npv.to_csv(os.path.join(OUTPUT_DIR, "npv_analysis.csv"), index=False)

    # Heatmap: greyscale, no embedded title
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    panel_labels = ["(a) Hospital NPV ($M)",
                    "(b) AI company NPV ($M)",
                    "(c) Joint NPV ($M)"]
    for ax_idx, (col, plabel) in enumerate([
        ("hospital_npv_M", panel_labels[0]),
        ("ai_npv_M",       panel_labels[1]),
        ("joint_npv_M",    panel_labels[2]),
    ]):
        pivot = df_npv.pivot(index="discount_rate", columns="years", values=col)
        vmin  = pivot.values.min(); vmax = pivot.values.max()
        cmap_npv = mcolors.LinearSegmentedColormap.from_list(
            "npv_gs", [GS["very_light"], GS["dark"]])
        im = axes[ax_idx].imshow(pivot.values, cmap=cmap_npv, aspect="auto",
                                  origin="lower", vmin=vmin, vmax=vmax)
        axes[ax_idx].set_xticks(range(len(horizons)))
        axes[ax_idx].set_xticklabels([f"{y}yr" for y in horizons])
        axes[ax_idx].set_yticks(range(len(discount_rates)))
        axes[ax_idx].set_yticklabels([f"{d*100:.0f}%" for d in discount_rates])
        axes[ax_idx].set_xlabel("Time horizon", fontsize=9)
        axes[ax_idx].set_ylabel("Discount rate", fontsize=9)
        axes[ax_idx].set_title(plabel, fontsize=9)
        cb = plt.colorbar(im, ax=axes[ax_idx], shrink=0.85)
        cb.ax.tick_params(labelsize=8)
        for i in range(len(discount_rates)):
            for j in range(len(horizons)):
                tc = GS["white"] if pivot.values[i,j] > (vmin + 0.6*(vmax-vmin)) else GS["black"]
                axes[ax_idx].text(j, i, f"{pivot.values[i,j]:.1f}",
                                   ha="center", va="center", fontsize=8, color=tc)

    fig.savefig(os.path.join(OUTPUT_DIR, "npv_analysis.png"),
                dpi=300, bbox_inches="tight")
    plt.close()

    # Cumulative cashflow — two series, greyscale lines
    fig2, ax2 = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    t_vals = np.arange(0, YEARS + 1)
    line_specs = [
        ("Hospital",   hosp_annual, max(hosp_upfront, 0), GS["black"],    "-",  "o"),
        ("AI company", ai_annual,   ai_upfront,           GS["mid_dark"], "--", "s"),
    ]
    for party, annual, upfront, col, ls, mk in line_specs:
        cum = [-upfront] + [
            -upfront + sum(annual / (1 + DISCOUNT)**t for t in range(1, yr + 1))
            for yr in range(1, YEARS + 1)
        ]
        ax2.plot(t_vals, [c / 1e6 for c in cum], color=col, lw=2.2,
                 ls=ls, label=party)
        ax2.scatter(t_vals, [c / 1e6 for c in cum], color=col,
                    marker=mk, s=40, zorder=5)

    ax2.axhline(0, color=GS["mid_light"], lw=0.8, ls=":")
    ax2.set_xlabel("Year", fontsize=9)
    ax2.set_ylabel("Cumulative discounted cashflow ($M)", fontsize=9)
    ax2.set_xticks(t_vals)
    ax2.legend(fontsize=8)

    fig2.savefig(os.path.join(OUTPUT_DIR, "npv_cumulative.png"),
                 dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\n  Saved: npv_analysis.csv, npv_analysis.png, "
          f"npv_cumulative.png  [{time.time()-t0:.1f}s]")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    t_total = time.time()
    print("=" * 60)
    print("AI Pathology Reimbursement Model — Full Run  v3 (Publication)")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 60)

    run_scenario_grid()
    run_optimizer()
    run_sensitivity()
    run_monte_carlo()
    run_npv()

    print("\n" + "=" * 60)
    print(f"Complete in {time.time()-t_total:.1f}s")
    print(f"\nOutputs saved to: {OUTPUT_DIR}")
    print("  scenario_grid.csv / scenario_heatmap.png")
    print("  optimizer_results.csv / breakeven_analysis.csv / optimizer_frontier.png")
    print("  sensitivity_results.csv / tornado_chart.png / infra_feasibility_heatmap.png")
    print("  monte_carlo_results.csv / monte_carlo_summary.txt")
    print("  monte_carlo_distributions.png / monte_carlo_conditional.png")
    print("  npv_analysis.csv / npv_analysis.png / npv_cumulative.png")
    print("=" * 60)
"""
BusPath model, revision v6 (third independent review).

Changes relative to v5 (model_v5.py, outputs in "Model Output v5"):
  * Negotiated-contract feasibility: for every Monte Carlo draw the analytical
    interval [phi_min, phi_max] is computed and feasibility means that SOME
    revenue share within the contract bounds satisfies all conditions. The v5
    random-contract feasibility (phi sampled) is kept as the comparator.
  * Break-even task-level speed-up with unlimited demand reported at phi = 0.25 and
    at the 0.35 ceiling.
  * Share of accessions processed by the AI (f_proc) separated from the share of
    working time it applies to (f_ai); default f_proc = f_ai (v5 behaviour).
  * Upper bound on CAH NPV (Proposition 1, docs/derivations.md section 7).
  * One-at-a-time feasibility frontier (minimum hub size vs s, P_AI, g, alpha, f).

v5 header follows.

Changes relative to v4 (archived in revision/archive_v4/):
  * Urban demand is allocated ANNUALLY: x_u,t = min(K - x_r, N c [(1+g)^t - 1]).
    v4 capped a discount-weighted average demand, i.e. min(K, E[D]) instead of
    E[min(K, D)], which let later-year demand fill earlier-year idle capacity.
  * All revenue, vendor payments, costs and NPVs are computed from annual flows.
    Vendor financing is reported both as contract-period (PV) break-even and as
    annual cost coverage in every year.
  * Vendor cost may be fixed, variable or mixed: C_AI,t = F + v Q_t, with Q_t the
    AI-processed volume (baseline + incremental cases in the AI-applicable share).
    Without vendor cost data the split is a structural sensitivity, calibrated so
    that total cost at the reference hub equals the v4 fixed cost.
  * Rural demand coverage x_r / V_rural is reported; joint feasibility with full
    coverage is reported separately from economic feasibility.
  * CAH infrastructure is split into scanner and IT/integration components;
    number of participating CAHs is explicit; grant follows USDA DLT terms with an
    award probability calibrated to FY2020 award data; grant-funded capital can
    reduce the Medicare depreciable basis.
  * Additional measures: economic-surplus NPV (redeployed pathologist time valued at
    compensation) and displacement NPV (rural revenue transferred from an existing
    provider rather than incremental to the health system).

See docs/derivations.md.
"""
import os, time, itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
from scipy.optimize import differential_evolution, NonlinearConstraint, brentq
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(HERE, "outputs")

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.linewidth": 0.8,
    "axes.edgecolor": "black", "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.width": 0.8, "ytick.major.width": 0.8, "legend.frameon": True,
    "legend.edgecolor": "black", "legend.framealpha": 1.0, "figure.dpi": 150,
})
GS = {"black": "#000000", "dark": "#2b2b2b", "mid_dark": "#555555", "mid": "#888888",
      "mid_light": "#aaaaaa", "light": "#cccccc", "very_light": "#e8e8e8", "white": "#ffffff"}

SEED = 42
N_MC = 50_000
PHI_LO, PHI_HI = 0.05, 0.35          # contract bounds for phi (deterministic analyses)
PHI_LO_MC = 0.15                     # lower bound of the Monte Carlo phi range (reported alongside PHI_LO)

# USDA DLT FY2020 awards (USDA OIG Audit 09601-0001-24, Fig. 1: 117 and 86 awards);
# applications 276 and 534 per USDA DLT webinar (2021), as supplied by the authors.
GRANT_P_POOLED = (117 + 86) / (276 + 534)       # 0.2506
GRANT_P_WINDOWS = (86 / 534, 117 / 276)         # 0.161, 0.424

# ── Parameters ───────────────────────────────────────────────────────────────
# Classes (docs/parameter_evidence.md): E empirical, D derived, C contract design,
# A modelling assumption, S structural sensitivity / scenario.
BASE = {
    # workforce / AI
    "N":               30,        # A  urban pathologist FTEs (integer)
    "alpha":           1.37,      # D/A task-level speed-up on AI-applicable work
    "f_ai":            0.50,      # A  share of sign-out workload the AI applies to
    "f_proc":          None,      # S  share of accessions processed by the AI (None = f_ai)
    "cases_per_FTE":   3_300,     # E  pre-AI surgical cases / FTE / yr (Ho 2014)
    "s_per_case":      5.0,       # A  (unsupported) billable professional services / accession
    # demand
    "g_growth":        0.025,     # E  annual accession growth (Ho 2014)
    "theta":           None,      # S  override: constant absorbable share of N*c (inf = unlimited)
    "V_rural":         9_500,     # A  rural demand, cases / yr
    # prices
    "r_prof":          34.80,     # D  Medicare PFS professional rate, $ / service (CMS CY2019)
    "r_urban_global":  60.43,     # S  office-setting rate (optimistic scenario)
    "urban_rate_basis": "professional",
    "m_urban":         0.45,      # A  Medicare share of incremental urban services
    "medicare_share":  0.2922,    # E  CAH Medicare share (Flex 2023 OP payer mix)
    "k_nonmed":        1.20,      # A  non-Medicare / Medicare rate (bounds: CBO, MedPAC, Cooper)
    "hpsa":            0,
    "hpsa_rate":       0.10,
    # compensation
    "C_path":          350_000,   # A  fully loaded compensation, $ / FTE / yr
    # contract (C = design parameters)
    "contract":        "shared_all",
    "phi":             0.25,
    "P_rural_AI":      200_000,   # flat rural fee (flat_fee comparison contract only)
    # vendor cost
    "P_AI_cost":       1_500_000, # A  vendor annual cost AT THE REFERENCE HUB, $ / yr
    "fixed_share":     1.0,       # S  share of reference cost that is fixed (1 = v4 specification)
    # CAH infrastructure
    "C_infra":         400_000,   # A  capital per CAH site (scanner + IT + integration), $
    "scanner_share":   1.0,       # S  scanner share of C_infra (1 = v4 specification)
    "om_frac":         0.135,     # E  scanner service contract / scanner cost / yr (MSK 7-20%)
    "o_IT":            0.0,       # S  recurring IT/storage/connectivity / non-scanner capex / yr
    "n_cah":           1,         # S  number of CAH sites with their own scanning infrastructure
    "life_years":      7,         # E  scanner depreciation (MSK)
    "slides_per_case": 7.8,       # D  Ho 2014
    "cost_per_slide":  0.855,     # E  MSK scanning labour $ / slide
    "cost_reimb":      1.01,      # E  CAH reasonable-cost rate
    "sequestration":   0.02,      # E
    # grant (scenario B)
    "grant_program":   False,
    "grant_match":     0.15,      # USDA DLT minimum match, share of requested grant
    "grant_min":       50_000,
    "grant_max":       750_000,
    "grant_awarded":   1,
    "grant_reduces_basis": True,  # A  conservative: no Medicare depreciation on grant-funded cost
    "hub_finance":     False,
    # finance
    "discount_rate":   0.05,
    "years":           5,
}

DISTRIBUTIONS = {
    "alpha":          ("triangular", 1.15, 1.37, 1.84),
    "f_ai":           ("uniform",    0.20, 1.00),
    "phi":            ("uniform",    0.15, 0.35),
    "N":              ("integer",    15,   60),
    "cases_per_FTE":  ("triangular", 3_000, 3_300, 5_000),
    "s_per_case":     ("uniform",    1.5,  8.75),
    "g_growth":       ("triangular", 0.0,  0.025, 0.05),
    "V_rural":        ("triangular", 6_000, 9_500, 15_000),
    "r_prof":         ("triangular", 28.0, 34.80, 42.0),
    "m_urban":        ("uniform",    0.30, 0.60),
    "medicare_share": ("uniform",    0.20, 0.60),
    "k_nonmed":       ("triangular", 0.90, 1.20, 2.12),
    "C_path":         ("truncnormal", 350_000, 30_000, 200_000),
    "P_AI_cost":      ("triangular", 500_000, 1_500_000, 3_000_000),
    "C_infra":        ("triangular", 150_000, 400_000, 600_000),
    "om_frac":        ("uniform",    0.07, 0.20),
    "cost_per_slide": ("uniform",    0.79, 0.92),
    "grant_awarded":  ("bernoulli",  GRANT_P_POOLED),
}

SCENARIOS = {
    "A_baseline":        {},
    "B_grant":           {"grant_program": True},
    "C_hub_financed":    {"hub_finance": True},
    "D_unlimited_urban": {"hub_finance": True, "theta": np.inf},
    "E_optimistic":      {"hub_finance": True, "theta": np.inf, "urban_rate_basis": "global", "hpsa": 1},
    "F_no_growth":       {"hub_finance": True, "theta": 0.0},
    "G_flat_fee":        {"hub_finance": True, "contract": "flat_fee"},
    "H_mixed_cost":      {"hub_finance": True, "fixed_share": 0.5},
    "I_variable_cost":   {"hub_finance": True, "fixed_share": 0.0},
}
SCENARIO_LABELS = {
    "A_baseline":        "A. Baseline: standalone CAH, no grant, annual growth-limited urban demand, fixed vendor cost",
    "B_grant":           "B. A + USDA DLT grant (awarded with historical probability 0.251)",
    "C_hub_financed":    "C. A + hub funds CAH gap from retained revenue",
    "D_unlimited_urban": "D. C + unlimited absorbable urban demand (original assumption)",
    "E_optimistic":      "E. D + office (global) urban rate + HPSA bonus",
    "F_no_growth":       "F. C + no urban growth (downside)",
    "G_flat_fee":        "G. C with flat-fee contract (phi x urban revenue + $200k rural fee)",
    "H_mixed_cost":      "H. C with 50% fixed / 50% volume-variable vendor cost (structural)",
    "I_variable_cost":   "I. C with fully volume-variable vendor cost (structural)",
}

GRID = {
    "alpha": [1.15, 1.25, 1.37, 1.50, 1.65, 1.84],
    "phi":   [0.10, 0.15, 0.20, 0.25, 0.30, 0.35],
    "N":     [10, 20, 30, 50, 75, 100],
}


# ── Model equations ──────────────────────────────────────────────────────────
def alpha_eff(p):
    a, f = float(p["alpha"]), float(p["f_ai"])
    return 1.0 / ((1.0 - f) + f / a) if a > 0 else 0.0


def disc(p):
    """Discount factors for t = 1..T."""
    r = float(p["discount_rate"]); T = int(p["years"])
    return np.array([(1 + r) ** -t for t in range(1, T + 1)])


def annuity(rate, years):
    return sum(1 / (1 + rate) ** t for t in range(1, int(years) + 1))


def npv(cf, rate):
    return float(sum(c / (1 + rate) ** t for t, c in enumerate(cf)))


def payer_mix_factor(m, k):
    return m + k * (1 - m)


def blended_rate(p):
    r, m, k = float(p["r_prof"]), float(p["medicare_share"]), float(p["k_nonmed"])
    return r * m * (1 + float(p["hpsa"]) * float(p["hpsa_rate"])) + k * r * (1 - m)


def urban_rate(p):
    base = p["r_urban_global"] if p["urban_rate_basis"] == "global" else p["r_prof"]
    return float(base) * payer_mix_factor(float(p["m_urban"]), float(p["k_nonmed"]))


def urban_demand(p):
    """Absorbable incremental urban demand by year, cases (t = 1..T)."""
    T = int(p["years"]); Nc = float(p["N"]) * float(p["cases_per_FTE"])
    th = p.get("theta")
    if th is not None:
        return np.full(T, np.inf if not np.isfinite(th) else float(th) * Nc)
    g = float(p["g_growth"])
    return np.array([Nc * ((1 + g) ** t - 1) for t in range(1, T + 1)])


def allocate(p):
    """Annual capacity allocation (cases / yr)."""
    N = float(p["N"]); c = float(p["cases_per_FTE"]); a_e = alpha_eff(p)
    K = max(a_e - 1.0, 0.0) * N * c
    R_fte = N * (1.0 - 1.0 / a_e) if a_e > 0 else 0.0
    x_r = min(float(p["V_rural"]), K)
    D = urban_demand(p)
    x_u = np.minimum(K - x_r, D)
    return {"alpha_eff": a_e, "K": K, "R_fte": R_fte, "x_rural": x_r, "x_urban_t": x_u,
            "D_urban_t": D, "idle_t": K - x_r - x_u}


def reference_volume():
    """AI-processed volume (PV-equivalent annual) at the reference hub (BASE, scenario A)."""
    return float(processed_volume(BASE, allocate(BASE)) @ disc(BASE) / disc(BASE).sum())


def processed_volume(p, al):
    """AI-processed cases per year: AI-applicable share of baseline + incremental + rural cases."""
    Nc = float(p["N"]) * float(p["cases_per_FTE"])
    fp = p.get("f_proc"); fp = float(p["f_ai"]) if fp is None else float(fp)
    return fp * (Nc + al["x_urban_t"] + al["x_rural"])


def vendor_cost(p, al):
    """C_AI,t = F + v Q_t. Calibrated so total cost at the reference hub equals P_AI_cost."""
    P = float(p["P_AI_cost"]); lam = float(p["fixed_share"])
    Q = processed_volume(p, al)
    v = (1 - lam) * P / Q_REF
    return lam * P + v * Q, Q, v


def infra(p):
    n = float(p["n_cah"]); C = float(p["C_infra"]) * n
    C_scan = float(p["scanner_share"]) * C
    O = float(p["om_frac"]) * C_scan + float(p["o_IT"]) * (C - C_scan)
    return C, C_scan, O


def grant_amount(p):
    if not p["grant_program"] or not p["grant_awarded"]:
        return 0.0
    C, _, _ = infra(p)
    return float(np.clip(C / (1 + float(p["grant_match"])), float(p["grant_min"]), float(p["grant_max"])))


def cah_scan_cost(p, x_r):
    return x_r * float(p["slides_per_case"]) * float(p["cost_per_slide"])


def cah_cashflows(p, x_r=None):
    """CAH cash flows t = 0..T before any hub transfer."""
    if x_r is None:
        x_r = allocate(p)["x_rural"]
    T = int(p["years"]); L = int(p["life_years"])
    C, _, O = infra(p); G = grant_amount(p)
    basis = C - G if p["grant_reduces_basis"] else C
    pay = float(p["cost_reimb"]) * (1 - float(p["sequestration"])) * float(p["medicare_share"])
    S = cah_scan_cost(p, x_r) if x_r > 0 else 0.0
    cf = np.zeros(T + 1); cf[0] = -C + G
    for t in range(1, T + 1):
        dep = basis / L if t <= L else 0.0
        cf[t] = pay * (dep + O + S) - O - S
    return cf


def evaluate(p):
    s = float(p["s_per_case"]); phi = float(p["phi"]); c = float(p["cases_per_FTE"])
    rate = float(p["discount_rate"]); w = disc(p); a = w.sum()
    al = allocate(p); a_e = al["alpha_eff"]; x_r = al["x_rural"]; x_u = al["x_urban_t"]

    # Revenue by year ($/yr) = cases x services/accession x $/service
    r_u, r_r = urban_rate(p), blended_rate(p)
    Rev_u = x_u * s * r_u
    Rev_r = x_r * s * r_r
    Rev = Rev_u + Rev_r

    # Contract
    if p["contract"] == "shared_all":
        SSC = phi * Rev; SSC_r = phi * Rev_r; P_r = 0.0
    elif p["contract"] == "flat_fee":
        SSC = phi * Rev_u; SSC_r = 0.0; P_r = float(p["P_rural_AI"]) if x_r > 0 else 0.0
    else:
        raise ValueError(p["contract"])
    pay_ai = SSC + P_r
    C_AI, Q, v = vendor_cost(p, al)
    AI_net = pay_ai - C_AI

    # Rural staffing sufficiency (annual; rural volume is constant)
    F_r = x_r / (a_e * c) if a_e > 0 else 0.0
    F_u = x_u / (a_e * c) if a_e > 0 else np.zeros_like(x_u)
    comp_r = F_r * float(p["C_path"])
    rural_net = Rev_r - SSC_r - P_r
    rural_margin = rural_net - comp_r
    coverage = x_r / float(p["V_rural"]) if p["V_rural"] > 0 else 1.0

    # CAH
    cf_cah = cah_cashflows(p, x_r)
    npv_cah_pre = npv(cf_cah, rate)
    transfer = max(0.0, -npv_cah_pre) if p["hub_finance"] else 0.0
    npv_cah = npv_cah_pre + transfer

    # Stakeholder flows (years 1..T); transfer at t = 0
    hub_t = Rev - pay_ai
    npv_hub = float(hub_t @ w) - transfer
    npv_ai = float(AI_net @ w)
    cons_t = Rev - C_AI                                   # payments and transfers cancel
    npv_cons = float(cons_t @ w) + npv_cah_pre
    # Alternative valuations of the consolidated system
    npv_cons_econ = npv_cons - float(((F_r + F_u) * float(p["C_path"])) @ w)   # time at opportunity cost
    npv_cons_displ = npv_cons - float(np.full_like(Rev_u, Rev_r) @ w)          # rural revenue displaced

    feas_AI = npv_ai >= -1e-6                              # contract-period (PV) break-even
    feas_AI_annual = bool(np.all(AI_net >= -1e-6))         # covered in every year
    feas_rural = (x_r > 0) and (rural_margin >= -1e-9)
    feas_infra = npv_cah >= -1e-6
    feas_hub = npv_hub >= -1e-6
    feas_all = feas_AI and feas_rural and feas_infra and feas_hub
    feas_cov = coverage >= 1 - 1e-9

    eq = lambda x: float(np.asarray(x) @ w / a) if np.ndim(x) else float(x)   # PV-level annual equivalent
    return {
        "alpha_eff": a_e, "K": al["K"], "R_fte": al["R_fte"], "x_rural": x_r,
        "x_urban_t": x_u, "x_urban": eq(x_u), "idle": eq(al["idle_t"]),
        "theta_equiv": eq(x_u) / (float(p["N"]) * c) if p["N"] > 0 else 0.0,
        "D_urban_t": al["D_urban_t"], "coverage": coverage,
        "F_rural": F_r, "F_urban": eq(F_u), "capacity_binding": al["K"] < float(p["V_rural"]),
        "r_rural_blended": r_r, "r_urban_used": r_u,
        "rev_urban_t": Rev_u, "rev_t": Rev,
        "delta_rev_urban": eq(Rev_u), "rev_rural": Rev_r,
        "SSC_t": SSC, "SSC": eq(SSC), "SSC_rural": SSC_r, "P_rural_paid": P_r,
        "AI_revenue": eq(pay_ai), "AI_cost_t": C_AI, "AI_cost": eq(C_AI), "Q_processed": eq(Q),
        "v_AI": v, "AI_net_t": AI_net, "AI_net": eq(AI_net),
        "comp_rural": comp_r, "rural_net": rural_net, "rural_margin": rural_margin,
        "scan_cost": cah_scan_cost(p, x_r), "grant": grant_amount(p),
        "npv_cah_pre": npv_cah_pre, "transfer": transfer, "npv_cah": npv_cah,
        "hub_t": hub_t, "hub_annual": eq(hub_t), "npv_hub": npv_hub, "npv_ai": npv_ai,
        "cons_t": cons_t, "cons_annual": eq(cons_t), "npv_cons": npv_cons,
        "npv_cons_econ": npv_cons_econ, "npv_cons_displ": npv_cons_displ,
        "feas_AI": feas_AI, "feas_AI_annual": feas_AI_annual, "feas_rural": feas_rural,
        "feas_infra": feas_infra, "feas_hub": feas_hub, "feas_all": feas_all,
        "feas_cov": feas_cov, "feas_all_full": feas_all and feas_cov,
        "feas_all_annual": feas_AI_annual and feas_rural and feas_infra and feas_hub,
    }


Q_REF = None
Q_REF = reference_volume()


def with_scenario(p, name):
    q = dict(p); q.update(SCENARIOS[name]); return q


def sample_params(rng, n):
    draws = {}
    for key, spec in DISTRIBUTIONS.items():
        d, *a = spec
        if d == "uniform":
            draws[key] = rng.uniform(a[0], a[1], n)
        elif d == "triangular":
            draws[key] = rng.triangular(a[0], a[1], a[2], n)
        elif d == "integer":
            draws[key] = rng.integers(a[0], a[1] + 1, n)
        elif d == "bernoulli":
            draws[key] = (rng.uniform(0, 1, n) < a[0]).astype(int)
        elif d == "truncnormal":
            x = rng.normal(a[0], a[1], n); bad = x < a[2]
            while bad.any():
                x[bad] = rng.normal(a[0], a[1], bad.sum()); bad = x < a[2]
            draws[key] = x
    out = []
    for i in range(n):
        p = dict(BASE)
        for k in draws:
            p[k] = draws[k][i]
        out.append(p)
    return out


# ── Contract interval (analytical) and breakevens ────────────────────────────
def phi_interval(p, lo=PHI_LO, hi=PHI_HI, annual=False, raw=False):
    """Closed-form feasible phi interval [phi_min, phi_max] (zone of mutual benefit).
    annual=False: vendor break-even over the contract period (PV); True: cost covered every year."""
    r = evaluate(dict(p, phi=0.0)); w = disc(p)
    C_t = r["AI_cost_t"]
    if p["contract"] == "shared_all":
        rev_t = r["rev_t"]
        if rev_t @ w <= 0 or r["rev_rural"] <= 0:
            return (np.nan, np.nan)
        phi_min = (np.max(C_t / rev_t) if np.all(rev_t > 0) else np.inf) if annual else (C_t @ w) / (rev_t @ w)
        phi_max = min(1 - r["transfer"] / (rev_t @ w), 1 - r["comp_rural"] / r["rev_rural"])
    else:
        ru_t = r["rev_urban_t"]; P_r = r["P_rural_paid"]
        if ru_t @ w <= 0:
            return (np.nan, np.nan)
        phi_min = (np.max((C_t - P_r) / ru_t) if np.all(ru_t > 0) else np.inf) if annual \
            else (C_t @ w - P_r * w.sum()) / (ru_t @ w)
        phi_max = 1 - (r["transfer"] - (r["rev_rural"] - P_r) * w.sum()) / (ru_t @ w)
    if raw:   # unclipped bounds, without the CAH / rural gating
        return (float(phi_min), float(phi_max))
    lo_f, hi_f = max(lo, phi_min), min(hi, phi_max)
    if not (r["x_rural"] > 0 and r["feas_infra"]) or lo_f > hi_f + 1e-12:
        return (np.nan, np.nan)
    if p["contract"] == "flat_fee" and r["rural_margin"] < 0:
        return (np.nan, np.nan)
    return (lo_f, hi_f)


def contract_bounds(p):
    """Unclipped negotiation bounds for one institution and every condition that does not depend on phi.
    Returns phi_min (PV), phi_min (every year), phi_max, and the phi-independent gate:
    rural service provided, CAH condition met, and (flat-fee contract) non-negative rural margin."""
    r = evaluate(dict(p, phi=0.0))
    lo_pv, hi = phi_interval(p, raw=True)
    lo_an, _ = phi_interval(p, raw=True, annual=True)
    gate = (r["x_rural"] > 0) and bool(r["feas_infra"])
    if p["contract"] == "flat_fee":
        gate = gate and r["rural_margin"] >= -1e-9
    nanify = lambda v: float(v) if np.isfinite(v) else np.nan
    return {"phi_min_PV": nanify(lo_pv), "phi_min_annual": nanify(lo_an), "phi_max": nanify(hi),
            "gate": gate, "coverage": r["coverage"]}


def negotiated(b, lo=PHI_LO_MC, hi=PHI_HI):
    """Whether a feasible phi exists in [lo, hi] given contract_bounds() output."""
    top = min(hi, b["phi_max"]) if np.isfinite(b["phi_max"]) else np.nan
    ok = lambda m: bool(b["gate"] and np.isfinite(m) and np.isfinite(top) and max(lo, m) <= top + 1e-12)
    pv, an = ok(b["phi_min_PV"]), ok(b["phi_min_annual"])
    full = b["coverage"] >= 1 - 1e-9
    width = (top - max(lo, b["phi_min_PV"])) if pv else np.nan
    return {"neg": pv, "neg_annual": an, "neg_full": pv and full, "neg_annual_full": an and full, "width": width}


def cah_npv_upper_bound(p):
    """Proposition 1 bound (grant reduces basis): NPV_CAH <= -(1 - pay*m)[(C - G) + PV(O + S)]."""
    rate, T = float(p["discount_rate"]), int(p["years"])
    pay_m = float(p["cost_reimb"]) * (1 - float(p["sequestration"])) * float(p["medicare_share"])
    C, _, O = infra(p); G = grant_amount(p); S = cah_scan_cost(p, allocate(p)["x_rural"])
    return -(1 - pay_m) * ((C - G) + (O + S) * annuity(rate, T))


def solve_phi(p, target, lo=PHI_LO, hi=PHI_HI):
    """Numerical check of the analytical interval (differential evolution, hard constraints)."""
    def cons(x):
        r = evaluate(dict(p, phi=x[0]))
        return np.array([r["npv_ai"], r["npv_hub"], r["rural_margin"], r["npv_cah"]])
    res = differential_evolution(lambda x: -evaluate(dict(p, phi=x[0]))[target] / 1e6, [(lo, hi)],
                                 constraints=(NonlinearConstraint(cons, 0, np.inf),), seed=SEED,
                                 tol=1e-10, maxiter=300, polish=False)
    r = evaluate(dict(p, phi=res.x[0]))
    return (float(res.x[0]), r) if r["feas_all"] else (None, r)


def min_hub_size(p, scenario="C_hub_financed", annual=False, Nmax=400):
    q = with_scenario(p, scenario) if scenario else dict(p)
    for N in range(5, Nmax + 1):
        if np.isfinite(phi_interval(dict(q, N=N), annual=annual)[0]):
            return N
    return np.nan


def breakevens(p=BASE):
    p = dict(p); w = disc(p); a = w.sum()
    r0 = evaluate(dict(p, phi=0.0)); al = allocate(p)
    out = {"alpha_eff": al["alpha_eff"], "x_urban_equiv": r0["x_urban"], "theta_equiv": r0["theta_equiv"]}
    lo_pv = phi_interval(dict(p), lo=0, hi=1)
    rev_pv = r0["rev_t"] @ w; C_pv = r0["AI_cost_t"] @ w
    if p["contract"] == "shared_all":
        out["phi_star_PV"] = C_pv / rev_pv if rev_pv > 0 else np.inf
        out["phi_star_annual"] = float(np.max(r0["AI_cost_t"] / r0["rev_t"])) if np.all(r0["rev_t"] > 0) else np.inf
        # minimum billable services per accession for vendor PV break-even at base phi and at the ceiling
        for ph, lab in [(p["phi"], "base_phi"), (PHI_HI, "phi_max")]:
            out[f"s_star_{lab}"] = float(p["s_per_case"]) * C_pv / (ph * rev_pv) if rev_pv > 0 else np.inf
            out[f"R_case_star_{lab}"] = out[f"s_star_{lab}"] * float(p["r_prof"])   # Medicare-rate $ / accession
        out["max_vendor_cost_at_phi_max"] = PHI_HI * rev_pv / a          # PV-level $ / yr
        out["max_variable_cost_per_case_at_phi_max"] = PHI_HI * rev_pv / a / r0["Q_processed"]
    else:
        out["phi_star_PV"] = (C_pv - r0["P_rural_paid"] * a) / (r0["rev_urban_t"] @ w)
        out["phi_star_annual"] = np.nan
    # minimum growth for vendor PV break-even (numerical; nan if capacity prevents it)
    f = lambda g: evaluate(dict(p, g_growth=g, theta=None))["npv_ai"]
    out["g_star"] = brentq(f, 0.0, 1.0) if p.get("theta") is None and f(0.0) < 0 < f(1.0) else np.nan
    # minimum task-level alpha with unlimited urban demand (numerical)
    fa = lambda x: evaluate(dict(p, alpha=x, theta=np.inf))["npv_ai"]
    out["alpha_star_uncapped"] = brentq(fa, 1.0001, 50.0) if fa(1.0001) < 0 < fa(50.0) else np.nan
    out["alpha_eff_star_uncapped"] = alpha_eff(dict(p, alpha=out["alpha_star_uncapped"])) \
        if np.isfinite(out["alpha_star_uncapped"]) else np.nan
    # same at the contract ceiling phi = 0.35
    fb = lambda x: evaluate(dict(p, alpha=x, theta=np.inf, phi=PHI_HI))["npv_ai"]
    out["alpha_star_uncapped_phi_max"] = brentq(fb, 1.0001, 50.0) if fb(1.0001) < 0 < fb(50.0) else np.nan
    out["alpha_eff_star_uncapped_phi_max"] = alpha_eff(dict(p, alpha=out["alpha_star_uncapped_phi_max"])) \
        if np.isfinite(out["alpha_star_uncapped_phi_max"]) else np.nan
    # rural
    cost_case = float(p["C_path"]) / (al["alpha_eff"] * float(p["cases_per_FTE"]))
    s = float(p["s_per_case"]); r_r = blended_rate(p)
    if p["contract"] == "shared_all":
        out["r_rural_star"] = cost_case / (s * (1 - float(p["phi"])))
        out["phi_max_rural"] = 1 - cost_case / (s * r_r)
    # CAH
    rate, T, L = float(p["discount_rate"]), int(p["years"]), int(p["life_years"])
    pay = float(p["cost_reimb"]) * (1 - float(p["sequestration"]))
    C, _, O = infra(p); G = grant_amount(p); basis = C - G if p["grant_reduces_basis"] else C
    dep_pv = sum((basis / L) / (1 + rate) ** t for t in range(1, min(T, L) + 1))
    run_pv = (O + cah_scan_cost(p, al["x_rural"])) * annuity(rate, T)
    out["m_star"] = (C - G + run_pv) / (pay * (dep_pv + run_pv)) if dep_pv + run_pv > 0 else np.inf
    out["cah_gap"] = -npv(cah_cashflows(dict(p, grant_program=False), al["x_rural"]), rate)
    out["phi_min_PV"], out["phi_max"] = lo_pv
    out["phi_min_PV_raw"], out["phi_max_raw"] = phi_interval(dict(p), raw=True)
    out["phi_min_annual_raw"], _ = phi_interval(dict(p), raw=True, annual=True)
    return out


# ── Component 1: Scenario grid ───────────────────────────────────────────────
def run_scenario_grid(out=OUTPUT_DIR, scenario="A_baseline", tag=""):
    t0 = time.time(); recs = []
    for alpha, phi, N in itertools.product(GRID["alpha"], GRID["phi"], GRID["N"]):
        p = with_scenario(BASE, scenario); p.update(alpha=alpha, phi=phi, N=N)
        r = evaluate(p)
        recs.append({"scenario": scenario, "alpha": alpha, "phi": phi, "N": N,
                     "K_cases": round(r["K"]), "x_rural": round(r["x_rural"]),
                     "x_urban_equiv": round(r["x_urban"]), "coverage": round(r["coverage"], 3),
                     "delta_rev_urban_M": round(r["delta_rev_urban"] / 1e6, 3),
                     "rev_rural_M": round(r["rev_rural"] / 1e6, 3),
                     "AI_net_M": round(r["AI_net"] / 1e6, 3), "rural_margin_k": round(r["rural_margin"] / 1e3, 1),
                     "npv_cah_k": round(r["npv_cah"] / 1e3, 1), "npv_hub_M": round(r["npv_hub"] / 1e6, 3),
                     "npv_ai_M": round(r["npv_ai"] / 1e6, 3), "npv_cons_M": round(r["npv_cons"] / 1e6, 3),
                     "capacity_binds": int(r["capacity_binding"]),
                     **{k: r[k] for k in ["feas_AI", "feas_AI_annual", "feas_rural", "feas_infra",
                                          "feas_hub", "feas_all", "feas_all_full", "feas_all_annual"]}})
    df = pd.DataFrame(recs)
    df.to_csv(os.path.join(out, f"scenario_grid{tag}.csv"), index=False)
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "gs", [GS["white"], GS["very_light"], GS["mid_light"], GS["mid"], GS["dark"]], N=5)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for ax, N_val in zip(axes.flatten(), GRID["N"]):
        sub = df[df["N"] == N_val]; mat = np.zeros((6, 6)); val = np.zeros((6, 6))
        for i, a_ in enumerate(GRID["alpha"]):
            for j, ph in enumerate(GRID["phi"]):
                row = sub[(sub["alpha"] == a_) & (sub["phi"] == ph)].iloc[0]
                mat[i, j] = sum(int(row[k]) for k in ["feas_AI", "feas_rural", "feas_infra", "feas_hub"])
                val[i, j] = row["npv_cons_M"]
        ax.imshow(mat, vmin=0, vmax=4, cmap=cmap, aspect="auto", origin="lower")
        ax.set_xticks(range(6)); ax.set_xticklabels([f"{x:.2f}" for x in GRID["phi"]], fontsize=8)
        ax.set_yticks(range(6)); ax.set_yticklabels([f"{x:.2f}" for x in GRID["alpha"]], fontsize=8)
        ax.set_xlabel(r"$\phi$ (revenue share)"); ax.set_ylabel(r"$\alpha$ (task-level speed-up)")
        ax.set_title(f"N = {N_val}", fontsize=9)
        for i in range(6):
            for j in range(6):
                ax.text(j, i, f"{val[i, j]:.1f}", ha="center", va="center", fontsize=6.5,
                        color=GS["white"] if mat[i, j] >= 3 else GS["black"])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(-0.5, 4.5)); sm.set_array([])
    cb = fig.colorbar(sm, ax=axes, shrink=0.6, pad=0.02)
    cb.set_ticks([0, 1, 2, 3, 4]); cb.set_ticklabels(["0 of 4", "1 of 4", "2 of 4", "3 of 4", "Jointly feasible"])
    cb.set_label("Feasibility conditions satisfied (cell text: consolidated 5-yr NPV, $M)", fontsize=8)
    fig.savefig(os.path.join(out, f"scenario_heatmap{tag}.png"), dpi=300, bbox_inches="tight"); plt.close()
    print(f"  Grid [{scenario}]: joint {100*df.feas_all.mean():.1f}% | full coverage {100*df.feas_all_full.mean():.1f}% "
          f"| annual {100*df.feas_all_annual.mean():.1f}% | AI(PV) {100*df.feas_AI.mean():.1f}% [{time.time()-t0:.1f}s]")
    return df


# ── Component 2: Breakevens, contract interval, structural analyses ──────────
def run_optimizer(out=OUTPUT_DIR):
    t0 = time.time(); rows = []
    for sc in SCENARIOS:
        p = with_scenario(BASE, sc); b = breakevens(p); r = evaluate(p)
        rows.append({"scenario": sc, **{k: (round(v, 4) if np.isfinite(v) else v) for k, v in b.items()},
                     "min_N_PV": min_hub_size(p, None), "min_N_annual": min_hub_size(p, None, annual=True),
                     **{k: r[k] for k in ["feas_AI", "feas_AI_annual", "feas_rural", "feas_infra",
                                          "feas_hub", "feas_all"]}})
    be = pd.DataFrame(rows); be.to_csv(os.path.join(out, "breakeven_analysis.csv"), index=False)
    print(be[["scenario", "phi_star_PV", "phi_star_annual", "min_N_PV", "min_N_annual", "cah_gap"]].to_string(index=False))

    recs = []
    for sc in SCENARIOS:
        for N in GRID["N"]:
            for alpha in GRID["alpha"]:
                p = with_scenario(BASE, sc); p.update(N=N, alpha=alpha)
                lo, hi = phi_interval(p); loa, hia = phi_interval(p, annual=True)
                recs.append({"scenario": sc, "N": N, "alpha": alpha, "phi_min_PV": lo, "phi_max": hi,
                             "phi_min_annual": loa, "phi_opt_hub": lo, "phi_opt_vendor": hi,
                             "feasible_phi_exists": bool(np.isfinite(lo)),
                             "feasible_phi_exists_annual": bool(np.isfinite(loa)),
                             "npv_cons_M": round(evaluate(p)["npv_cons"] / 1e6, 3)})
    df = pd.DataFrame(recs); df.to_csv(os.path.join(out, "optimizer_results.csv"), index=False)

    # Vendor cost structure: minimum hub size vs fixed share; maximum sustainable cost
    lam_rows = []
    for lam in [1.0, 0.75, 0.5, 0.25, 0.0]:
        q = dict(BASE, fixed_share=lam)
        lam_rows.append({"fixed_share": lam, "min_N_C_PV": min_hub_size(q), "min_N_C_annual": min_hub_size(q, annual=True),
                         "min_N_D_PV": min_hub_size(q, "D_unlimited_urban"),
                         "phi_star_PV_base": breakevens(with_scenario(q, "C_hub_financed"))["phi_star_PV"]})
    lam_df = pd.DataFrame(lam_rows); lam_df.to_csv(os.path.join(out, "vendor_cost_structure.csv"), index=False)
    cap_rows = []
    for N in [10, 20, 30, 50, 75, 100, 150]:
        r = evaluate(with_scenario(dict(BASE, N=N), "C_hub_financed"))
        rev_eq = r["delta_rev_urban"] + r["rev_rural"]
        cap_rows.append({"N": N, "AI_enabled_revenue_M_per_yr": round(rev_eq / 1e6, 3),
                         "max_sustainable_vendor_cost_M_per_yr_phi035": round(PHI_HI * rev_eq / 1e6, 3),
                         "AI_processed_cases_per_yr": round(r["Q_processed"]),
                         "max_sustainable_cost_per_processed_case_phi035": round(PHI_HI * rev_eq / r["Q_processed"], 2),
                         "reference_cost_per_processed_case": round(BASE["P_AI_cost"] / Q_REF, 2)})
    cap_df = pd.DataFrame(cap_rows); cap_df.to_csv(os.path.join(out, "max_sustainable_vendor_cost.csv"), index=False)
    print(lam_df.to_string(index=False)); print(cap_df.to_string(index=False))

    # One-at-a-time feasibility frontier: minimum hub size (scenario C) as each driver changes
    fr = []
    for prm, vals in [("s_per_case", [3, 4, 5, 6, 7, 8]), ("P_AI_cost", [750_000, 1_000_000, 1_500_000, 2_000_000, 2_500_000]),
                      ("g_growth", [0.0, 0.01, 0.025, 0.04, 0.05]), ("alpha", [1.15, 1.37, 1.6, 1.84]),
                      ("f_ai", [0.25, 0.5, 0.75, 1.0]), ("k_nonmed", [0.9, 1.2, 1.6, 2.12])]:
        for v in vals:
            q = dict(BASE, **{prm: v})
            fr.append({"parameter": prm, "value": v, "min_N_C_PV": min_hub_size(q),
                       "min_N_C_annual": min_hub_size(q, annual=True), "is_base": v == BASE[prm]})
    fr_df = pd.DataFrame(fr); fr_df.to_csv(os.path.join(out, "feasibility_frontier.csv"), index=False)
    print(fr_df.to_string(index=False))

    # Figure
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), constrained_layout=True)
    ax = axes[0]; Ns = np.arange(10, 161, 1)
    for sc, col, lab in [("D_unlimited_urban", GS["mid_light"], "D (unlimited urban demand)"),
                         ("C_hub_financed", GS["dark"], "C (annual growth-limited demand)")]:
        lo_l, hi_l, pm = [], [], []
        for Nv in Ns:
            p = with_scenario(BASE, sc); p["N"] = int(Nv)
            lo, hi = phi_interval(p); lo_l.append(lo); hi_l.append(hi)
            pm.append(phi_interval(p, lo=0, hi=5)[0] if np.isfinite(phi_interval(p, lo=0, hi=5)[0]) else np.nan)
        ax.fill_between(Ns, np.array(lo_l), np.array(hi_l), color=col, alpha=0.75, label=r"Feasible $\phi$, " + lab)
        ax.plot(Ns, pm, color=col, lw=1.2, ls=":", label=r"$\phi_{\min}$ (PV), " + sc[0])
    pa = [phi_interval(dict(with_scenario(BASE, "C_hub_financed"), N=int(Nv)), lo=0, hi=5, annual=True)[0] for Nv in Ns]
    ax.plot(Ns, pa, color=GS["black"], lw=1.0, ls="--", label=r"$\phi_{\min}$ (every year), C")
    ax.axvline(BASE["N"], color=GS["black"], lw=0.8, ls="-.", label="Base N")
    ax.axhspan(PHI_LO, PHI_HI, color=GS["very_light"], zorder=0, label=r"Contract bounds $\phi\in[0.05, 0.35]$")
    ax.set_ylim(0, 0.8); ax.set_xlabel("N (urban pathologist FTEs at the hub)"); ax.set_ylabel(r"$\phi$ (revenue share)")
    ax.legend(fontsize=6.5, loc="upper right"); ax.set_title(r"(a) Feasible $\phi$ interval by hub size", fontsize=8)

    ax2 = axes[1]; p0 = with_scenario(BASE, "C_hub_financed"); phis = np.linspace(PHI_LO, PHI_HI, 200)
    R = [evaluate(dict(p0, phi=x)) for x in phis]
    ax2.plot(phis, [r["npv_hub"] / 1e6 for r in R], color=GS["black"], lw=2, label="Hub NPV")
    ax2.plot(phis, [r["npv_ai"] / 1e6 for r in R], color=GS["mid_dark"], lw=2, ls="--", label="AI vendor NPV")
    ax2.plot(phis, [r["npv_cons"] / 1e6 for r in R], color=GS["mid"], lw=1.5, ls="-.", label=r"Consolidated NPV (invariant to $\phi$)")
    ax2.axhline(0, color=GS["mid_light"], lw=0.8, ls=":")
    ax2.set_xlabel(r"$\phi$ (revenue share to AI vendor)"); ax2.set_ylabel("5-year NPV ($M)")
    ax2.set_title("(b) Base case (N = 30), scenario C", fontsize=8); ax2.legend(fontsize=7, loc="center right")

    ax3 = axes[2]
    ax3.plot(lam_df.fixed_share, lam_df.min_N_C_PV, color=GS["black"], marker="o", lw=1.8, label="C, PV break-even")
    ax3.plot(lam_df.fixed_share, lam_df.min_N_C_annual, color=GS["mid_dark"], marker="s", ls="--", lw=1.5, label="C, every-year coverage")
    ax3.plot(lam_df.fixed_share, lam_df.min_N_D_PV, color=GS["mid"], marker="^", ls=":", lw=1.5, label="D, PV break-even")
    ax3.set_ylim(0, 175)
    for _, rr in lam_df.iterrows():
        if not np.isfinite(rr.min_N_C_PV):
            ax3.plot(rr.fixed_share, 8, marker="x", color=GS["black"], ms=7, ls="none")
            ax3.annotate("no N ≤ 400\nfeasible (C)", (rr.fixed_share, 14), fontsize=6.5, ha="center", va="bottom")
    ax3.set_xlabel("Fixed share of vendor cost at the reference hub"); ax3.set_ylabel("Minimum hub size N for a feasible contract")
    ax3.set_xlim(1.05, -0.05); ax3.legend(fontsize=7); ax3.set_title("(c) Vendor cost structure: structural sensitivity (not empirical)", fontsize=8)
    fig.savefig(os.path.join(out, "optimizer_frontier.png"), dpi=300, bbox_inches="tight"); plt.close()
    print(f"  [{time.time()-t0:.1f}s]")
    return be, df


# ── Component 3: Sensitivity ─────────────────────────────────────────────────
PARAM_LABELS = {
    "alpha": r"$\alpha$ (task-level speed-up)", "f_ai": "AI-applicable workload share f",
    "g_growth": "Urban accession growth g", "m_urban": "Medicare share (urban)",
    "cost_per_slide": "CAH scanning cost / slide", "grant_awarded": "Grant awarded",
    "phi": r"$\phi$ (revenue share)", "N": "N (urban pathologist FTEs)", "cases_per_FTE": "Cases per FTE (pre-AI)",
    "s_per_case": "Billable services per accession", "V_rural": r"$V_{\mathrm{rural}}$ (rural demand)",
    "r_prof": r"$r_{\mathrm{prof}}$ (Medicare PC rate)", "medicare_share": "Medicare share (CAH)",
    "k_nonmed": "Non-Medicare rate ratio", "C_path": r"$C_{\mathrm{path}}$ (compensation/FTE)",
    "P_AI_cost": r"$P_{\mathrm{AI}}$ (vendor cost)", "C_infra": r"$C_{\mathrm{infra}}$ (CAH capex)",
    "om_frac": "Scanner service-contract fraction",
}


def pct_range(spec, rng, lo=10, hi=90, n=200_000):
    d, *a = spec
    if d == "uniform": x = rng.uniform(a[0], a[1], n)
    elif d == "triangular": x = rng.triangular(a[0], a[1], a[2], n)
    elif d == "integer": x = rng.integers(a[0], a[1] + 1, n)
    else: x = rng.normal(a[0], a[1], n); x = x[x >= a[2]]
    vlo, vhi = np.percentile(x, lo), np.percentile(x, hi)
    if d == "integer": vlo, vhi = int(round(vlo)), int(round(vhi))
    return vlo, vhi


def run_sensitivity(mc_df=None, out=OUTPUT_DIR):
    t0 = time.time(); rng = np.random.default_rng(SEED); base_r = evaluate(BASE)
    targets = {"Consolidated 5-yr NPV ($M)": ("npv_cons", 1e6), "Hub 5-yr NPV ($M)": ("npv_hub", 1e6),
               "AI vendor 5-yr NPV ($M)": ("npv_ai", 1e6), "Rural staffing margin ($k/yr)": ("rural_margin", 1e3)}
    recs = []
    for prm, spec in DISTRIBUTIONS.items():
        if spec[0] == "bernoulli":
            continue
        lo, hi = pct_range(spec, rng); row = {"parameter": prm, "lo_input": lo, "hi_input": hi}
        for lab, (key, sc) in targets.items():
            l = evaluate(dict(BASE, **{prm: lo}))[key] / sc; h = evaluate(dict(BASE, **{prm: hi}))[key] / sc
            row[f"{lab}_lo"], row[f"{lab}_hi"] = round(l, 4), round(h, 4)
            row[f"{lab}_base"] = round(base_r[key] / sc, 4); row[f"{lab}_swing"] = round(abs(h - l), 4)
        recs.append(row)
    ds = pd.DataFrame(recs); ds.to_csv(os.path.join(out, "sensitivity_results.csv"), index=False)
    fig, axes = plt.subplots(2, 2, figsize=(14, 11), constrained_layout=True)
    for ax, (lab, (key, sc)), pl in zip(axes.flatten(), targets.items(), ["(a)", "(b)", "(c)", "(d)"]):
        b = base_r[key] / sc; sub = ds.sort_values(f"{lab}_swing")
        for i, (_, r) in enumerate(sub.iterrows()):
            for v in (r[f"{lab}_lo"], r[f"{lab}_hi"]):
                ax.barh(i, v - b, left=b, height=0.6, edgecolor="none", color=GS["dark"] if v > b else GS["mid_light"])
        ax.axvline(b, color=GS["black"], lw=1.2)
        ax.set_yticks(range(len(sub))); ax.set_yticklabels([PARAM_LABELS[x] for x in sub.parameter], fontsize=7)
        ax.set_xlabel(lab)
        ax.legend(handles=[Patch(facecolor=GS["dark"], label="Increases outcome"),
                           Patch(facecolor=GS["mid_light"], label="Decreases outcome")], fontsize=7, loc="lower right")
        ax.text(0.02, 0.98, pl, transform=ax.transAxes, fontweight="bold", va="top")
    fig.savefig(os.path.join(out, "tornado_chart.png"), dpi=300, bbox_inches="tight"); plt.close()

    # CAH NPV map
    ms = np.linspace(0.15, 0.95, 60); cs = np.linspace(100_000, 700_000, 60)
    fig2, axs = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    for ax, G, pl in [(axs[0], False, "(a) No grant (baseline)"),
                      (axs[1], True, r"(b) Grant awarded, $G = C_{\mathrm{infra}}/1.15$, basis reduced")]:
        Z = np.array([[evaluate(dict(BASE, C_infra=ci, medicare_share=m, grant_program=G))["npv_cah"] / 1e3
                       for m in ms] for ci in cs])
        lim = np.abs(Z).max()
        im = ax.imshow(Z, origin="lower", aspect="auto", cmap="Greys_r", vmin=-lim, vmax=lim,
                       extent=[ms[0], ms[-1], cs[0] / 1e3, cs[-1] / 1e3])
        if (Z > 0).any() and (Z < 0).any():
            ax.contour(ms, cs / 1e3, Z, levels=[0], colors=GS["black"], linewidths=1.5)
        ax.axvline(BASE["medicare_share"], color=GS["black"], ls="--", lw=1)
        ax.axhline(BASE["C_infra"] / 1e3, color=GS["black"], ls=":", lw=1)
        ax.set_xlabel("Medicare share of CAH allowable cost"); ax.set_ylabel(r"$C_{\mathrm{infra}}$ (\$k)"); ax.set_title(pl, fontsize=9)
        if (Z < 0).all():
            ax.text(0.5, 0.06, "Negative everywhere", transform=ax.transAxes, ha="center", fontsize=7, color=GS["white"])
        cb = plt.colorbar(im, ax=ax, shrink=0.85); cb.set_label("CAH 5-yr NPV ($k)", fontsize=8)
    fig2.savefig(os.path.join(out, "infra_feasibility_heatmap.png"), dpi=300, bbox_inches="tight"); plt.close()

    # Two-way N x services per accession (scenario C)
    Ns = np.arange(10, 201, 2); ss = np.linspace(1.5, 12, 85)
    fig3, axs3 = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    for ax3, ph, pl in [(axs3[0], 0.25, r"(a) $\phi$ = 0.25"), (axs3[1], PHI_HI, r"(b) $\phi$ = 0.35 (contract ceiling)")]:
        Z = np.array([[int(evaluate(dict(with_scenario(BASE, "C_hub_financed"), N=int(Nv), s_per_case=sv, phi=ph))["feas_AI"])
                       + int(evaluate(dict(with_scenario(BASE, "C_hub_financed"), N=int(Nv), s_per_case=sv, phi=ph))["feas_all"])
                       for Nv in Ns] for sv in ss])
        cm3 = mcolors.ListedColormap([GS["very_light"], GS["mid_light"], GS["dark"]])
        ax3.imshow(Z, origin="lower", aspect="auto", cmap=cm3, vmin=-0.5, vmax=2.5, extent=[Ns[0], Ns[-1], ss[0], ss[-1]])
        ax3.axvline(BASE["N"], color=GS["black"], ls="--", lw=1); ax3.axhline(BASE["s_per_case"], color=GS["black"], ls=":", lw=1)
        ax3.axhline(8.75, color=GS["black"], ls="-.", lw=1)
        ax3.text(Ns[0] + 3, 8.85, "upper bound of MC range for s (8.75)", ha="left", va="bottom", fontsize=7,
                 bbox=dict(facecolor=GS["white"], edgecolor="none", pad=1))
        ax3.set_xlabel("N (urban pathologist FTEs at the hub)"); ax3.set_ylabel("Billable professional services per accession (s)")
        ax3.set_title(pl + ", scenario C, other parameters at base", fontsize=8)
        ax3.legend(handles=[Patch(facecolor=GS["very_light"], edgecolor=GS["mid"], label="Vendor break-even fails"),
                            Patch(facecolor=GS["mid_light"], label="Vendor covered, another condition fails"),
                            Patch(facecolor=GS["dark"], label="Jointly feasible")], fontsize=7, loc="upper right")
    fig3.savefig(os.path.join(out, "two_way_N_services.png"), dpi=300, bbox_inches="tight"); plt.close()

    if mc_df is not None:
        rows = []
        for prm in DISTRIBUTIONS:
            rows.append({"parameter": prm,
                         "spearman_npv_cons": round(spearmanr(mc_df[prm], mc_df["npv_cons_M"]).statistic, 3),
                         "spearman_feas_AI": round(spearmanr(mc_df[prm], mc_df["feas_AI"]).statistic, 3),
                         "spearman_feas_all_C": round(spearmanr(mc_df[prm], mc_df["feas_all_C"]).statistic, 3)})
        pd.DataFrame(rows).sort_values("spearman_npv_cons", key=abs, ascending=False)\
            .to_csv(os.path.join(out, "global_sensitivity_spearman.csv"), index=False)
    top = ds.sort_values("Consolidated 5-yr NPV ($M)_swing", ascending=False).head(6)
    print("  Top consolidated-NPV swings:", ", ".join(f"{r.parameter}={r['Consolidated 5-yr NPV ($M)_swing']:.2f}"
                                                   for _, r in top.iterrows()), f"[{time.time()-t0:.1f}s]")
    return ds


# ── Component 4: Monte Carlo ─────────────────────────────────────────────────
FEAS_KEYS = ["feas_AI", "feas_AI_annual", "feas_rural", "feas_infra", "feas_hub", "feas_all",
             "feas_all_full", "feas_all_annual"]


def suffix(sc):
    return "" if sc == "A_baseline" else "_" + sc[0]


def run_monte_carlo(out=OUTPUT_DIR, n=N_MC):
    t0 = time.time(); rng = np.random.default_rng(SEED); draws = sample_params(rng, n); recs = []
    for p in draws:
        row = {k: p[k] for k in DISTRIBUTIONS}
        for sc in SCENARIOS:
            r = evaluate(with_scenario(p, sc)); suf = suffix(sc)
            if sc == "A_baseline":
                row.update({"alpha_eff": r["alpha_eff"], "K": r["K"], "x_rural": r["x_rural"],
                            "x_urban_equiv": r["x_urban"], "theta_equiv": r["theta_equiv"], "coverage": r["coverage"],
                            "F_rural": r["F_rural"], "capacity_binds": int(r["capacity_binding"]),
                            "delta_rev_urban_M": r["delta_rev_urban"] / 1e6, "rev_rural_M": r["rev_rural"] / 1e6,
                            "SSC_M": r["SSC"] / 1e6, "AI_net_M": r["AI_net"] / 1e6,
                            "rural_margin_k": r["rural_margin"] / 1e3, "npv_cah_k": r["npv_cah"] / 1e3,
                            "npv_hub_M": r["npv_hub"] / 1e6, "npv_ai_M": r["npv_ai"] / 1e6,
                            "npv_cons_M": r["npv_cons"] / 1e6, "npv_cons_econ_M": r["npv_cons_econ"] / 1e6,
                            "npv_cons_displ_M": r["npv_cons_displ"] / 1e6})
            for k in FEAS_KEYS:
                row[k + suf] = int(r[k])
            if sc != "A_baseline":
                row["npv_hub_M" + suf] = r["npv_hub"] / 1e6
            b = contract_bounds(with_scenario(p, sc))
            for lab, lo_ in [("", PHI_LO_MC), ("_lo05", PHI_LO)]:
                ng = negotiated(b, lo=lo_)
                for k in ["neg", "neg_annual", "neg_full", "neg_annual_full"]:
                    row[k + lab + suf] = int(ng[k])
                if lab == "":
                    row["width" + suf] = ng["width"]
            row["phi_min_PV" + suf] = b["phi_min_PV"]; row["phi_min_annual" + suf] = b["phi_min_annual"]
            row["phi_max" + suf] = b["phi_max"]; row["gate" + suf] = int(b["gate"])
            row["feas_all_full_annual" + suf] = int(r["feas_all_annual"] and r["feas_cov"])
        for sc in ["H_mixed_cost", "I_variable_cost"]:      # f_proc decoupled from f_ai (fixed at base 0.5)
            q = with_scenario(dict(p, f_proc=BASE["f_ai"]), sc)
            row["feas_all_fproc" + suffix(sc)] = int(evaluate(q)["feas_all"])
            row["neg_fproc" + suffix(sc)] = int(negotiated(contract_bounds(q))["neg"])
        rb = evaluate(with_scenario(dict(p, grant_awarded=1), "B_grant"))
        row["feas_all_B_awarded"] = int(rb["feas_all"]); row["feas_infra_B_awarded"] = int(rb["feas_infra"])
        recs.append(row)
    df = pd.DataFrame(recs); df.to_csv(os.path.join(out, "monte_carlo_results.csv"), index=False)

    summ = [{"scenario": sc, "label": SCENARIO_LABELS[sc],
             **{k: round(100 * df[k + suffix(sc)].mean(), 1) for k in FEAS_KEYS}} for sc in SCENARIOS]
    ds = pd.DataFrame(summ); ds.to_csv(os.path.join(out, "monte_carlo_feasibility.csv"), index=False)

    # Negotiated-contract feasibility (paired with random-contract feasibility on identical draws)
    nrows = []
    for sc in SCENARIOS:
        u = suffix(sc); pct_ = lambda c: round(100 * df[c].mean(), 1)
        nrows.append({"scenario": sc,
                      "random_contract": pct_("feas_all" + u),
                      "random_annual": pct_("feas_all_annual" + u),
                      "random_full_coverage": pct_("feas_all_full" + u),
                      "random_annual_full": pct_("feas_all_full_annual" + u),
                      "negotiated": pct_("neg" + u),
                      "negotiated_annual": pct_("neg_annual" + u),
                      "negotiated_full_coverage": pct_("neg_full" + u),
                      "negotiated_annual_full": pct_("neg_annual_full" + u),
                      "negotiated_bounds_005": pct_("neg_lo05" + u),
                      "negotiated_annual_bounds_005": pct_("neg_annual_lo05" + u),
                      "gain_pp": round(100 * (df["neg" + u].mean() - df["feas_all" + u].mean()), 1),
                      "gain_annual_pp": round(100 * (df["neg_annual" + u].mean() - df["feas_all_annual" + u].mean()), 1)})
    nf = pd.DataFrame(nrows); nf.to_csv(os.path.join(out, "negotiated_feasibility.csv"), index=False)
    drows = []
    for sc in ["C_hub_financed", "D_unlimited_urban", "G_flat_fee", "H_mixed_cost", "I_variable_cost"]:
        u = suffix(sc); g_ = df["gate" + u] == 1
        for col, lab, mask in [("phi_min_PV" + u, "minimum vendor share (PV)", g_),
                               ("phi_min_annual" + u, "minimum vendor share (every year)", g_),
                               ("phi_max" + u, "maximum share payable by hub", g_),
                               ("width" + u, "bargaining width, negotiated-feasible draws", df["neg" + u] == 1)]:
            x = df.loc[mask, col].replace([np.inf, -np.inf], np.nan).dropna()
            drows.append({"scenario": sc, "quantity": lab, "n": len(x),
                          **{f"P{q}": (round(float(np.percentile(x, q)), 3) if len(x) else np.nan) for q in [5, 10, 25, 50, 75, 90, 95]},
                          "share_le_0.35": round(100 * (x <= PHI_HI).mean(), 1) if len(x) else np.nan})
    dd = pd.DataFrame(drows); dd.to_csv(os.path.join(out, "negotiated_distributions.csv"), index=False)
    print(nf.to_string(index=False)); print(dd.to_string(index=False))

    # Coverage requirement sensitivity, grant probability, s dependence, bound sensitivity
    extra = []
    for cmin in [0.0, 0.5, 0.75, 0.9, 1.0]:
        extra.append({"analysis": "coverage_requirement", "setting": f"coverage >= {cmin}",
                      "feas_C_pct": round(100 * ((df.feas_all_C == 1) & (df.coverage >= cmin - 1e-9)).mean(), 2)})
    pB = df.feas_all_B_awarded.mean()
    for lab, pr in [("FY2020 window 2 (86/534)", GRANT_P_WINDOWS[0]), ("FY2020 pooled (203/810)", GRANT_P_POOLED),
                    ("FY2020 window 1 (117/276)", GRANT_P_WINDOWS[1]), ("grant certain", 1.0)]:
        extra.append({"analysis": "grant_probability", "setting": f"{lab}: p = {pr:.3f}",
                      "feas_C_pct": round(100 * pr * pB, 2)})
    bins = [1.5, 3, 4, 5, 6, 7, 8.75]
    for lo_, hi_ in zip(bins[:-1], bins[1:]):
        m_ = (df.s_per_case >= lo_) & (df.s_per_case < hi_ + 1e-9)
        extra.append({"analysis": "s_bin", "setting": f"s in [{lo_}, {hi_})", "feas_C_pct": round(100 * df.feas_all_C[m_].mean(), 2)})
    for lab, m_ in [("s <= 5", df.s_per_case <= 5), ("s in [3, 7]", df.s_per_case.between(3, 7)),
                    ("s > 5", df.s_per_case > 5), ("P_AI <= 1.5M", df.P_AI_cost <= 1.5e6),
                    ("phi <= 0.30", df.phi <= 0.30), ("capacity not binding", df.capacity_binds == 0),
                    ("f >= 0.5", df.f_ai >= 0.5)]:
        extra.append({"analysis": "conditional_bounds", "setting": lab, "feas_C_pct": round(100 * df.feas_all_C[m_].mean(), 2)})
    feasC = df[df.feas_all_C == 1]
    extra.append({"analysis": "upper_tail", "setting": "share of C-feasible draws with s > 5",
                  "feas_C_pct": round(100 * (feasC.s_per_case > 5).mean(), 2) if len(feasC) else np.nan})
    extra.append({"analysis": "upper_tail", "setting": "share of C-feasible draws with s > 7",
                  "feas_C_pct": round(100 * (feasC.s_per_case > 7).mean(), 2) if len(feasC) else np.nan})
    for sc in ["H_mixed_cost", "I_variable_cost"]:
        u = suffix(sc)
        extra.append({"analysis": "f_proc_decoupled", "setting": f"{sc}: random contract, f_proc = 0.5 vs f_proc = f",
                      "feas_C_pct": round(100 * df["feas_all_fproc" + u].mean(), 2)})
        extra.append({"analysis": "f_proc_decoupled", "setting": f"{sc}: negotiated, f_proc = 0.5 vs f_proc = f",
                      "feas_C_pct": round(100 * df["neg_fproc" + u].mean(), 2)})
    for lab, m_ in [("s <= 5", df.s_per_case <= 5), ("P_AI <= 1.5M", df.P_AI_cost <= 1.5e6), ("N >= 45", df.N >= 45)]:
        extra.append({"analysis": "conditional_bounds_negotiated", "setting": lab, "feas_C_pct": round(100 * df.neg_C[m_].mean(), 2)})
    for sc in ["C_hub_financed", "D_unlimited_urban", "G_flat_fee", "I_variable_cost"]:   # contract ceiling (design choice)
        u = suffix(sc); g_ = df["gate" + u] == 1
        for hi_ in [0.35, 0.50, 1.0]:
            for crit in ["phi_min_PV", "phi_min_annual"]:
                ok_ = g_ & (np.maximum(PHI_LO_MC, df[crit + u]) <= np.minimum(hi_, df["phi_max" + u]) + 1e-12)
                extra.append({"analysis": "ceiling_sensitivity_negotiated",
                              "setting": f"{sc}: ceiling {hi_:.2f}, {'PV' if crit == 'phi_min_PV' else 'every year'}",
                              "feas_C_pct": round(100 * ok_.mean(), 2)})
    negC = df[df.neg_C == 1]
    for thr in [5, 7]:
        extra.append({"analysis": "upper_tail_negotiated", "setting": f"share of negotiated-feasible C draws with s > {thr}",
                      "feas_C_pct": round(100 * (negC.s_per_case > thr).mean(), 2) if len(negC) else np.nan})
    ex = pd.DataFrame(extra); ex.to_csv(os.path.join(out, "monte_carlo_supplementary.csv"), index=False)

    pct = [5, 10, 25, 50, 75, 90, 95]
    cols = {"delta_rev_urban_M": "Incremental urban prof. revenue ($M/yr, PV-equiv.)",
            "rev_rural_M": "Rural prof. revenue ($M/yr)", "AI_net_M": "AI vendor net ($M/yr, PV-equiv.)",
            "rural_margin_k": "Rural staffing margin ($k/yr)", "npv_cah_k": "CAH 5-yr NPV, no grant ($k)",
            "npv_hub_M": "Hub 5-yr NPV ($M)", "npv_ai_M": "AI vendor 5-yr NPV ($M)",
            "npv_cons_M": "Consolidated 5-yr NPV ($M)", "npv_cons_econ_M": "Consolidated NPV, time at cost ($M)",
            "npv_cons_displ_M": "Consolidated NPV, rural displaced ($M)", "coverage": "Rural coverage x_r/V_rural"}
    lines = ["Monte Carlo summary: BusPath model v6", f"N={n:,} draws, seed={SEED}. Percentages = share of the ASSUMED",
             "parameter space, not a probability of real-world success.", "=" * 100,
             "Feasibility (%) by scenario (random contract, phi ~ U(0.15, 0.35)):", ds.drop(columns="label").to_string(index=False), "",
             "Negotiated-contract feasibility (%), identical draws:", nf.to_string(index=False), "",
             "Negotiation bounds (scenario-specific):", dd.to_string(index=False), "",
             ex.to_string(index=False), "",
             f"Capacity binds (K < V_rural) in {100*df.capacity_binds.mean():.1f}% of draws", "=" * 100,
             f"{'Output (scenario A)':<52}" + "".join(f"{'P'+str(q):>9}" for q in pct), "-" * 100]
    for c, lab in cols.items():
        lines.append(f"{lab:<52}" + "".join(f"{np.percentile(df[c], q):9.2f}" for q in pct))
    if len(feasC):
        lines += ["", f"Scenario C feasible subset ({len(feasC):,} draws) medians: alpha={feasC.alpha.median():.3f} "
                  f"f={feasC.f_ai.median():.3f} phi={feasC.phi.median():.3f} N={feasC.N.median():.0f} "
                  f"s={feasC.s_per_case.median():.2f} P_AI={feasC.P_AI_cost.median()/1e6:.2f}M"]
    txt = "\n".join(lines); print(txt); open(os.path.join(out, "monte_carlo_summary.txt"), "w").write(txt)

    plot_cols = [("npv_hub_M", "Hub 5-yr NPV ($M)"), ("npv_ai_M", "AI vendor 5-yr NPV ($M)"),
                 ("rural_margin_k", "Rural staffing margin ($k/yr)"), ("npv_cons_M", "Consolidated 5-yr NPV ($M)"),
                 ("delta_rev_urban_M", "Incremental urban revenue ($M/yr, PV-equiv.)"), ("npv_cah_k", "CAH 5-yr NPV, no grant ($k)")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for ax, (c, lab), pl in zip(axes.flatten(), plot_cols, "abcdef"):
        d = df[c]; ax.hist(d, bins=80, color=GS["mid"], density=True, edgecolor="none")
        for q, ls, lw in [(5, ":", 0.9), (50, "-", 1.2), (95, ":", 0.9)]:
            v = np.percentile(d, q); ax.axvline(v, color=GS["black"], lw=lw, ls=ls)
            ax.text(v, ax.get_ylim()[1] * 0.03, f"P{q}\n{v:.1f}", fontsize=6, ha="center")
        ax.axvline(0, color=GS["black"], lw=0.8, ls="--", alpha=0.6)
        ax.set_xlabel(lab, fontsize=8); ax.set_ylabel("Density", fontsize=8)
        ax.text(0.03, 0.97, f"({pl})", transform=ax.transAxes, fontweight="bold", va="top")
        ax.text(0.97, 0.97, f"mean={d.mean():.1f}\nstd={d.std():.1f}", transform=ax.transAxes, fontsize=7, ha="right", va="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=GS["mid_light"]))
    fig.savefig(os.path.join(out, "monte_carlo_distributions.png"), dpi=300, bbox_inches="tight"); plt.close()

    fig2, axes2 = plt.subplots(1, 4, figsize=(14, 3.5), constrained_layout=True)
    for ax, (prm, lab), pl in zip(axes2, [("alpha_eff", r"$\alpha_{\mathrm{eff}}$ (department level)"), ("phi", r"$\phi$"),
                                          ("N", "N"), ("s_per_case", "Billable services per accession")], "abcd"):
        ax.hist(df[prm], bins=40, color=GS["mid_light"], density=True, alpha=0.6, label="All draws")
        if len(feasC) > 10:
            ax.hist(feasC[prm], bins=40, color=GS["dark"], density=True, histtype="step", lw=1.2, label="Jointly feasible (C)")
        ax.set_xlabel(lab); ax.set_ylabel("Density", fontsize=8); ax.legend(fontsize=6)
        ax.text(0.04, 0.97, f"({pl})", transform=ax.transAxes, fontweight="bold", va="top")
    fig2.savefig(os.path.join(out, "monte_carlo_conditional.png"), dpi=300, bbox_inches="tight"); plt.close()

    fig3, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
    g_ = df.gate_C == 1
    bins_ = np.linspace(-0.05, 1.0, 85)
    sub_ = df.loc[g_]
    a1.hist(sub_["phi_min_PV_C"].clip(lower=-0.05)[lambda x: x <= 1.0], bins=bins_, color=GS["mid"], alpha=0.75, label=r"$\phi_{\min}$: vendor break-even (PV)")
    a1.hist(sub_["phi_min_annual_C"].clip(lower=-0.05)[lambda x: x <= 1.0], bins=bins_, histtype="step", color=GS["black"], lw=1.2, ls="--",
            label=r"$\phi_{\min}$: vendor cost covered every year")
    a1.hist(sub_["phi_max_C"].clip(lower=-0.05)[lambda x: x <= 1.0], bins=bins_, histtype="step", color=GS["dark"], lw=1.4,
            label=r"$\phi_{\max}$: most the hub can pay")
    a1.axvspan(PHI_LO_MC, PHI_HI, color=GS["very_light"], zorder=0, label=r"Contract range $[0.15, 0.35]$")
    a1.set_ylim(0, 2300)
    a1.text(0.98, 0.55, "Above 1.0 (not shown):\n" + rf"$\phi_{{\min}}$ PV {100*(sub_.phi_min_PV_C > 1).mean():.0f}%, "
            rf"every year {100*(sub_.phi_min_annual_C > 1).mean():.0f}%", transform=a1.transAxes, ha="right", fontsize=7,
            bbox=dict(facecolor="white", edgecolor=GS["mid_light"]))
    a1.annotate(rf"$\phi_{{\max}} \leq 0$ ({100*(sub_.phi_max_C <= 0).mean():.0f}%):" + "\nrural revenue cannot cover\nreading effort even at $\\phi = 0$",
                xy=(-0.04, 2000), xytext=(0.02, 1750), fontsize=6.5, arrowprops=dict(arrowstyle="->", lw=0.6))
    a1.set_xlabel(r"Revenue share $\phi$ (values below 0 shown at $-0.05$)"); a1.set_ylabel("Draws")
    a1.set_title("(a) Negotiation bounds across institutional draws, scenario C", fontsize=8); a1.legend(fontsize=6.5)
    scs = ["C_hub_financed", "D_unlimited_urban", "F_no_growth", "G_flat_fee", "H_mixed_cost", "I_variable_cost"]
    xs = np.arange(len(scs)); w = 0.2
    for j, (col, lab, fc, hatch) in enumerate([("random_contract", r"Random $\phi$", GS["light"], ""),
                                              ("negotiated", "Negotiated", GS["dark"], ""),
                                              ("negotiated_annual", "Negotiated, every-year coverage", GS["mid"], ""),
                                              ("negotiated_annual_full", "+ full rural coverage", GS["white"], "///")]):
        v = [nf.set_index("scenario").loc[sc, col] for sc in scs]
        a2.bar(xs + (j - 1.5) * w, v, w, color=fc, edgecolor=GS["black"], lw=0.6, hatch=hatch, label=lab)
    a2.set_xticks(xs); a2.set_xticklabels([sc[0] for sc in scs]); a2.set_xlabel("Scenario")
    a2.set_ylabel("Share of draws jointly feasible (%)"); a2.legend(fontsize=6.5)
    a2.set_title("(b) Random vs negotiated contract feasibility (identical draws)", fontsize=8)
    fig3.savefig(os.path.join(out, "negotiated_contract.png"), dpi=300, bbox_inches="tight"); plt.close()
    print(f"  [{time.time()-t0:.1f}s]")
    return df, ds


# ── Component 5: NPV and structural infrastructure analysis ──────────────────
def stakeholder_flows(p):
    r = evaluate(p); T = int(p["years"])
    hub = np.concatenate([[-r["transfer"]], r["hub_t"]])
    ai = np.concatenate([[0.0], r["AI_net_t"]])
    cah = cah_cashflows(p); cah[0] += r["transfer"]
    cons = np.concatenate([[0.0], r["cons_t"]]) + cah_cashflows(p)
    return {"hub": hub, "ai": ai, "cah": cah, "consolidated": cons}


def run_npv(out=OUTPUT_DIR):
    t0 = time.time(); recs = []
    for sc in SCENARIOS:
        for dr in [0.03, 0.05, 0.07, 0.10]:
            for yr in [3, 5, 7, 10]:
                p = with_scenario(BASE, sc); p.update(discount_rate=dr, years=yr)
                fl = stakeholder_flows(p); r = evaluate(p)
                recs.append({"scenario": sc, "discount_rate": dr, "years": yr,
                             **{f"npv_{k}_M": round(npv(v, dr) / 1e6, 3) for k, v in fl.items()},
                             "sum_stakeholders_M": round(sum(npv(fl[k], dr) for k in ["hub", "ai", "cah"]) / 1e6, 3),
                             "npv_cons_econ_M": round(r["npv_cons_econ"] / 1e6, 3),
                             "npv_cons_displ_M": round(r["npv_cons_displ"] / 1e6, 3),
                             "feas_all": r["feas_all"], "feas_all_annual": r["feas_all_annual"]})
    df = pd.DataFrame(recs); df.to_csv(os.path.join(out, "npv_analysis.csv"), index=False)
    b = df[(df.discount_rate == 0.05) & (df.years == 5)]
    print(b[["scenario", "npv_hub_M", "npv_ai_M", "npv_cah_M", "npv_consolidated_M", "npv_cons_econ_M",
             "npv_cons_displ_M"]].to_string(index=False))

    # Structural infrastructure / unit-of-analysis sensitivity (deterministic, scenario C)
    srows = []
    for n_cah, sh, oit, basis in itertools.product([1, 2, 4], [1.0, 0.75, 0.5], [0.0, 0.10, 0.20], [True]):
        q = with_scenario(dict(BASE, n_cah=n_cah, scanner_share=sh, o_IT=oit), "C_hub_financed"); r = evaluate(q)
        srows.append({"n_cah": n_cah, "scanner_share": sh, "o_IT": oit, "cah_gap_k": round(r["transfer"] / 1e3, 1),
                      "npv_hub_M": round(r["npv_hub"] / 1e6, 3), "npv_cons_M": round(r["npv_cons"] / 1e6, 3),
                      "feas_all": r["feas_all"], "min_N_C": min_hub_size(dict(BASE, n_cah=n_cah, scanner_share=sh, o_IT=oit))})
    for basis in [True, False]:
        q = with_scenario(dict(BASE, grant_reduces_basis=basis), "B_grant"); r = evaluate(q)
        srows.append({"n_cah": 1, "scanner_share": 1.0, "o_IT": 0.0, "grant_reduces_basis": basis,
                      "cah_gap_k": round(-r["npv_cah"] / 1e3, 1), "npv_hub_M": round(r["npv_hub"] / 1e6, 3),
                      "npv_cons_M": round(r["npv_cons"] / 1e6, 3), "feas_all": r["feas_all"], "scenario": "B_grant_awarded"})
    sdf = pd.DataFrame(srows); sdf.to_csv(os.path.join(out, "infrastructure_structural.csv"), index=False)

    fig, axes = plt.subplots(1, 4, figsize=(17, 4), constrained_layout=True)
    sub = df[df.scenario == "A_baseline"]
    for ax, (col, lab) in zip(axes, [("npv_hub_M", "(a) Hub NPV ($M)"), ("npv_ai_M", "(b) AI vendor NPV ($M)"),
                                     ("npv_cah_M", "(c) CAH NPV ($M)"), ("npv_consolidated_M", "(d) Consolidated NPV ($M)")]):
        pv = sub.pivot(index="discount_rate", columns="years", values=col)
        lim = max(abs(pv.values.min()), abs(pv.values.max()))
        im = ax.imshow(pv.values, cmap="Greys_r", aspect="auto", origin="lower", vmin=-lim, vmax=lim)
        ax.set_xticks(range(4)); ax.set_xticklabels([f"{y}yr" for y in pv.columns])
        ax.set_yticks(range(4)); ax.set_yticklabels([f"{d*100:.0f}%" for d in pv.index])
        ax.set_xlabel("Time horizon"); ax.set_ylabel("Discount rate"); ax.set_title(lab, fontsize=9)
        plt.colorbar(im, ax=ax, shrink=0.85)
        for i in range(4):
            for j in range(4):
                v = pv.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color=GS["black"] if v > 0 else GS["white"])
    fig.savefig(os.path.join(out, "npv_analysis.png"), dpi=300, bbox_inches="tight"); plt.close()

    fig2, axs = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    for ax, sc, pl in [(axs[0], "A_baseline", "(a) Scenario A"), (axs[1], "C_hub_financed", "(b) Scenario C")]:
        p = with_scenario(BASE, sc); fl = stakeholder_flows(p); dr = p["discount_rate"]; t = np.arange(len(fl["hub"]))
        for k, col, ls, mk in [("hub", GS["black"], "-", "o"), ("ai", GS["mid_dark"], "--", "s"),
                               ("cah", GS["mid"], ":", "^"), ("consolidated", GS["mid_light"], "-.", "D")]:
            ax.plot(t, np.cumsum(fl[k] / (1 + dr) ** t) / 1e6, color=col, ls=ls, marker=mk, lw=1.8,
                    label={"hub": "Hub", "ai": "AI vendor", "cah": "CAH", "consolidated": "Consolidated"}[k])
        ax.axhline(0, color=GS["mid_light"], lw=0.8, ls=":")
        ax.set_xlabel("Year"); ax.set_ylabel("Cumulative discounted cash flow ($M)"); ax.set_title(pl, fontsize=9); ax.legend(fontsize=7)
    fig2.savefig(os.path.join(out, "npv_cumulative.png"), dpi=300, bbox_inches="tight"); plt.close()
    print(f"  [{time.time()-t0:.1f}s]")
    return df


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True); t = time.time()
    print("=" * 70 + "\nBusPath model v6\n" + "=" * 70)
    r = evaluate(BASE)
    print("Base case:", {k: (np.round(v, 3).tolist() if isinstance(v, np.ndarray) else (round(v, 3) if isinstance(v, float) else v))
                         for k, v in r.items()})
    print("\n[1] Scenario grid")
    for sc in SCENARIOS:
        run_scenario_grid(scenario=sc, tag="" if sc == "A_baseline" else f"_{sc}")
    print("\n[2] Breakevens + contract interval"); run_optimizer()
    print("\n[4] Monte Carlo"); mc, _ = run_monte_carlo()
    print("\n[3] Sensitivity"); run_sensitivity(mc)
    print("\n[5] NPV"); run_npv()
    print(f"\nDone in {time.time()-t:.1f}s -> {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

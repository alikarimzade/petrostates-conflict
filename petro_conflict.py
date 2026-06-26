#!/usr/bin/env python3
# =============================================================================
#  PETROSTATES & CONFLICT INITIATION
#  Do vulnerable petrostate leaders start wars to survive at home?
#
#  A from-scratch COUNT-DATA pipeline (pure NumPy / pandas / Matplotlib):
#     - data loading + cleaning   country-year panel of MID initiation, coup risk,
#                                 oil/fuel income and controls (real loader for
#                                 peacesciencer + Haber-Menaldo + Sudduth coup risk,
#                                 with a calibrated simulation fallback)
#     - models                    Poisson regression (IRLS), Negative Binomial
#                                 (MLE), an overdispersion test, and the petrostate
#                                 x coup-risk interaction
#     - tables                    descriptives, Poisson/NB incidence-rate ratios,
#                                 model comparison
#     - figures                   dark-theme PNGs (interaction plot, count
#                                 distribution, IRR forest, observed-vs-predicted)
#     - dashboard export          coefficients -> JSON for the in-page widget
#
#  Based on: Ali Karimzadeh, "Petrostates and Conflict Initiation" (2024).
#  Theory: oil revenue lets domestically vulnerable leaders (high coup risk)
#  initiate militarized interstate disputes to coup-proof and divert at home.
#  Stack : Python 3, numpy, pandas, matplotlib   (no scipy / statsmodels needed)
#  Run   : python petro_conflict.py
# =============================================================================

import os, json, base64, io, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RNG = np.random.default_rng(2024)
HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
os.makedirs(ASSETS, exist_ok=True)

# ---- dark theme to match the portfolio site -------------------------------
BG, PANEL, FG, MUTED = "#0a0e27", "#0f1419", "#e4e6eb", "#7a8696"
ACCENT, GOOD, WARN, OIL = "#00d9ff", "#4ecdc4", "#ff6b6b", "#ffd166"
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": FG, "axes.labelcolor": FG, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": "#1a2332", "grid.color": "#1a2332", "font.size": 11,
    "font.family": "monospace", "axes.titlecolor": FG,
})

# =============================================================================
# 1. DATA  --------------------------------------------------------------------
#    Real pipeline (see Final 2.0.R) builds a country-year panel 1960-2010 from:
#       * peacesciencer  -> MID onsets, democracy (polity), milper, milex, gdp
#       * Haber & Menaldo "Fiscal Reliance" -> fuel income per capita / GDP
#       * Sudduth (2017) / Belkin & Schofer coup-risk scores
#    and keeps non-democracies (polity2 < 7). Set USE_REAL_DATA = True and supply
#    the merged CSV (one row per country-year) to run on the real data.
#
#    The default builds a calibrated synthetic panel reproducing the paper's
#    stylized facts: MID initiation is a rare, over-dispersed count; coup risk
#    and petrostate status both raise it; petrostates show a steeper coup-risk
#    slope (the interaction).
# =============================================================================

USE_REAL_DATA = False
REAL_CSV = "filtered_final_data.csv"

COVS = ["coup_risk", "is_petrostate", "petro_x_coup",
        "fuel_exports", "milex_z", "lgdppc_z", "civil_war"]
PRETTY = {
    "coup_risk": "coup risk", "is_petrostate": "petrostate", "petro_x_coup": "petrostate × coup risk",
    "fuel_exports": "fuel export share", "milex_z": "military spending (z)",
    "lgdppc_z": "log GDP/capita (z)", "civil_war": "ongoing civil war",
}

def load_real_data(path):
    df = pd.read_csv(path)
    df = df[df["polity2"] < 7]
    df["coup_risk"] = (df["BScouprisk"] - df["BScouprisk"].mean()) / df["BScouprisk"].std()
    df["is_petrostate"] = (df["Fuel_Income_Percentage_of_GDP"] >= 10).astype(int)
    df["petro_x_coup"] = df["is_petrostate"] * df["coup_risk"]
    df["fuel_exports"] = df["tx_val_fuel_zs_un"].fillna(0) / 100
    df["milex_z"] = (np.log1p(df["milex"]) - np.log1p(df["milex"]).mean()) / np.log1p(df["milex"]).std()
    df["lgdppc_z"] = (df["lgdppc"] - df["lgdppc"].mean()) / df["lgdppc"].std()
    df["civil_war"] = df["Civil_War"].fillna(0).astype(int)
    df["mid_onsets"] = df["onset"].fillna(0).astype(int)
    return df


def simulate_panel():
    """Calibrated synthetic country-year panel, 1960-2010, non-democracies."""
    n_countries = 110
    rows = []
    for c in range(n_countries):
        # country fixed effect (unobserved belligerence / region)
        u = RNG.normal(0, 0.5)
        petro = int(RNG.random() < 0.28)                  # ~28% petrostates
        base_fuel = np.clip(RNG.beta(2, 5) * (0.7 if petro else 0.15), 0, 0.95)
        gdp0 = RNG.normal(8.0 if petro else 7.4, 0.8)
        for year in range(1960, 2011):
            # coup risk: structural, persistent, higher early-period & low-income
            coup_raw = np.clip(RNG.normal(0.45 - 0.02*(gdp0-7.5) - 0.0015*(year-1960), 0.18), 0.02, 0.98)
            fuel = float(np.clip(base_fuel + RNG.normal(0, 0.06), 0, 0.98))
            is_petro = int(fuel * 100 >= 10) if not petro else int(fuel*100 >= 8)
            milex = np.clip(RNG.normal(0.5 + 0.8*is_petro + 0.5*coup_raw, 0.4), 0, None)
            lgdppc = gdp0 + 0.01*(year-1985) + RNG.normal(0, 0.1)
            civil = int(RNG.random() < (0.06 + 0.10*coup_raw))

            cr = (coup_raw - 0.45) / 0.18                 # standardized coup risk
            milex_z = (np.log1p(milex) - 0.6) / 0.5
            lgdppc_z = (lgdppc - 7.6) / 0.8

            # ---- true data-generating process (log mean of MID count) -------
            eta = (-2.15 + u
                   + 0.45*cr                              # coup risk -> conflict
                   + 0.55*is_petro                        # petrostate baseline
                   + 0.30*is_petro*cr                     # the interaction (steeper slope)
                   + 0.50*fuel                            # oil capacity
                   + 0.22*milex_z
                   - 0.12*lgdppc_z
                   + 0.45*civil)
            lam = np.exp(eta)
            # negative-binomial counts -> overdispersion + excess zeros
            alpha = 0.8
            shape = 1/alpha
            gam = RNG.gamma(shape, lam/shape)
            count = int(RNG.poisson(gam))

            rows.append(dict(
                ccode=c+1, year=year, mid_onsets=count,
                coup_risk=round(cr, 3), is_petrostate=is_petro,
                petro_x_coup=round(is_petro*cr, 3),
                fuel_income_pct=round(fuel*100, 1), fuel_exports=round(fuel, 3),
                milex_z=round(milex_z, 3), lgdppc_z=round(lgdppc_z, 3),
                civil_war=civil,
            ))
    return pd.DataFrame(rows)


def build_dataset():
    if USE_REAL_DATA and os.path.exists(REAL_CSV):
        return load_real_data(REAL_CSV).reset_index(drop=True)
    return simulate_panel()


# =============================================================================
# 2. POISSON REGRESSION  (iteratively reweighted least squares)  --------------
#    log E[y] = X beta ; IRLS is exact Newton-Raphson for a canonical-link GLM.
# =============================================================================

def poisson_irls(X, y, max_iter=100, tol=1e-10):
    X = np.asarray(X, float); y = np.asarray(y, float)
    n, p = X.shape
    beta = np.zeros(p); beta[0] = np.log(y.mean() + 1e-6)
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30, 30)
        mu = np.exp(eta)                       # mean = variance for Poisson
        W = mu                                 # IRLS weights
        z = eta + (y - mu) / mu                # working response
        WX = X * W[:, None]
        XtWX = X.T @ WX
        XtWz = X.T @ (W * z)
        beta_new = np.linalg.solve(XtWX, XtWz)
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new; break
        beta = beta_new
    eta = np.clip(X @ beta, -30, 30); mu = np.exp(eta)
    cov = np.linalg.inv((X * mu[:, None]).T @ X)
    loglik = np.sum(y * eta - mu - gammaln(y + 1))
    return beta, cov, float(loglik), mu


def gammaln(x):
    # Lanczos approximation (vectorized) — avoids scipy.
    x = np.asarray(x, float)
    g = 7
    c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028,
         771.32342877765313, -176.61502916214059, 12.507343278686905,
         -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7]
    def single(z):
        if z < 0.5:
            return np.log(np.pi / np.sin(np.pi * z)) - single(1 - z)
        z -= 1; a = c[0]; t = z + g + 0.5
        for i in range(1, g + 2):
            a += c[i] / (z + i)
        return 0.5*np.log(2*np.pi) + (z+0.5)*np.log(t) - t + np.log(a)
    return np.array([single(v) for v in np.ravel(x)]).reshape(np.shape(x))


# =============================================================================
# 3. NEGATIVE BINOMIAL  (MLE via Newton-Raphson on beta + log-dispersion)  ----
#    Var = mu + alpha*mu^2.  As alpha -> 0 the NB collapses to Poisson.
# =============================================================================

def neg_binomial(X, y, max_iter=200, tol=1e-9):
    X = np.asarray(X, float); y = np.asarray(y, float)
    n, p = X.shape
    b0, _, _, _ = poisson_irls(X, y)
    theta = np.concatenate([b0, [np.log(1.0)]])     # start alpha = 1

    def loglik(theta):
        beta = theta[:-1]; alpha = np.exp(theta[-1]); r = 1/alpha
        mu = np.exp(np.clip(X @ beta, -30, 30))
        return np.sum(gammaln(y + r) - gammaln(r) - gammaln(y + 1)
                      + r*np.log(r/(r+mu)) + y*np.log(mu/(r+mu)))

    def grad_hess(theta):
        h = 1e-5; m = len(theta)
        g = np.zeros(m); H = np.zeros((m, m))
        for i in range(m):
            tp = theta.copy(); tp[i] += h; tm = theta.copy(); tm[i] -= h
            g[i] = (loglik(tp) - loglik(tm)) / (2*h)
            for j in range(i, m):
                a = theta.copy(); a[i]+=h; a[j]+=h
                b = theta.copy(); b[i]+=h; b[j]-=h
                cc = theta.copy(); cc[i]-=h; cc[j]+=h
                d = theta.copy(); d[i]-=h; d[j]-=h
                H[i, j] = H[j, i] = (loglik(a)-loglik(b)-loglik(cc)+loglik(d))/(4*h*h)
        return g, H

    ll = loglik(theta)
    for _ in range(max_iter):
        g, H = grad_hess(theta)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        lam = 1.0
        for _bt in range(40):
            cand = theta - lam*step
            if np.isfinite(loglik(cand)) and loglik(cand) > ll:
                break
            lam *= 0.5
        new = theta - lam*step; new_ll = loglik(new)
        if abs(new_ll - ll) < tol:
            theta, ll = new, new_ll; break
        theta, ll = new, new_ll
    g, H = grad_hess(theta)
    cov = np.linalg.inv(-H)
    beta = theta[:-1]; alpha = float(np.exp(theta[-1]))
    return beta, cov, alpha, float(ll)


def normal_p(z):
    from math import erf, sqrt
    return 2 * (1 - 0.5*(1 + erf(abs(z)/sqrt(2))))


# =============================================================================
# helpers: matplotlib -> base64 ----------------------------------------------
# =============================================================================
def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

def style_ax(ax):
    ax.grid(True, alpha=0.25, linewidth=0.6)
    for s in ax.spines.values():
        s.set_color("#1a2332")
    return ax


# =============================================================================
# MAIN  -----------------------------------------------------------------------
# =============================================================================
def main():
    df = build_dataset()
    df.to_csv(os.path.join(HERE, "petro_panel.csv"), index=False)
    y = df["mid_onsets"].values.astype(float)
    X = np.column_stack([np.ones(len(df))] + [df[c].values.astype(float) for c in COVS])
    names = ["(Intercept)"] + COVS

    n = len(df); n_petro = int(df.is_petrostate.sum())
    print(f"country-years = {n} | petrostate-years = {n_petro} "
          f"| MID-initiation rate = {y.mean():.3f} | share zero = {(y==0).mean():.2%}")

    # ---- POISSON ----------------------------------------------------------
    pb, pcov, pll, mu = poisson_irls(X, y)
    pse = np.sqrt(np.diag(pcov)); pz = pb/pse
    pIRR = np.exp(pb)
    pois = pd.DataFrame(dict(term=names, coef=pb, IRR=pIRR, se=pse, z=pz,
                            p=[normal_p(z) for z in pz],
                            lo=np.exp(pb-1.96*pse), hi=np.exp(pb+1.96*pse)))
    pois.to_csv(os.path.join(HERE, "table_poisson.csv"), index=False)
    print("\nPOISSON (incidence-rate ratios)")
    print(pois.round(3).to_string(index=False))

    # ---- overdispersion check (Cameron-Trivedi style) ---------------------
    pearson = np.sum((y - mu)**2 / mu) / (n - X.shape[1])
    print(f"\nPearson dispersion = {pearson:.2f}  (>1 -> overdispersed -> prefer NB)")

    # ---- NEGATIVE BINOMIAL ------------------------------------------------
    nb_b, nb_cov, alpha, nb_ll = neg_binomial(X, y)
    nb_se = np.sqrt(np.diag(nb_cov))[:-1]; nb_z = nb_b/nb_se
    nb = pd.DataFrame(dict(term=names, coef=nb_b, IRR=np.exp(nb_b), se=nb_se, z=nb_z,
                          p=[normal_p(z) for z in nb_z],
                          lo=np.exp(nb_b-1.96*nb_se), hi=np.exp(nb_b+1.96*nb_se)))
    nb.to_csv(os.path.join(HERE, "table_nb.csv"), index=False)
    print(f"\nNEGATIVE BINOMIAL (alpha = {alpha:.3f}, log-lik {nb_ll:.1f} vs Poisson {pll:.1f})")
    print(nb.round(3).to_string(index=False))

    # ---- model comparison -------------------------------------------------
    kP = X.shape[1]; kN = kP + 1
    cmp = pd.DataFrame([
        dict(model="Poisson", loglik=pll, k=kP, AIC=-2*pll+2*kP, dispersion=pearson),
        dict(model="Negative Binomial", loglik=nb_ll, k=kN, AIC=-2*nb_ll+2*kN, dispersion=1.0),
    ])
    cmp.to_csv(os.path.join(HERE, "table_comparison.csv"), index=False)

    # index of covariates for prediction
    idx = {nm: i for i, nm in enumerate(names)}

    def predict_rate(coup, petro, fuel, milex_z=0.0, lgdppc_z=0.0, civil=0, beta=nb_b):
        eta = (beta[idx["(Intercept)"]]
               + beta[idx["coup_risk"]]*coup
               + beta[idx["is_petrostate"]]*petro
               + beta[idx["petro_x_coup"]]*petro*coup
               + beta[idx["fuel_exports"]]*fuel
               + beta[idx["milex_z"]]*milex_z
               + beta[idx["lgdppc_z"]]*lgdppc_z
               + beta[idx["civil_war"]]*civil)
        return float(np.exp(np.clip(eta, -30, 30)))

    assets = {}

    # ---- FIG 1: the interaction plot (signature) --------------------------
    crange = np.linspace(-2, 3, 100)
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    petro_line = [predict_rate(c, 1, 0.45) for c in crange]
    nonp_line  = [predict_rate(c, 0, 0.05) for c in crange]
    ax.plot(crange, petro_line, color=OIL, lw=2.8, label="petrostate")
    ax.plot(crange, nonp_line, color=ACCENT, lw=2.8, label="non-petrostate")
    ax.fill_between(crange, petro_line, nonp_line, color=OIL, alpha=0.07)
    ax.set_xlabel("coup risk (standardized)")
    ax.set_ylabel("predicted MID initiations / year")
    ax.set_title("As coup risk rises, petrostate leaders reach for conflict", loc="left",
                 fontsize=12.5, color=FG, pad=10)
    ax.legend(facecolor=PANEL, edgecolor="#1a2332", labelcolor=FG, fontsize=10, loc="upper left")
    style_ax(ax)
    assets["fig_interaction"] = fig_to_b64(fig)

    # ---- FIG 2: count distribution (excess zeros motivates NB) ------------
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    maxc = int(min(y.max(), 8))
    obs = [np.mean(y == k) for k in range(maxc+1)]
    # poisson fit at mean
    lam = y.mean()
    pois_pmf = [np.exp(-lam)*lam**k/math.factorial(k) for k in range(maxc+1)]
    w = 0.4
    ax.bar(np.arange(maxc+1)-w/2, obs, width=w, color=ACCENT, label="observed", alpha=0.9)
    ax.bar(np.arange(maxc+1)+w/2, pois_pmf, width=w, color=WARN, label="Poisson(λ=mean)", alpha=0.8)
    ax.set_xlabel("MID initiations in a country-year")
    ax.set_ylabel("share of country-years")
    ax.set_title("Conflict initiation is rare and over-dispersed", loc="left", fontsize=12.5, color=FG, pad=10)
    ax.legend(facecolor=PANEL, edgecolor="#1a2332", labelcolor=FG, fontsize=9)
    style_ax(ax)
    assets["fig_counts"] = fig_to_b64(fig)

    # ---- FIG 3: IRR forest plot (NB) --------------------------------------
    show = [c for c in COVS]
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    ypos = np.arange(len(show))[::-1]
    for i, c in enumerate(show):
        r = nb[nb.term == c].iloc[0]
        col = WARN if r.IRR > 1 else GOOD
        ax.plot([r.lo, r.hi], [ypos[i], ypos[i]], color=col, lw=2)
        ax.plot(r.IRR, ypos[i], "o", color=col, ms=7)
    ax.axvline(1.0, color=MUTED, ls="--", lw=1)
    ax.set_yticks(ypos); ax.set_yticklabels([PRETTY[c] for c in show])
    ax.set_xlabel("incidence-rate ratio  (>1 = more conflict)")
    ax.set_title("Negative-binomial incidence-rate ratios", loc="left", fontsize=12.5, color=FG, pad=8)
    style_ax(ax)
    assets["fig_forest"] = fig_to_b64(fig)

    # ---- FIG 4: observed vs predicted by coup-risk decile -----------------
    df2 = df.copy(); df2["pred"] = mu
    df2["decile"] = pd.qcut(df2["coup_risk"], 10, labels=False, duplicates="drop")
    grp = df2.groupby("decile").agg(obs=("mid_onsets","mean"), pred=("pred","mean"),
                                    coup=("coup_risk","mean")).reset_index()
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    ax.plot(grp.coup, grp.obs, "o-", color=ACCENT, lw=2, label="observed")
    ax.plot(grp.coup, grp.pred, "s--", color=OIL, lw=2, label="model-predicted")
    ax.set_xlabel("coup risk (decile mean)"); ax.set_ylabel("mean MID initiations / year")
    ax.set_title("Model fit across the coup-risk distribution", loc="left", fontsize=12.5, color=FG, pad=8)
    ax.legend(facecolor=PANEL, edgecolor="#1a2332", labelcolor=FG, fontsize=9)
    style_ax(ax)
    assets["fig_fit"] = fig_to_b64(fig)

    with open(os.path.join(ASSETS, "figures_b64.json"), "w") as fh:
        json.dump(assets, fh)

    # ---- DASHBOARD EXPORT -------------------------------------------------
    def sanitize(o):
        if isinstance(o, float):
            return None if (np.isnan(o) or np.isinf(o)) else o
        if isinstance(o, dict): return {k: sanitize(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [sanitize(v) for v in o]
        return o

    dash = dict(
        nb=dict(beta=nb_b.tolist(), names=names, alpha=alpha),
        poisson=dict(beta=pb.tolist(), names=names),
        meta=dict(n=n, n_petro=n_petro, rate=float(y.mean()), share_zero=float((y==0).mean()),
                  dispersion=float(pearson), alpha=alpha,
                  ll_pois=pll, ll_nb=nb_ll),
        tables=dict(
            poisson=pois.round(3).to_dict(orient="records"),
            nb=nb.round(3).to_dict(orient="records"),
            comparison=cmp.round(2).to_dict(orient="records"),
        ),
    )
    with open(os.path.join(ASSETS, "dashboard_data.json"), "w") as fh:
        json.dump(sanitize(dash), fh, allow_nan=False)
    print("\nWrote figures_b64.json + dashboard_data.json to assets/. Done.")


if __name__ == "__main__":
    main()

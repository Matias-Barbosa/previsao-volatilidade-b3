"""Previsão de volatilidade diária de ativos da B3: GARCH vs aprendizado de máquina.

Protocolo (sem vazamento de dados):
  * retorno logarítmico diário em % ; alvo = retorno^2 do dia seguinte (proxy não viesado da variância)
  * validação walk-forward com janela expansiva, reestimando os modelos a cada --refit pregões
  * a previsão do dia t+1 usa apenas informação disponível até o fim do dia t
  * perdas: MSE, MAE e QLIKE (robustas a ruído na proxy de variância, Patton 2011)
  * teste de Diebold-Mariano contra o GARCH(1,1)-t

Uso:  python pipeline.py [--data-dir data] [--out resultados] [--test-start 2022-01-01]
"""
import argparse, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from arch import arch_model
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
SEED = 42
FLOOR_REL = 0.10        # piso das previsões = 10% da variância média do período de treino inicial (evita f <= 0)
MODELOS = ["MM22", "EWMA", "GARCH", "GJR", "HAR", "RF", "XGB"]
NOMES = {"MM22": "Média móvel 22d", "EWMA": "EWMA (0,94)", "GARCH": "GARCH(1,1)-t",
         "GJR": "GJR-GARCH(1,1)-t", "HAR": "HAR (OLS)", "RF": "Random Forest", "XGB": "XGBoost"}
FEATS = ["r2_0", "r2_1", "r2_2", "r2_5", "r2_22", "pk_0", "pk_5", "pk_22", "neg_r2", "ret", "max5", "vol_ratio"]
NOMES_FEAT = {"r2_0": r"$r^2_t$", "r2_1": r"$r^2_{t-1}$", "r2_2": r"$r^2_{t-2}$", "r2_5": "média $r^2$ 5d",
              "r2_22": "média $r^2$ 22d", "pk_0": "Parkinson $t$", "pk_5": "Parkinson 5d",
              "pk_22": "Parkinson 22d", "neg_r2": r"$r^2_t \cdot 1[r_t<0]$", "ret": r"$r_t$",
              "max5": r"máx. $r^2$ 5d", "vol_ratio": "volume rel. 22d"}


# ----------------------------------------------------------------------------- dados
def carregar(path):
    df = pd.read_csv(path, parse_dates=["Date"]).sort_values("Date").set_index("Date")
    df = df[~df.index.duplicated()]
    df["ret"] = 100 * np.log(df.Close / df.Close.shift(1))
    df["r2"] = df.ret ** 2
    df["pk"] = 1e4 * np.log(df.High / df.Low) ** 2 / (4 * np.log(2))     # estimador de Parkinson (%^2)
    return df.dropna(subset=["ret"]).copy()


def montar_features(df):
    f = pd.DataFrame(index=df.index)
    f["r2_0"] = df.r2
    f["r2_1"] = df.r2.shift(1)
    f["r2_2"] = df.r2.shift(2)
    f["r2_5"] = df.r2.rolling(5).mean()
    f["r2_22"] = df.r2.rolling(22).mean()
    f["pk_0"] = df.pk
    f["pk_5"] = df.pk.rolling(5).mean()
    f["pk_22"] = df.pk.rolling(22).mean()
    f["neg_r2"] = df.r2 * (df.ret < 0)
    f["ret"] = df.ret
    f["max5"] = df.r2.rolling(5).max()
    v = np.log1p(df.Volume.clip(lower=0))
    f["vol_ratio"] = (v - np.log1p(df.Volume.clip(lower=0).rolling(22).mean())).fillna(0)
    return f


# ----------------------------------------------------------------------------- modelos
def garch_recursao(r, params, gjr):
    mu, omega, alpha, beta = params["mu"], params["omega"], params["alpha"], params["beta"]
    gamma = params.get("gamma", 0.0)
    e2 = (r - mu) ** 2
    neg = (r - mu) < 0
    s2 = np.empty(len(r))
    prev = float(np.var(r))
    for k in range(len(r)):
        prev = omega + (alpha + (gamma if gjr and neg[k] else 0.0)) * e2[k] + beta * prev
        s2[k] = prev                                  # variância prevista para k+1, feita em k
    return s2


def ajustar_garch(r, gjr):
    am = arch_model(r, mean="Constant", vol="GARCH", p=1, o=1 if gjr else 0, q=1, dist="t")
    res = am.fit(disp="off", show_warning=False)
    p = res.params
    out = {"mu": p["mu"], "omega": p["omega"], "alpha": p["alpha[1]"], "beta": p["beta[1]"]}
    if gjr:
        out["gamma"] = p["gamma[1]"]
    ok = res.convergence_flag == 0 and out["omega"] > 0
    return out, ok


def ewma(r2, lam=0.94):
    s2 = np.empty(len(r2))
    prev = float(np.mean(r2[:22])) if len(r2) >= 22 else float(np.mean(r2))
    for k in range(len(r2)):
        prev = lam * prev + (1 - lam) * r2[k]
        s2[k] = prev
    return s2


def walk_forward(df, feats, test_start, refit):
    n = len(df)
    r = df.ret.values
    r2 = df.r2.values
    y = np.r_[r2[1:], np.nan]                         # y[i] = r2[i+1]
    X = feats.values
    valid = ~np.isnan(X).any(axis=1)
    first = int(np.argmax(valid))                     # primeira linha com todas as features
    i0 = int(np.searchsorted(df.index.values, np.datetime64(test_start)))
    assert i0 - first > 500, "poucos dados de treino antes do início do teste"

    idx = np.arange(i0, n - 1)
    P = {m: np.full(n, np.nan) for m in MODELOS}
    imp = {"RF": [], "XGB": []}
    falhas = 0
    pg = pj = None
    ew = ewma(r2)
    for s in range(i0, n - 1, refit):
        e = min(s + refit, n - 1)
        # ---- GARCH / GJR: ajuste com retornos até s (inclusive)
        for nome, gjr in (("GARCH", False), ("GJR", True)):
            p, ok = ajustar_garch(r[: s + 1], gjr)
            prev = pg if not gjr else pj
            if not ok:
                falhas += 1
                if prev is not None:
                    p = prev
            if gjr: pj = p
            else: pg = p
            P[nome][s:e] = garch_recursao(r[:e], p, gjr)[s:e]
        # ---- baselines
        P["EWMA"][s:e] = ew[s:e]
        P["MM22"][s:e] = df.r2.rolling(22).mean().values[s:e]
        # ---- treino supervisionado: linhas com alvo conhecido até s (alvo da linha s-1 = r2[s])
        tr = np.arange(first, s)
        tr = tr[valid[tr]]
        Xtr, ytr, Xte = X[tr], y[tr], X[s:e]
        # HAR (OLS)
        cols = [FEATS.index(c) for c in ("r2_0", "r2_5", "r2_22")]
        A = np.c_[np.ones(len(tr)), Xtr[:, cols]]
        beta = np.linalg.lstsq(A, ytr, rcond=None)[0]
        P["HAR"][s:e] = np.c_[np.ones(e - s), Xte[:, cols]] @ beta
        # Random Forest
        rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=20, max_features=0.5,
                                   n_jobs=2, random_state=SEED).fit(Xtr, ytr)
        P["RF"][s:e] = rf.predict(Xte)
        imp["RF"].append(rf.feature_importances_)
        # XGBoost
        xg = XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8,
                          colsample_bytree=0.8, min_child_weight=20, reg_lambda=5.0,
                          n_jobs=2, random_state=SEED, verbosity=0).fit(Xtr, ytr)
        P["XGB"][s:e] = xg.predict(Xte)
        imp["XGB"].append(xg.feature_importances_)

    piso = FLOOR_REL * float(np.mean(r2[:i0]))        # usa só dados anteriores ao teste
    out = pd.DataFrame({m: np.maximum(P[m][idx], piso) for m in MODELOS}, index=df.index[idx + 1])
    out.insert(0, "alvo_r2", y[idx])
    out.insert(1, "ret_alvo", r[idx + 1])
    return out, {k: np.mean(v, axis=0) for k, v in imp.items()}, falhas


# ----------------------------------------------------------------------------- métricas
def perdas(y, f):
    return {"MSE": (y - f) ** 2, "MAE": np.abs(y - f), "QLIKE": np.log(f) + y / f}


def dm_test(l1, l2, lag=5):
    d = np.asarray(l1) - np.asarray(l2)
    T = len(d); m = d.mean()
    lrv = np.var(d)
    for k in range(1, lag + 1):
        lrv += 2 * (1 - k / (lag + 1)) * np.mean((d[k:] - m) * (d[:-k] - m))
    stat = m / np.sqrt(lrv / T)
    return stat, 2 * (1 - norm.cdf(abs(stat)))


def fmt(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def tabela_latex(df, caption, label, melhor="min", dec=3):
    cols = list(df.columns)
    lin = [r"\begin{table}[ht]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
           r"\begin{tabular}{|l|" + "c|" * len(cols) + "}", r"\hline",
           r"\textbf{Modelo} & " + " & ".join(rf"\textbf{{{c}}}" for c in cols) + r" \\ \hline"]
    best = df.idxmin() if melhor == "min" else df.idxmax()
    for m in df.index:
        cel = []
        for c in cols:
            s = fmt(df.loc[m, c], dec)
            cel.append(rf"\textbf{{{s}}}" if best[c] == m else s)
        lin.append(f"{NOMES.get(m, m)} & " + " & ".join(cel) + r" \\ \hline")
    lin += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(lin)


# ----------------------------------------------------------------------------- principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="resultados")
    ap.add_argument("--test-start", default="2022-01-01")
    ap.add_argument("--refit", type=int, default=21)
    a = ap.parse_args()
    out = Path(a.out); (out / "figuras").mkdir(parents=True, exist_ok=True)
    auto = Path("artigo/auto"); auto.mkdir(parents=True, exist_ok=True)

    arquivos = sorted(Path(a.data_dir).glob("*.csv"))
    assert arquivos, f"nenhum CSV em {a.data_dir}/ — rode baixar_dados.py primeiro"
    ativos = [p.stem for p in arquivos]
    prev, M, DMp, DMs, imps, info = {}, {}, {}, {}, {}, {}
    for p in arquivos:
        nome = p.stem
        print(f"== {nome}", flush=True)
        df = carregar(p)
        feats = montar_features(df)
        pr, imp, falhas = walk_forward(df, feats, a.test_start, a.refit)
        pr = pr.dropna()
        pr.to_csv(out / f"previsoes_{nome}.csv", float_format="%.6f")
        prev[nome], imps[nome] = pr, imp
        y = pr.alvo_r2.values
        L = {m: perdas(y, pr[m].values) for m in MODELOS}
        M[nome] = {m: {k: float(v.mean()) for k, v in L[m].items()} for m in MODELOS}
        DMp[nome], DMs[nome] = {}, {}
        for m in MODELOS:
            if m == "GARCH":
                continue
            s, pv = dm_test(L[m]["QLIKE"], L["GARCH"]["QLIKE"])
            DMs[nome][m], DMp[nome][m] = float(s), float(pv)
        info[nome] = {"n_total": int(len(df)), "ini_dados": str(df.index.min().date()),
                      "fim_dados": str(df.index.max().date()), "n_teste": int(len(pr)),
                      "ini_teste": str(pr.index.min().date()), "fim_teste": str(pr.index.max().date()),
                      "falhas_garch": int(falhas)}
        print(json.dumps(info[nome]), flush=True)

    # ---- tabelas
    json.dump({"metricas": M, "dm_stat_vs_garch_qlike": DMs, "dm_p_vs_garch_qlike": DMp, "info": info},
              open(out / "resumo.json", "w"), indent=1, ensure_ascii=False)
    pd.concat({k: pd.DataFrame(v).T for k, v in M.items()}).to_csv(out / "metricas.csv", float_format="%.6f")
    leg = {"MSE": ("Erro quadrático médio (MSE, em $\\%^4$)", 3), "MAE": ("Erro absoluto médio (MAE, em $\\%^2$)", 3),
           "QLIKE": ("Perda QLIKE", 3)}
    for k, (cap, d) in leg.items():
        t = pd.DataFrame({a_: {m: M[a_][m][k] for m in MODELOS} for a_ in ativos})
        (auto / f"tab_{k.lower()}.tex").write_text(
            tabela_latex(t, f"{cap} fora da amostra (menor é melhor; melhor valor em negrito).", f"tab:{k.lower()}", "min", d),
            encoding="utf-8")
    # DM (p-valores) — sinal da estatística indica quem tem menor perda
    lin = [r"\begin{table}[ht]", r"\centering",
           r"\caption{Teste de Diebold-Mariano (perda QLIKE) de cada modelo contra o GARCH(1,1)-t. "
           r"Estatística (p-valor). Estatística negativa: o modelo tem perda menor que o GARCH.}",
           r"\label{tab:dm}", r"\begin{tabular}{|l|" + "c|" * len(ativos) + "}", r"\hline",
           r"\textbf{Modelo} & " + " & ".join(rf"\textbf{{{c}}}" for c in ativos) + r" \\ \hline"]
    for m in MODELOS:
        if m == "GARCH":
            continue
        cel = [f"{fmt(DMs[a_][m], 2)} ({fmt(DMp[a_][m], 3)})" for a_ in ativos]
        lin.append(f"{NOMES[m]} & " + " & ".join(cel) + r" \\ \hline")
    lin += [r"\end{tabular}", r"\end{table}"]
    (auto / "tab_dm.tex").write_text("\n".join(lin), encoding="utf-8")
    # macros com números de dados
    i0 = info[ativos[0]]
    mac = [rf"\newcommand{{\nAtivos}}{{{len(ativos)}}}",
           rf"\newcommand{{\listaAtivos}}{{{', '.join(ativos)}}}",
           rf"\newcommand{{\iniTeste}}{{{pd.Timestamp(i0['ini_teste']).strftime('%d/%m/%Y')}}}",
           rf"\newcommand{{\fimTeste}}{{{pd.Timestamp(i0['fim_teste']).strftime('%d/%m/%Y')}}}",
           rf"\newcommand{{\nTeste}}{{{i0['n_teste']}}}",
           rf"\newcommand{{\iniDados}}{{{pd.Timestamp(i0['ini_dados']).strftime('%d/%m/%Y')}}}",
           rf"\newcommand{{\refitDias}}{{{a.refit}}}"]
    (auto / "numeros.tex").write_text("\n".join(mac), encoding="utf-8")

    # ---- figuras
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    cor = {"GARCH": "#1f77b4", "XGB": "#d95f02", "HAR": "#7f7f7f", "realizada": "#000000"}
    a0 = ativos[0]; pr = prev[a0]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    real = np.sqrt(pr.alvo_r2.rolling(22).mean() * 252)
    ax.plot(pr.index, real, color=cor["realizada"], lw=1.2, label=r"Realizada (22d, proxy $r^2$)")
    for m in ("GARCH", "HAR", "XGB"):
        ax.plot(pr.index, np.sqrt(pr[m].rolling(22).mean() * 252), color=cor[m], lw=1, label=NOMES[m])
    ax.set_ylabel("Volatilidade anualizada (%)"); ax.set_title(f"{a0}: previsões (média móvel de 22 dias)")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout(); fig.savefig(out / "figuras" / "fig_series.pdf"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.2))
    ms = [m for m in MODELOS if m != "GARCH"]
    w = 0.8 / len(ativos)
    for j, a_ in enumerate(ativos):
        rel = [100 * (M[a_][m]["QLIKE"] - M[a_]["GARCH"]["QLIKE"]) / abs(M[a_]["GARCH"]["QLIKE"]) for m in ms]
        ax.bar(np.arange(len(ms)) + j * w, rel, w, label=a_)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(np.arange(len(ms)) + 0.4 - w / 2); ax.set_xticklabels([NOMES[m] for m in ms], rotation=20, ha="right")
    ax.set_ylabel("Δ QLIKE vs GARCH (%)"); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(out / "figuras" / "fig_qlike_rel.pdf"); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.4), sharey=True)
    for ax, mod in zip(axs, ("RF", "XGB")):
        v = pd.Series(np.mean([imps[a_][mod] for a_ in ativos], axis=0), index=FEATS).sort_values()
        ax.barh([NOMES_FEAT[k] for k in v.index], v.values, color=cor["XGB"] if mod == "XGB" else "#4c72b0")
        ax.set_title(NOMES[mod])
    fig.tight_layout(); fig.savefig(out / "figuras" / "fig_importancia.pdf"); plt.close(fig)
    Path("artigo/figuras").mkdir(exist_ok=True)
    for f in (out / "figuras").glob("*.pdf"):
        (Path("artigo/figuras") / f.name).write_bytes(f.read_bytes())
    print("\nOK — resultados em", out)


if __name__ == "__main__":
    main()

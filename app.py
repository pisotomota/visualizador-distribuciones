import numpy as np
import scipy.stats as stats
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="Visualizador de Distribuciones", layout="wide")

DISTRIBUTIONS = {
    "Uniform": {
        "type": "continuous",
        "params": [
            {"key": "a", "label": "a (mín)", "min": -10.0, "max": 10.0, "value": 0.0, "step": 0.1},
            {"key": "b", "label": "b (máx)", "min": -10.0, "max": 20.0, "value": 1.0, "step": 0.1},
        ],
    },
    "Normal": {
        "type": "continuous",
        "params": [
            {"key": "mu", "label": "μ", "min": -10.0, "max": 10.0, "value": 0.0, "step": 0.1},
            {"key": "sigma", "label": "σ", "min": 0.1, "max": 10.0, "value": 1.0, "step": 0.1},
        ],
    },
    "Exponencial": {
        "type": "continuous",
        "params": [
            {"key": "beta", "label": "Escala (β)", "min": 0.1, "max": 10.0, "value": 1.0, "step": 0.1},
        ],
    },
    "Gamma": {
        "type": "continuous",
        "params": [
            {"key": "alpha", "label": "Forma (α)", "min": 0.1, "max": 20.0, "value": 2.0, "step": 0.1},
            {"key": "theta", "label": "Escala (θ)", "min": 0.1, "max": 10.0, "value": 1.0, "step": 0.1},
        ],
    },
    "Beta": {
        "type": "continuous",
        "params": [
            {"key": "a", "label": "α", "min": 0.1, "max": 20.0, "value": 2.0, "step": 0.1},
            {"key": "b", "label": "β", "min": 0.1, "max": 20.0, "value": 2.0, "step": 0.1},
        ],
    },
    "Lognormal": {
        "type": "continuous",
        "params": [
            {"key": "mu", "label": "μ (ln)", "min": -5.0, "max": 5.0, "value": 0.0, "step": 0.1},
            {"key": "sigma", "label": "σ (ln)", "min": 0.1, "max": 3.0, "value": 0.5, "step": 0.1},
        ],
    },
    "t de Student": {
        "type": "continuous",
        "params": [
            {"key": "nu", "label": "ν (grados de libertad)", "min": 1, "max": 200, "value": 5, "step": 1},
        ],
    },
    "Chi-cuadrado": {
        "type": "continuous",
        "params": [
            {"key": "nu", "label": "ν (grados de libertad)", "min": 1, "max": 200, "value": 5, "step": 1},
        ],
    },
    "F": {
        "type": "continuous",
        "params": [
            {"key": "df1", "label": "df₁ (numerador)", "min": 1, "max": 200, "value": 5, "step": 1},
            {"key": "df2", "label": "df₂ (denominador)", "min": 1, "max": 200, "value": 10, "step": 1},
        ],
    },
    "Bernoulli": {
        "type": "discrete",
        "params": [
            {"key": "p", "label": "p", "min": 0.0, "max": 1.0, "value": 0.5, "step": 0.01},
        ],
    },
    "Binomial": {
        "type": "discrete",
        "params": [
            {"key": "n", "label": "n", "min": 1, "max": 500, "value": 10, "step": 1},
            {"key": "p", "label": "p", "min": 0.0, "max": 1.0, "value": 0.5, "step": 0.01},
        ],
    },
    "Poisson": {
        "type": "discrete",
        "params": [
            {"key": "lam", "label": "λ", "min": 0.1, "max": 50.0, "value": 3.0, "step": 0.1},
        ],
    },
    "Geométrica": {
        "type": "discrete",
        "params": [
            {"key": "p", "label": "p", "min": 0.01, "max": 1.0, "value": 0.5, "step": 0.01},
        ],
    },
    "Binomial negativa": {
        "type": "discrete",
        "params": [
            {"key": "r", "label": "r (éxitos)", "min": 1, "max": 100, "value": 5, "step": 1},
            {"key": "p", "label": "p", "min": 0.01, "max": 1.0, "value": 0.5, "step": 0.01},
        ],
    },
    "Hipergeométrica": {
        "type": "discrete",
        "params": [
            {"key": "N", "label": "N (población)", "min": 10, "max": 10000, "value": 50, "step": 1},
            {"key": "K", "label": "K (éxitos en población)", "min": 0, "max": 10000, "value": 20, "step": 1},
            {"key": "n", "label": "n (muestra)", "min": 1, "max": 10000, "value": 10, "step": 1},
        ],
    },
}

def create_rv(name: str, p: dict):
    if name == "Uniform":
        a, b = float(p["a"]), float(p["b"])
        if b <= a:
            b = a + 1e-6
        return stats.uniform(loc=a, scale=b - a)
    if name == "Normal":
        return stats.norm(loc=float(p["mu"]), scale=max(float(p["sigma"]), 1e-9))
    if name == "Exponencial":
        return stats.expon(scale=max(float(p["beta"]), 1e-9))
    if name == "Gamma":
        return stats.gamma(a=max(float(p["alpha"]), 1e-9), scale=max(float(p["theta"]), 1e-9))
    if name == "Beta":
        return stats.beta(a=max(float(p["a"]), 1e-9), b=max(float(p["b"]), 1e-9))
    if name == "Lognormal":
        mu = float(p["mu"])
        sigma = max(float(p["sigma"]), 1e-9)
        return stats.lognorm(s=sigma, scale=np.exp(mu))
    if name == "t de Student":
        return stats.t(df=max(int(p["nu"]), 1))
    if name == "Chi-cuadrado":
        return stats.chi2(df=max(int(p["nu"]), 1))
    if name == "F":
        return stats.f(dfn=max(int(p["df1"]), 1), dfd=max(int(p["df2"]), 1))
    if name == "Bernoulli":
        return stats.bernoulli(min(max(float(p["p"]), 0.0), 1.0))
    if name == "Binomial":
        return stats.binom(n=max(int(p["n"]), 0), p=min(max(float(p["p"]), 0.0), 1.0))
    if name == "Poisson":
        return stats.poisson(mu=max(float(p["lam"]), 1e-9))
    if name == "Geométrica":
        return stats.geom(min(max(float(p["p"]), 1e-9), 1.0))
    if name == "Binomial negativa":
        return stats.nbinom(n=max(int(p["r"]), 1), p=min(max(float(p["p"]), 1e-9), 1.0))
    if name == "Hipergeométrica":
        N = max(int(p["N"]), 1)
        K = min(max(int(p["K"]), 0), N)
        n = min(max(int(p["n"]), 0), N)
        return stats.hypergeom(M=N, n=K, N=n)
    raise ValueError("Distribución no soportada")

def auto_x_range(rv, dist_type: str):
    if dist_type == "continuous":
        x0 = rv.ppf(0.01)
        x1 = rv.ppf(0.99)
        if not np.isfinite(x0):
            x0 = -10.0
        if not np.isfinite(x1):
            x1 = 10.0
        if x1 <= x0:
            x1 = x0 + 1.0
        return float(x0), float(x1)
    x0 = rv.ppf(0.001)
    x1 = rv.ppf(0.999)
    if not np.isfinite(x0):
        x0 = 0
    if not np.isfinite(x1):
        x1 = 20
    x0 = int(np.floor(x0))
    x1 = int(np.ceil(x1))
    if x1 <= x0:
        x1 = x0 + 10
    if x1 - x0 > 400:
        x1 = x0 + 400
    return float(x0), float(x1)

def make_x_grid(rv, dist_type: str, x_min: float, x_max: float):
    if dist_type == "continuous":
        return np.linspace(x_min, x_max, 600)
    return np.arange(int(np.floor(x_min)), int(np.ceil(x_max)) + 1)

st.title("Visualizador interactivo de distribuciones de probabilidad")

with st.sidebar:
    st.header("Controles")
    dist_name = st.selectbox("Distribución", list(DISTRIBUTIONS.keys()))
    dist_info = DISTRIBUTIONS[dist_name]
    dist_type = dist_info["type"]

    params = {}
    st.subheader("Parámetros")
    for pd in dist_info["params"]:
        if isinstance(pd["value"], int) or pd["step"] == 1:
            params[pd["key"]] = st.slider(pd["label"], int(pd["min"]), int(pd["max"]), int(pd["value"]), int(pd["step"]))
        else:
            params[pd["key"]] = st.slider(pd["label"], float(pd["min"]), float(pd["max"]), float(pd["value"]), float(pd["step"]))

    rv = create_rv(dist_name, params)
    ax_mode = st.selectbox("Ejes", ["Fijos (recomendado)", "Auto (se ajustan solos)"])

    x0_auto, x1_auto = auto_x_range(rv, dist_type)

    st.subheader("Rango X")
    if ax_mode.startswith("Fijos"):
        x_min = st.number_input("x mínimo", value=float(x0_auto))
        x_max = st.number_input("x máximo", value=float(x1_auto))
        y_max = st.number_input("y máximo (PDF/PMF)", value=1.0, min_value=0.01)
    else:
        x_min, x_max = float(x0_auto), float(x1_auto)
        y_max = None

    st.subheader("Muestras")
    n = st.slider("Tamaño de muestra (n)", 10, 5000, 200, 10)
    bins = st.slider("Bins (continuas)", 5, 120, 30, 1)
    seed = st.number_input("Semilla (seed) para reproducibilidad", value=123, step=1)
    regenerate = st.checkbox("Regenerar muestra automáticamente al mover parámetros", value=True)
    new_sample = st.button("Generar nueva muestra")

if "sample" not in st.session_state:
    st.session_state.sample = None
if "sample_key" not in st.session_state:
    st.session_state.sample_key = 0

if new_sample:
    st.session_state.sample_key += 1

rng = np.random.default_rng(int(seed) + int(st.session_state.sample_key))

if regenerate or st.session_state.sample is None:
    st.session_state.sample = rv.rvs(size=int(n), random_state=rng)

sample = np.asarray(st.session_state.sample)

x = make_x_grid(rv, dist_type, x_min, x_max)

if dist_type == "continuous":
    y_pdf = rv.pdf(x)
    y_cdf = rv.cdf(x)
else:
    y_pdf = rv.pmf(x)
    y_cdf = rv.cdf(x)
# Estadísticos teóricos vs muestrales
try:
    mean_theo = float(rv.mean())
    var_theo = float(rv.var())
except Exception:
    mean_theo = float("nan")
    var_theo = float("nan")

# Estadísticos de la muestra
mean_samp = float(np.mean(sample))
# Varianza muestral insesgada (ddof=1) si n>1
if len(sample) > 1:
    var_samp = float(np.var(sample, ddof=1))
else:
    var_samp = float("nan")

st.subheader("Estadísticos: teóricos vs muestrales")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Media teórica", f"{mean_theo:.4f}" if np.isfinite(mean_theo) else "NA")
c2.metric("Media muestral", f"{mean_samp:.4f}")

c3.metric("Varianza teórica", f"{var_theo:.4f}" if np.isfinite(var_theo) else "NA")
c4.metric("Varianza muestral", f"{var_samp:.4f}" if np.isfinite(var_samp) else "NA")

c5, c6 = st.columns(2)
diff_mean = abs(mean_samp - mean_theo) if np.isfinite(mean_theo) else float("nan")
diff_var = abs(var_samp - var_theo) if (np.isfinite(var_samp) and np.isfinite(var_theo)) else float("nan")
c5.metric("|Media muestral − teórica|", f"{diff_mean:.4f}" if np.isfinite(diff_mean) else "NA")
c6.metric("|Var muestral − teórica|", f"{diff_var:.4f}" if np.isfinite(diff_var) else "NA")

col1, col2 = st.columns(2)

with col1:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y_pdf, mode="lines", name="Teórica (PDF/PMF)"))

    if dist_type == "continuous":
        fig.add_trace(go.Histogram(
            x=sample,
            nbinsx=int(bins),
            histnorm="probability density",
            name="Muestra (histograma)",
            opacity=0.35
        ))
    else:
        xs, counts = np.unique(sample, return_counts=True)
        pmf_emp = counts / counts.sum() if counts.sum() else counts
        fig.add_trace(go.Bar(x=xs, y=pmf_emp, name="Muestra (PMF empírica)", opacity=0.35))

    fig.update_layout(
        title=f"{dist_name}: PDF/PMF + muestra",
        barmode="overlay",
        height=450
    )
    fig.update_xaxes(range=[float(x_min), float(x_max)])
    if y_max is not None:
        fig.update_yaxes(range=[0, float(y_max)])
    st.plotly_chart(fig, use_container_width=True)

with col2:
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=x, y=y_cdf, mode="lines", name="CDF"))
    fig2.update_layout(title=f"{dist_name}: CDF", height=450)
    fig2.update_xaxes(range=[float(x_min), float(x_max)])
    fig2.update_yaxes(range=[0, 1])
    st.plotly_chart(fig2, use_container_width=True)

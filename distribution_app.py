import numpy as np
import scipy.stats as stats
from bokeh.io import curdoc
from bokeh.layouts import column, row
from bokeh.models import (
    Button,
    CheckboxGroup,
    ColumnDataSource,
    Div,
    Select,
    Slider,
)
from bokeh.plotting import figure


DISTRIBUTIONS = {
    "Uniform": {
        "type": "continuous",
        "params": [
            {"name": "a (mín)", "min": 0.0, "max": 5.0, "value": 0.0, "step": 0.1},
            {"name": "b (máx)", "min": 0.1, "max": 10.0, "value": 1.0, "step": 0.1},
        ],
    },
    "Normal": {
        "type": "continuous",
        "params": [
            {"name": "μ", "min": -5.0, "max": 5.0, "value": 0.0, "step": 0.1},
            {"name": "σ", "min": 0.1, "max": 5.0, "value": 1.0, "step": 0.1},
        ],
    },
    "Exponencial": {
        "type": "continuous",
        "params": [
            {"name": "Escala (β)", "min": 0.1, "max": 5.0, "value": 1.0, "step": 0.1},
        ],
    },
    "Gamma": {
        "type": "continuous",
        "params": [
            {"name": "Forma (α)", "min": 0.5, "max": 10.0, "value": 2.0, "step": 0.1},
            {"name": "Escala (θ)", "min": 0.1, "max": 5.0, "value": 1.0, "step": 0.1},
        ],
    },
    "Beta": {
        "type": "continuous",
        "params": [
            {"name": "α", "min": 0.1, "max": 10.0, "value": 2.0, "step": 0.1},
            {"name": "β", "min": 0.1, "max": 10.0, "value": 2.0, "step": 0.1},
        ],
    },
    "Lognormal": {
        "type": "continuous",
        "params": [
            {"name": "μ (ln)", "min": -2.0, "max": 2.0, "value": 0.0, "step": 0.1},
            {"name": "σ (ln)", "min": 0.1, "max": 2.0, "value": 0.5, "step": 0.1},
        ],
    },
    "t de Student": {
        "type": "continuous",
        "params": [
            {"name": "ν (grados de libertad)", "min": 1, "max": 30, "value": 5, "step": 1},
        ],
    },
    "Chi-cuadrado": {
        "type": "continuous",
        "params": [
            {"name": "ν (grados de libertad)", "min": 1, "max": 30, "value": 5, "step": 1},
        ],
    },
    "F": {
        "type": "continuous",
        "params": [
            {"name": "df₁ (numerador)", "min": 1, "max": 30, "value": 5, "step": 1},
            {"name": "df₂ (denominador)", "min": 1, "max": 30, "value": 10, "step": 1},
        ],
    },

    "Bernoulli": {
        "type": "discrete",
        "params": [
            {"name": "p", "min": 0.0, "max": 1.0, "value": 0.5, "step": 0.01},
        ],
    },
    "Binomial": {
        "type": "discrete",
        "params": [
            {"name": "n", "min": 1, "max": 100, "value": 10, "step": 1},
            {"name": "p", "min": 0.0, "max": 1.0, "value": 0.5, "step": 0.01},
        ],
    },
    "Poisson": {
        "type": "discrete",
        "params": [
            {"name": "λ", "min": 0.1, "max": 20.0, "value": 3.0, "step": 0.1},
        ],
    },
    "Geométrica": {
        "type": "discrete",
        "params": [
            {"name": "p", "min": 0.0, "max": 1.0, "value": 0.5, "step": 0.01},
        ],
    },
    "Binomial negativa": {
        "type": "discrete",
        "params": [
            {"name": "r (éxitos)", "min": 1, "max": 20, "value": 5, "step": 1},
            {"name": "p", "min": 0.0, "max": 1.0, "value": 0.5, "step": 0.01},
        ],
    },
    "Hipergeométrica": {
        "type": "discrete",
        "params": [
            {"name": "N (población)", "min": 10, "max": 200, "value": 50, "step": 1},
            {"name": "K (éxitos en población)", "min": 1, "max": 50, "value": 20, "step": 1},
            {"name": "n (muestra)", "min": 1, "max": 50, "value": 10, "step": 1},
        ],
    },
}


def create_distribution(name, params):
    if name == "Uniform":
        a, b = params
        if b <= a:
            b = a + 1e-6
        return stats.uniform(loc=a, scale=b - a)
    elif name == "Normal":
        mu, sigma = params
        sigma = max(sigma, 1e-6)
        return stats.norm(loc=mu, scale=sigma)
    elif name == "Exponencial":
        (scale,) = params
        scale = max(scale, 1e-6)
        return stats.expon(scale=scale)
    elif name == "Gamma":
        alpha, theta = params
        alpha = max(alpha, 1e-6)
        theta = max(theta, 1e-6)
        return stats.gamma(a=alpha, scale=theta)
    elif name == "Beta":
        a, b = params
        a = max(a, 1e-6)
        b = max(b, 1e-6)
        return stats.beta(a=a, b=b)
    elif name == "Lognormal":
        mu, sigma = params
        sigma = max(sigma, 1e-6)
        return stats.lognorm(s=sigma, scale=np.exp(mu))
    elif name == "t de Student":
        (df,) = params
        df = max(df, 1)
        return stats.t(df)
    elif name == "Chi-cuadrado":
        (df,) = params
        df = max(df, 1)
        return stats.chi2(df)
    elif name == "F":
        df1, df2 = params
        df1 = max(df1, 1)
        df2 = max(df2, 1)
        return stats.f(df1, df2)
    elif name == "Bernoulli":
        (p,) = params
        p = min(max(p, 0.0), 1.0)
        return stats.bernoulli(p)
    elif name == "Binomial":
        n, p = params
        n = max(int(n), 0)
        p = min(max(p, 0.0), 1.0)
        return stats.binom(n, p)
    elif name == "Poisson":
        (lam,) = params
        lam = max(lam, 1e-6)
        return stats.poisson(mu=lam)
    elif name == "Geométrica":
        (p,) = params
        p = min(max(p, 0.0), 1.0)
        return stats.geom(p)
    elif name == "Binomial negativa":
        r, p = params
        r = max(int(r), 1)
        p = min(max(p, 0.0), 1.0)
        return stats.nbinom(r, p)
    elif name == "Hipergeométrica":
        N, K, n = params
        N = max(int(N), 1)
        K = min(max(int(K), 0), N)
        n = min(max(int(n), 0), N)
        return stats.hypergeom(M=N, n=K, N=n)
    else:
        raise ValueError(f"Distribución desconocida: {name}")


def compute_range(rv, dist_type):
    if dist_type == "continuous":
        try:
            x_min = rv.ppf(0.01)
            x_max = rv.ppf(0.99)
        except Exception:
            x_min, x_max = -10.0, 10.0
        if not np.isfinite(x_min):
            x_min = -10.0
        if not np.isfinite(x_max):
            x_max = 10.0
        if x_max <= x_min:
            x_max = x_min + 1.0
        return np.linspace(x_min, x_max, 400)
    else:
        try:
            x_min = rv.ppf(0.001)
            x_max = rv.ppf(0.999)
        except Exception:
            x_min, x_max = 0, 20
        x_min = int(np.floor(x_min))
        x_max = int(np.ceil(x_max))
        if x_max <= x_min:
            x_max = x_min + 10
        if x_max - x_min > 200:
            x_max = x_min + 200
        return np.arange(x_min, x_max + 1)


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


distribution_names = list(DISTRIBUTIONS.keys())
dist_select = Select(title="Distribución", value=distribution_names[1], options=distribution_names)

range_mode = Select(
    title="Ejes en la gráfica",
    value="Fijos (recomendado)",
    options=["Fijos (recomendado)", "Auto (se ajustan solos)"],
)

xmin_slider = Slider(title="x mínimo", start=-50.0, end=50.0, value=-5.0, step=0.5)
xmax_slider = Slider(title="x máximo", start=-50.0, end=50.0, value=5.0, step=0.5)
ymax_slider = Slider(title="y máximo (PDF/PMF)", start=0.1, end=5.0, value=1.0, step=0.1)

sample_controls_title = Div(text="<h3>Muestras aleatorias</h3>")
sample_n = Slider(title="Tamaño de muestra (n)", start=10, end=5000, value=200, step=10)
hist_bins = Slider(title="Bins del histograma (continuas)", start=5, end=100, value=30, step=1)
auto_resample = CheckboxGroup(labels=["Regenerar muestra automáticamente al mover parámetros"], active=[])
draw_sample_btn = Button(label="Generar nueva muestra", button_type="primary")

max_param_count = max(len(info["params"]) for info in DISTRIBUTIONS.values())
param_sliders = []
for i in range(max_param_count):
    slider = Slider(title=f"Param {i+1}", start=0.0, end=1.0, value=0.0, step=0.1)
    slider.visible = False
    param_sliders.append(slider)

source_pdf = ColumnDataSource(data=dict(x=[], y=[]))
source_cdf = ColumnDataSource(data=dict(x=[], y=[]))

source_hist = ColumnDataSource(data=dict(left=[], right=[], top=[]))
source_emp = ColumnDataSource(data=dict(x=[], top=[]))

p_pdf = figure(height=300, width=600, title="", x_axis_label="x", y_axis_label="PDF/PMF")
p_pdf.line("x", "y", source=source_pdf, line_width=2, color="navy")
hist_quad = p_pdf.quad(top="top", bottom=0, left="left", right="right", source=source_hist, alpha=0.25)
emp_bars = p_pdf.vbar(x="x", top="top", width=0.8, source=source_emp, alpha=0.25)

p_cdf = figure(height=300, width=600, title="", x_axis_label="x", y_axis_label="CDF")
p_cdf.line("x", "y", source=source_cdf, line_width=2, color="forestgreen")
p_cdf.y_range.start = 0
p_cdf.y_range.end = 1

_latest_sample = None


def _current_param_values(dist_name: str):
    info = DISTRIBUTIONS[dist_name]
    values = []
    for i, _pdef in enumerate(info["params"]):
        v = param_sliders[i].value
        if param_sliders[i].step >= 1:
            v = int(round(v))
            param_sliders[i].value = v
        values.append(v)
    return values


def _set_fixed_axis_defaults_from_current_dist():
    dist_name = dist_select.value
    info = DISTRIBUTIONS[dist_name]
    rv = create_distribution(dist_name, _current_param_values(dist_name))
    x_auto = compute_range(rv, info["type"])

    x_lo = float(np.min(x_auto))
    x_hi = float(np.max(x_auto))
    if x_hi <= x_lo:
        x_hi = x_lo + 1.0

    xmin_slider.value = clamp(x_lo, xmin_slider.start, xmin_slider.end)
    xmax_slider.value = clamp(x_hi, xmax_slider.start, xmax_slider.end)

    if info["type"] == "continuous":
        y = rv.pdf(x_auto)
    else:
        y = rv.pmf(x_auto)

    y_guess = float(np.nanmax(y)) if len(y) else 1.0
    if not np.isfinite(y_guess) or y_guess <= 0:
        y_guess = 1.0

    ymax_slider.value = clamp(max(0.2, 1.25 * y_guess), ymax_slider.start, ymax_slider.end)


def _apply_axis_mode():
    fixed = range_mode.value.startswith("Fijos")
    xmin_slider.visible = fixed
    xmax_slider.visible = fixed
    ymax_slider.visible = fixed

    if fixed:
        x0 = xmin_slider.value
        x1 = xmax_slider.value
        if x1 <= x0:
            x1 = x0 + 1.0
            xmax_slider.value = x1

        p_pdf.x_range.start = x0
        p_pdf.x_range.end = x1
        p_cdf.x_range.start = x0
        p_cdf.x_range.end = x1

        p_pdf.y_range.start = 0
        p_pdf.y_range.end = ymax_slider.value
    else:
        p_pdf.x_range.start = None
        p_pdf.x_range.end = None
        p_cdf.x_range.start = None
        p_cdf.x_range.end = None
        p_pdf.y_range.start = None
        p_pdf.y_range.end = None


def _draw_sample(rv, dist_type):
    global _latest_sample
    n = max(1, int(sample_n.value))
    sample = rv.rvs(size=n)
    _latest_sample = sample

    if dist_type == "continuous":
        bins = max(2, int(hist_bins.value))
        counts, edges = np.histogram(sample, bins=bins, density=True)
        left = edges[:-1]
        right = edges[1:]
        source_hist.data = dict(left=left, right=right, top=counts)
        source_emp.data = dict(x=[], top=[])
        hist_quad.visible = True
        emp_bars.visible = False
    else:
        xs, counts = np.unique(sample, return_counts=True)
        pmf = counts / counts.sum() if counts.sum() else counts
        source_emp.data = dict(x=xs, top=pmf)
        source_hist.data = dict(left=[], right=[], top=[])
        emp_bars.visible = True
        hist_quad.visible = False


def update_param_widgets(*args):
    dist_name = dist_select.value
    info = DISTRIBUTIONS[dist_name]
    params = info["params"]
    for i, slider in enumerate(param_sliders):
        if i < len(params):
            p = params[i]
            slider.title = p["name"]
            slider.start = p["min"]
            slider.end = p["max"]
            slider.value = p["value"]
            slider.step = p.get("step", 1 if isinstance(p["min"], int) and isinstance(p["max"], int) else 0.1)
            slider.visible = True
        else:
            slider.visible = False
    update()


def update(*args):
    dist_name = dist_select.value
    info = DISTRIBUTIONS[dist_name]
    param_values = _current_param_values(dist_name)
    rv = create_distribution(dist_name, param_values)
    x = compute_range(rv, info["type"])

    if info["type"] == "continuous":
        y_pdf = rv.pdf(x)
        y_cdf = rv.cdf(x)
    else:
        y_pdf = rv.pmf(x)
        y_cdf = rv.cdf(x)

    source_pdf.data = dict(x=x, y=y_pdf)
    source_cdf.data = dict(x=x, y=y_cdf)

    p_pdf.title.text = f"Función de densidad/masa de {dist_name}"
    p_cdf.title.text = f"Función de distribución acumulada de {dist_name}"

    _apply_axis_mode()

    if 0 in auto_resample.active:
        _draw_sample(rv, info["type"])


def _on_dist_change(attr, old, new):
    update_param_widgets()
    if range_mode.value.startswith("Fijos"):
        _set_fixed_axis_defaults_from_current_dist()
        _apply_axis_mode()


dist_select.on_change("value", _on_dist_change)


def _on_range_mode_change(attr, old, new):
    if new.startswith("Fijos"):
        _set_fixed_axis_defaults_from_current_dist()
    _apply_axis_mode()


range_mode.on_change("value", _on_range_mode_change)


def _on_fixed_range_change(attr, old, new):
    if range_mode.value.startswith("Fijos"):
        _apply_axis_mode()


xmin_slider.on_change("value", _on_fixed_range_change)
xmax_slider.on_change("value", _on_fixed_range_change)
ymax_slider.on_change("value", _on_fixed_range_change)


def _on_draw_sample():
    dist_name = dist_select.value
    info = DISTRIBUTIONS[dist_name]
    rv = create_distribution(dist_name, _current_param_values(dist_name))
    _draw_sample(rv, info["type"])


draw_sample_btn.on_click(_on_draw_sample)


def _on_sample_controls_change(attr, old, new):
    if 0 in auto_resample.active:
        _on_draw_sample()


sample_n.on_change("value", _on_sample_controls_change)
hist_bins.on_change("value", _on_sample_controls_change)
auto_resample.on_change("active", _on_sample_controls_change)

for slider in param_sliders:
    slider.on_change("value", lambda attr, old, new: update())

update_param_widgets()
_set_fixed_axis_defaults_from_current_dist()
_apply_axis_mode()

title_div = Div(text="<h2>Visualizador interactivo de distribuciones de probabilidad</h2>")
description_div = Div(
    text=(
        "<p>Seleccione una distribución y ajuste sus parámetros para ver cómo cambian "
        "la función de densidad o masa (PDF/PMF) y la función de distribución acumulada (CDF).<br>"
        "Ahora también puede generar muestras aleatorias y ver su histograma (o PMF empírica).</p>"
    )
)

controls = column(
    dist_select,
    range_mode,
    xmin_slider,
    xmax_slider,
    ymax_slider,
    Div(text="<hr>"),
    sample_controls_title,
    sample_n,
    hist_bins,
    auto_resample,
    draw_sample_btn,
    *param_sliders,
    width=320,
)

plots = column(p_pdf, p_cdf)
curdoc().add_root(column(title_div, description_div, row(controls, plots)))
curdoc().title = "Visualizador de Distribuciones"
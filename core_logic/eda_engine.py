"""
Exploratory Data Analysis engine.

Builds a small, deliberately messy dataset of apartment listings and provides the
cleaning, imputation and plotting helpers used in the EDA lecture.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.impute import KNNImputer

PALETTE = ["#4F46E5", "#10B981", "#F59E0B", "#EF4444", "#0EA5E9", "#8B5CF6"]
DISTRICTS = ["Södermalm", "Kungsholmen", "Vasastan", "Bromma"]


def _style(fig, **kwargs):
    fig.update_layout(plot_bgcolor='white', paper_bgcolor='white', **kwargs)
    fig.update_xaxes(gridcolor='#E5E7EB')
    fig.update_yaxes(gridcolor='#E5E7EB')
    return fig


# ---------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------
def generate_messy_dataset(n_samples=300, seed=42):
    """
    Synthetic apartment listings with realistic problems:
      - duplicated rows
      - inconsistent category labels ("södermalm", "Södermalm ", "Kungsholm")
      - impossible values (area of 0 m², negative building age) and a typo outlier
      - missing values of three kinds:
          area_m2  : missing completely at random (MCAR)
          age_years: missing more often in Bromma (missing at random, MAR)
          floor    : high floors more often left blank (missing not at random, MNAR)
    """
    rng = np.random.default_rng(seed)
    district = rng.choice(DISTRICTS, n_samples, p=[0.3, 0.25, 0.25, 0.2])
    rooms = rng.choice([1, 2, 3, 4, 5], n_samples, p=[0.2, 0.35, 0.25, 0.15, 0.05])
    area = np.round(rooms * 22 + rng.normal(8, 7, n_samples)).clip(15)
    age = np.round(rng.gamma(3, 18, n_samples)).clip(0, 150)
    floor = rng.integers(0, 9, n_samples)
    balcony = rng.random(n_samples) < 0.45
    premium = pd.Series(district).map({"Södermalm": 1.25, "Kungsholmen": 1.2, "Vasastan": 1.3, "Bromma": 0.85}).values
    price = np.round(area * 62 * premium * (1 - age / 600) * np.exp(rng.normal(0, 0.18, n_samples)) + 300 * balcony)

    df = pd.DataFrame({
        "district": district, "rooms": rooms, "area_m2": area, "age_years": age,
        "floor": floor.astype(float), "balcony": balcony, "price_kSEK": price,
    })

    # Inconsistent labels
    idx = rng.choice(n_samples, 30, replace=False)
    variants = {"Södermalm": ["södermalm", "Södermalm ", "SÖDERMALM"], "Kungsholmen": ["Kungsholm", "kungsholmen"],
                "Vasastan": ["vasastan", "Vasastan "], "Bromma": ["bromma"]}
    for i in idx:
        df.loc[i, "district"] = rng.choice(variants[df.loc[i, "district"]])

    # Impossible values and a typo (an extra zero)
    df.loc[rng.choice(n_samples, 3, replace=False), "area_m2"] = 0
    df.loc[rng.choice(n_samples, 2, replace=False), "age_years"] = -5
    df.loc[rng.integers(n_samples), "area_m2"] = 650

    # Missing values
    df.loc[rng.random(n_samples) < 0.06, "area_m2"] = np.nan                              # MCAR
    is_bromma = df["district"].str.strip().str.lower().eq("bromma")
    df.loc[rng.random(n_samples) < np.where(is_bromma, 0.35, 0.05), "age_years"] = np.nan  # MAR
    df.loc[rng.random(n_samples) < np.where(df["floor"] >= 6, 0.5, 0.05), "floor"] = np.nan  # MNAR

    # Duplicated rows
    dupes = df.sample(12, random_state=seed)
    df = pd.concat([df, dupes], ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


def clean_dataset(df):
    """
    Applies the standard cleaning steps and returns (cleaned_df, log), where log is a list of
    human-readable descriptions of what changed.
    """
    out = df.copy()
    log = []

    before = out["district"].nunique()
    out["district"] = out["district"].str.strip().str.title().replace({"Kungsholm": "Kungsholmen"})
    log.append(f"Standardized district labels: {before} spellings → {out['district'].nunique()} districts")

    n = len(out)
    out = out.drop_duplicates().reset_index(drop=True)
    log.append(f"Dropped {n - len(out)} duplicated rows")

    bad_area = (out["area_m2"] <= 10) | (out["area_m2"] > 400)
    bad_age = out["age_years"] < 0
    out.loc[bad_area, "area_m2"] = np.nan
    out.loc[bad_age, "age_years"] = np.nan
    log.append(f"Set {int(bad_area.sum())} impossible areas and {int(bad_age.sum())} negative ages to missing")
    return out, log


def impute(df, columns, strategy="median", n_neighbors=5):
    """
    Fills missing values in `columns`.
      'drop'  : remove rows with any missing value in `columns`
      'mean' / 'median' : replace with the column mean / median
      'knn'   : replace with the average of the k most similar rows (using all numeric columns)
    Note: in a real project, fit the imputer on the training split only.
    """
    out = df.copy()
    if strategy == "drop":
        return out.dropna(subset=columns)
    if strategy in ("mean", "median"):
        for c in columns:
            out[c] = out[c].fillna(getattr(out[c], strategy)())
        return out
    if strategy == "knn":
        num = out.select_dtypes("number").columns
        out[num] = KNNImputer(n_neighbors=n_neighbors).fit_transform(out[num])
        return out
    raise ValueError(f"Unknown strategy: {strategy}")


def iqr_fences(series, k=1.5):
    """Tukey's rule: values below Q1 - k·IQR or above Q3 + k·IQR are flagged as outliers."""
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


# ---------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------
def plot_category_cleanup(raw, clean, column="district"):
    """Value counts of a categorical column before and after cleaning."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Before cleaning", "After cleaning"),
                        horizontal_spacing=0.12)
    for j, frame in enumerate([raw, clean], start=1):
        counts = frame[column].value_counts()
        labels = [repr(v) if j == 1 else v for v in counts.index]
        fig.add_trace(go.Bar(y=labels, x=counts.values, orientation='h', showlegend=False,
                             marker_color=PALETTE[0] if j == 2 else '#9CA3AF'), row=1, col=j)
        fig.update_yaxes(autorange="reversed", row=1, col=j)
        fig.update_xaxes(title_text="rows", row=1, col=j)
    return _style(fig, title=dict(text=f"<b>Inconsistent labels in '{column}'</b>", font=dict(size=16)), margin=dict(t=100))


def plot_missing_values(df):
    """Left: percentage missing per column. Right: missingness map (one row per record, dark = missing)."""
    pct = df.isna().mean().mul(100).sort_values(ascending=False)
    fig = make_subplots(rows=1, cols=2, column_widths=[0.4, 0.6], horizontal_spacing=0.1,
                        subplot_titles=("% missing per column", "Missingness map (rows sorted by district)"))
    fig.add_trace(go.Bar(y=pct.index, x=pct.values, orientation='h', marker_color=PALETTE[3], showlegend=False,
                         text=[f"{v:.1f}%" for v in pct.values], textposition='outside'), row=1, col=1)
    fig.update_yaxes(autorange="reversed", row=1, col=1)
    fig.update_xaxes(range=[0, max(pct.max() * 1.3, 5)], title_text="% missing", row=1, col=1)

    ordered = df.sort_values("district")
    fig.add_trace(go.Heatmap(z=ordered.isna().astype(int).T.values, x=np.arange(len(ordered)), y=df.columns,
                             colorscale=[[0, '#EEF2FF'], [1, '#1E1B4B']], showscale=False, hoverinfo='skip'),
                  row=1, col=2)
    fig.update_xaxes(title_text="record", showticklabels=False, row=1, col=2)
    return _style(fig, title=dict(text="<b>Where is data missing?</b>", font=dict(size=16)), margin=dict(t=100))


def imputation_summary(df, column, strategies=("mean", "median", "knn"), n_neighbors=5):
    """
    Table comparing a column's mean, median and standard deviation on the observed values
    and after each imputation strategy. Single-value imputation shrinks the spread.
    """
    rows = {"observed only": df[column].dropna()}
    for s in strategies:
        rows[f"{s} imputation"] = impute(df, [column], s, n_neighbors=n_neighbors)[column]
    return pd.DataFrame({name: {"n": int(v.notna().sum()), "mean": v.mean(), "median": v.median(), "std": v.std()}
                         for name, v in rows.items()}).T.round(2)


def plot_imputation_comparison(df, column="age_years", strategies=("mean", "median", "knn"), n_neighbors=5):
    """
    Histograms of a column after each imputation strategy, with the filled-in values
    stacked in a different colour so you can see what each method invents.
    """
    missing = df[column].isna()
    fig = make_subplots(rows=1, cols=len(strategies) + 1, shared_yaxes=True, horizontal_spacing=0.03,
                        subplot_titles=["Observed only"] + [f"{s.upper() if s == 'knn' else s.title()} imputation"
                                                            for s in strategies])
    lo, hi = float(df[column].min()), float(df[column].max())
    bins = dict(start=lo, end=hi + 1, size=max(1.0, round((hi - lo) / 25)))
    fig.add_trace(go.Histogram(x=df.loc[~missing, column], xbins=bins, marker_color=PALETTE[0], name='Observed',
                               showlegend=True), row=1, col=1)
    for j, s in enumerate(strategies, start=2):
        filled = impute(df, [column], s, n_neighbors=n_neighbors)[column]
        fig.add_trace(go.Histogram(x=filled[~missing], xbins=bins, marker_color=PALETTE[0], showlegend=False),
                      row=1, col=j)
        fig.add_trace(go.Histogram(x=filled[missing], xbins=bins, marker_color=PALETTE[2], name='Imputed',
                                   showlegend=(j == 2)), row=1, col=j)
        fig.update_xaxes(title_text=column, row=1, col=j)
    fig.update_xaxes(title_text=column, row=1, col=1)
    fig.update_yaxes(title_text="count", row=1, col=1)
    return _style(fig, barmode='stack', title=dict(
        text=f"<b>Imputing '{column}' ({int(missing.sum())} missing values)</b>", font=dict(size=16)),
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1))


def plot_distribution(df, column, nbins=30):
    """Histogram with a box plot on top, plus mean and median lines."""
    s = df[column].dropna()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.2, 0.8], vertical_spacing=0.03)
    fig.add_trace(go.Box(x=s, marker_color=PALETTE[0], name='', showlegend=False, boxpoints='outliers'), row=1, col=1)
    fig.add_trace(go.Histogram(x=s, nbinsx=nbins, marker_color=PALETTE[0], opacity=0.85, showlegend=False),
                  row=2, col=1)
    for val, name, color, pos in [(s.mean(), "mean", PALETTE[3], "top right"),
                                  (s.median(), "median", PALETTE[1], "top left")]:
        fig.add_vline(x=val, line=dict(color=color, width=3, dash='dash'), row=2, col=1,
                      annotation_text=f"{name} = {val:,.0f}", annotation_position=pos,
                      annotation_font_color=color)
    fig.update_xaxes(title_text=column, row=2, col=1)
    fig.update_yaxes(title_text="count", row=2, col=1)
    fig.update_yaxes(showticklabels=False, row=1, col=1)
    return _style(fig, title=dict(text=f"<b>Distribution of '{column}'</b><br><span style='font-size:12px;"
                                       f"color:gray'>skewness = {s.skew():.2f}</span>", font=dict(size=16)))


def plot_skew_comparison(df, column):
    """The same variable on its raw scale and after a log transform."""
    s = df[column].dropna()
    s = s[s > 0]
    logged = np.log(s)
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.08,
                        subplot_titles=(f"Raw: skewness {s.skew():.2f}", f"log({column}): skewness {logged.skew():.2f}"))
    fig.add_trace(go.Histogram(x=s, nbinsx=30, marker_color=PALETTE[0], showlegend=False), row=1, col=1)
    fig.add_trace(go.Histogram(x=logged, nbinsx=30, marker_color=PALETTE[1], showlegend=False), row=1, col=2)
    fig.update_xaxes(title_text=column, row=1, col=1)
    fig.update_xaxes(title_text=f"log({column})", row=1, col=2)
    fig.update_yaxes(title_text="count", row=1, col=1)
    return _style(fig, title=dict(text="<b>Taming a skewed variable</b>", font=dict(size=16)))


def plot_outliers_iqr(df, column, k=1.5):
    """Strip plot with the IQR fences (Q1 - k·IQR, Q3 + k·IQR) drawn and flagged points highlighted."""
    s = df[column].dropna()
    lo, hi = iqr_fences(s, k)
    flagged = (s < lo) | (s > hi)
    rng = np.random.default_rng(0)
    jitter = rng.uniform(-0.3, 0.3, len(s))
    fig = go.Figure()
    fig.add_trace(go.Box(x=s, y0=0, name='', marker_color='#9CA3AF', boxpoints=False, showlegend=False))
    fig.add_trace(go.Scatter(x=s[~flagged], y=jitter[~flagged.values] + 1, mode='markers', name='Within fences',
                             marker=dict(color=PALETTE[0], size=7, opacity=0.6)))
    fig.add_trace(go.Scatter(x=s[flagged], y=jitter[flagged.values] + 1, mode='markers', name='Flagged outliers',
                             marker=dict(color=PALETTE[3], size=10, symbol='diamond')))
    for val, label in [(lo, f"Q1 − {k:g}·IQR"), (hi, f"Q3 + {k:g}·IQR")]:
        fig.add_vline(x=val, line=dict(color=PALETTE[3], dash='dash'), annotation_text=f"{label} = {val:,.0f}",
                      annotation_position="top")
    fig.update_yaxes(visible=False)
    fig.update_xaxes(title_text=column)
    return _style(fig, title=dict(text=f"<b>Outliers in '{column}' (IQR rule)</b><br><span style='font-size:12px;"
                                       f"color:gray'>{int(flagged.sum())} of {len(s)} values flagged</span>",
                                  font=dict(size=16)),
                  legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))


def plot_correlation_heatmap(df):
    """Annotated Pearson correlation matrix of the numeric columns."""
    corr = df.select_dtypes(["number", "bool"]).astype(float).corr().round(2)
    fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.columns, zmin=-1, zmax=1,
                               colorscale='RdBu', text=corr.values, texttemplate="%{text}",
                               colorbar=dict(title="r")))
    fig.update_yaxes(autorange="reversed")
    return _style(fig, title=dict(text="<b>Correlation matrix (Pearson r)</b>", font=dict(size=16)))


def plot_scatter_relation(df, x, y, color=None):
    """Scatter plot of two variables, optionally coloured by a category, with a least-squares line."""
    d = df[[x, y] + ([color] if color else [])].dropna()
    fig = go.Figure()
    groups = d.groupby(color) if color else [("all", d)]
    for k, (name, g) in enumerate(groups):
        fig.add_trace(go.Scatter(x=g[x], y=g[y], mode='markers', name=str(name),
                                 marker=dict(color=PALETTE[k % len(PALETTE)], size=8, opacity=0.7)))
    slope, intercept = np.polyfit(d[x], d[y], 1)
    xs = np.linspace(d[x].min(), d[x].max(), 50)
    fig.add_trace(go.Scatter(x=xs, y=slope * xs + intercept, mode='lines', name='Linear trend',
                             line=dict(color='#111827', width=3, dash='dash')))
    r = d[x].corr(d[y])
    fig.update_xaxes(title_text=x)
    fig.update_yaxes(title_text=y)
    return _style(fig, title=dict(text=f"<b>{y} vs {x}</b><br><span style='font-size:12px;color:gray'>"
                                       f"Pearson r = {r:.2f}</span>", font=dict(size=16)))


def plot_box_by_category(df, numeric, category):
    """Distribution of a numeric variable within each category."""
    fig = go.Figure()
    order = df.groupby(category)[numeric].median().sort_values().index
    for k, cat in enumerate(order):
        fig.add_trace(go.Box(y=df.loc[df[category] == cat, numeric], name=str(cat),
                             marker_color=PALETTE[k % len(PALETTE)], boxmean=True))
    fig.update_yaxes(title_text=numeric)
    return _style(fig, showlegend=False, title=dict(text=f"<b>{numeric} by {category}</b>", font=dict(size=16)))


def plot_anscombe():
    """Anscombe's quartet: four datasets with (almost) identical summary statistics."""
    x = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
    data = {
        "I": (x, [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]),
        "II": (x, [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74]),
        "III": (x, [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73]),
        "IV": ([8, 8, 8, 8, 8, 8, 8, 19, 8, 8, 8], [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89]),
    }
    fig = make_subplots(rows=1, cols=4, shared_yaxes=True, horizontal_spacing=0.03,
                        subplot_titles=[f"Dataset {k}" for k in data])
    for j, (k, (xs, ys)) in enumerate(data.items(), start=1):
        xs, ys = np.array(xs, float), np.array(ys)
        slope, intercept = np.polyfit(xs, ys, 1)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode='markers', showlegend=False,
                                 marker=dict(color=PALETTE[0], size=10)), row=1, col=j)
        fig.add_trace(go.Scatter(x=[3, 20], y=[intercept + 3 * slope, intercept + 20 * slope], mode='lines',
                                 showlegend=False, line=dict(color=PALETTE[3], width=2)), row=1, col=j)
        fig.add_annotation(x=11.5, y=13.3, row=1, col=j, showarrow=False, font=dict(size=11),
                           text=f"mean y = {ys.mean():.2f}<br>r = {np.corrcoef(xs, ys)[0, 1]:.2f}")
        fig.update_xaxes(range=[3, 20], title_text="x", row=1, col=j)
    fig.update_yaxes(range=[2, 14], title_text="y", row=1, col=1)
    return _style(fig, title=dict(text="<b>Anscombe's quartet: same statistics, different stories</b>",
                                  font=dict(size=16)))

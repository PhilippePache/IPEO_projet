"""
utils_aurelie.py - Evaluation tools for Chl-a gap filling (ENV-540)

PIPELINE
    1. make_pairs()      -> which donor day gives the artificial cloud for each day
    2. a METHOD          -> any function method(t, input_mask) -> image (240,127) in log10 Chl-a
    3. evaluate()        -> scores a method on the hidden pixels (same for ALL methods)
    4. compare(), summarize(), report_table() ... -> tables
    5. plot_*()          -> figures

HOW TO PLUG A NEW METHOD (climatology, CNN, ...)
    Write a "factory" that stores what the method needs and returns method(t, input_mask):

        def make_my_method(ds_eval, ...):
            chl = ds_eval.CHL.values                 # log10 Chl-a, NaN = cloud/land
            def method(t, input_mask):               # t = position of the day in ds_eval
                # input_mask (bool): the ONLY pixels of day t you may use.
                # Neighbouring days and SST are allowed, hidden pixels of day t are not.
                return prediction                    # (240,127) array, log10 Chl-a
            return method

    CNN reminder: output must be un-standardised (pred * chl_std + chl_mean) and in log10.
    Then:  res = evaluate(method, ds_eval, ds_pool, pairs)

CONVENTIONS
    - All values are in log10(Chl-a).  Error = prediction - truth.
    - ds_eval: dataset being scored (val 2019 now, test 2020 at the end).
    - ds_pool: dataset the donor days come from (train years).
    - pairs: table from make_pairs(); share the SAME pairs between all methods.
    - results_dict = {'Method name': result of evaluate(), ...} (same names in acc_dict).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from matplotlib.colors import LogNorm
from src.visualisation import style_map_axis, PROJ

SEASON = {12: 'DJF', 1: 'DJF', 2: 'DJF', 3: 'MAM', 4: 'MAM', 5: 'MAM',
          6: 'JJA', 7: 'JJA', 8: 'JJA', 9: 'SON', 10: 'SON', 11: 'SON'}
SEASONS = ['DJF', 'MAM', 'JJA', 'SON', 'All']


# =====================================================================
# 1. ARTIFICIAL CLOUDS: donor pairs
# =====================================================================
def make_pairs(ds_eval, ds_pool, seed=0):
    """For each day of ds_eval, pick a donor day of ds_pool with the same day of year.
    The cloud mask of the donor day is applied to ds_eval's day.
    Returns a DataFrame with columns: date, donor_date."""
    rng = np.random.default_rng(seed)
    doy_eval = ds_eval.time.dt.dayofyear.values
    doy_pool = ds_pool.time.dt.dayofyear.values

    rows = []
    for t in range(len(ds_eval.time)):
        candidates = np.where(doy_pool == doy_eval[t])[0]
        if len(candidates) == 0:                      # day 366 case
            candidates = np.where(doy_pool == doy_eval[t] - 1)[0]
        donor_pos = rng.choice(candidates)
        rows.append((ds_eval.time.values[t], ds_pool.time.values[donor_pos]))
    return pd.DataFrame(rows, columns=["date", "donor_date"])


# =====================================================================
# 2. METHOD: spatial interpolation
# =====================================================================
def spatial_interpolation(chl, input_mask, ocean):
    """Fill hidden sea pixels from the visible pixels of the SAME day.
    chl: (240,127) log10 Chl-a, NaN allowed
    input_mask: bool, pixels the method may use
    ocean: bool numpy array, sea pixels
    Linear interpolation, nearest neighbour where linear gives NaN (outside the convex hull).
    Returns the filled image, or None if fewer than 3 usable pixels."""
    out = chl.copy()
    known = input_mask & ocean
    if known.sum() < 3:
        return None

    known_coords = np.column_stack(np.where(known))
    known_values = chl[known]

    to_fill = ocean & ~input_mask
    query_coords = np.column_stack(np.where(to_fill))

    est_lin = LinearNDInterpolator(known_coords, known_values)(query_coords)
    est_near = NearestNDInterpolator(known_coords, known_values)(query_coords)
    out[to_fill] = np.where(np.isnan(est_lin), est_near, est_lin)
    return out


def make_spatial_method(ds_eval, ocean):
    """Wraps spatial_interpolation into method(t, input_mask) for evaluate()."""
    chl = ds_eval.CHL.values
    def method(t, input_mask):
        chl_visible = np.where(input_mask, chl[t], np.nan)
        return spatial_interpolation(chl_visible, input_mask, ocean)
    return method


# =====================================================================
# 3. EVALUATION (identical for ALL methods)
# =====================================================================
def evaluate(method, ds_eval, ds_pool, pairs):
    """Score a method day by day, only on the pixels hidden by the artificial cloud.
    method(t, input_mask) -> predicted image (240,127) in log10 Chl-a; None = day skipped.
    input_mask = observed on the day AND on the donor day  (what the method may see)
    eval_mask  = observed on the day, hidden by the donor  (what we score)
    Returns one row per day: date, n (scored pixels), sse, sum_err, frac (share of observed
    pixels that were hidden). Sums are stored so they can be pooled over any group of days."""
    chl_all = ds_eval.CHL.values
    valid_all = ds_eval.CHL_mask.values
    donor_all = ds_pool.CHL_mask.sel(time=pairs.donor_date.values).values

    records, n_skipped = [], 0
    for t in range(len(pairs)):
        chl_t = chl_all[t]
        input_mask = valid_all[t] & donor_all[t]
        eval_mask = valid_all[t] & ~donor_all[t]
        if eval_mask.sum() == 0:
            continue

        pred = method(t, input_mask)
        if pred is None:
            n_skipped += 1
            continue

        err = pred[eval_mask] - chl_t[eval_mask]
        records.append({"date": ds_eval.time.values[t], "n": int(eval_mask.sum()),
                        "sse": float((err**2).sum()), "sum_err": float(err.sum()),
                        "frac": float(eval_mask.sum() / valid_all[t].sum())})
    print("skipped days:", n_skipped)
    return pd.DataFrame(records)


def error_maps(method, ds_eval, ds_pool, pairs):
    """Same loop as evaluate(), but accumulates the error PER PIXEL for each season and
    the full year. Returns acc[season] = dict(n, err, sq) with (240,127) arrays.
    RMSE map = sqrt(sq / n), bias map = err / n."""
    chl_all   = ds_eval.CHL.values
    valid_all = ds_eval.CHL_mask.values
    donor_all = ds_pool.CHL_mask.sel(time=pairs.donor_date.values).values
    months    = pd.to_datetime(ds_eval.time.values).month
    shape     = chl_all.shape[1:]
    acc = {s: dict(n=np.zeros(shape), err=np.zeros(shape), sq=np.zeros(shape))
           for s in SEASONS}

    for t in range(len(pairs)):
        input_mask = valid_all[t] & donor_all[t]
        eval_mask  = valid_all[t] & ~donor_all[t]
        if eval_mask.sum() == 0:
            continue
        pred = method(t, input_mask)
        if pred is None:
            continue
        err = np.where(eval_mask, pred - chl_all[t], 0.0)
        for s in (SEASON[months[t]], 'All'):
            acc[s]['n']   += eval_mask
            acc[s]['err'] += err
            acc[s]['sq']  += err**2
    return acc


# =====================================================================
# 4. SCORES AND TABLES (from the results of evaluate())
# =====================================================================
def rmse(results_df):
    """Pooled RMSE: days with more scored pixels weigh more."""
    return np.sqrt(results_df.sse.sum() / results_df.n.sum())

def bias(results_df):
    """Pooled bias (pred - truth). >0 overestimates, <0 underestimates."""
    return results_df.sum_err.sum() / results_df.n.sum()

def summarize(res):
    """Pooled RMSE and bias per season + overall ('All'). Returns a 5-row DataFrame."""
    res = res.assign(season=pd.to_datetime(res.date).dt.month.map(SEASON))
    g = res.groupby('season')[['n', 'sse', 'sum_err']].sum()
    g.loc['All'] = g.sum()
    g['rmse'] = np.sqrt(g.sse / g.n)
    g['bias'] = g.sum_err / g.n
    return g.loc[SEASONS]

def compare(results_dict, metric='rmse'):
    """Table methods x seasons for 'rmse' or 'bias'.
    Only the days common to ALL methods are used, so the comparison is fair."""
    common = set.intersection(*[set(r.date) for r in results_dict.values()])
    return pd.DataFrame({name: summarize(r[r.date.isin(common)])[metric]
                         for name, r in results_dict.items()}).T

def skill_table(results_dict, ref):
    """Skill = 1 - RMSE_method / RMSE_ref. 0 = as good as ref, 1 = perfect, <0 = worse."""
    tab = compare(results_dict, 'rmse')
    return (1 - tab / tab.loc[ref]).drop(index=ref)

def report_table(results_dict):
    """Table for the report: 'RMSE (bias)' per method and season."""
    r = compare(results_dict, 'rmse')
    b = compare(results_dict, 'bias')
    b = b.apply(lambda col: col.map(lambda x: f"{x:+.3f}"))
    return r.round(3).astype(str) + " (" + b + ")"


# =====================================================================
# 5. FIGURES
# =====================================================================
# --- 5a. One day: input, truth, predictions and errors ----------------
def plot_methods(chl_t, input_mask, eval_mask, preds, lon, lat,
                 title=None, save_path=None):
    """One day. Top row: input, truth, prediction of each method (Chl-a, log colour scale).
    Bottom row: error (pred - true, log10 units) on the scored pixels only.
    preds = {'Spatial': image, 'CNN': image, ...}"""
    n = len(preds)
    fig, axes = plt.subplots(2, n + 2, figsize=(3.6 * (n + 2), 8),
                             subplot_kw={"projection": PROJ},
                             constrained_layout=True)
    for a in axes[1, :2]:
        a.remove()                                   # bottom-left cells are not used

    chl_kw = dict(transform=PROJ, norm=LogNorm(vmin=0.05, vmax=20), cmap="viridis")
    err_kw = dict(transform=PROJ, vmin=-1, vmax=1, cmap="RdBu_r")
    mg = lambda x: 10 ** x                           # log10 -> mg m-3
    valid = input_mask | eval_mask
    letters = iter("abcdefghijklmnopqrstuvwxyz")

    m = axes[0, 0].pcolormesh(lon, lat, mg(np.where(input_mask, chl_t, np.nan)), **chl_kw)
    axes[0, 0].set_title(f"{next(letters)}) Input (artificial cloud)", fontsize=9)
    axes[0, 1].pcolormesh(lon, lat, mg(np.where(valid, chl_t, np.nan)), **chl_kw)
    axes[0, 1].set_title(f"{next(letters)}) Truth (observed)", fontsize=9)

    for j, (name, p) in enumerate(preds.items(), start=2):
        axes[0, j].pcolormesh(lon, lat, mg(p), **chl_kw)
        axes[0, j].set_title(f"{next(letters)}) {name}", fontsize=9)
        err = np.where(eval_mask, p - chl_t, np.nan)
        rmse_d = np.sqrt(np.nanmean(err ** 2))
        me = axes[1, j].pcolormesh(lon, lat, err, **err_kw)
        axes[1, j].set_title(f"{next(letters)}) Error {name}\nRMSE = {rmse_d:.2f}", fontsize=9)

    for j in range(n + 2):
        style_map_axis(axes[0, j], show_left_labels=(j == 0))
    for j in range(2, n + 2):
        style_map_axis(axes[1, j], show_left_labels=(j == 2))

    fig.colorbar(m, ax=axes[0, :], shrink=0.7, pad=0.02, label="Chl-a [mg m$^{-3}$]")
    fig.colorbar(me, ax=axes[1, 2:], shrink=0.7, pad=0.02,
                 label="Error (pred - true) [log$_{10}$ Chl-a]")
    if title:
        fig.suptitle(title)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# --- 5b. Average error maps per season (rows = methods) ---------------
def plot_error_grid(acc_dict, lon, lat, kind='rmse', min_n=10,
                    seasons=('DJF', 'MAM', 'JJA', 'SON', 'All'), save_path=None):
    """Rows = methods, columns = seasons. kind = 'rmse' or 'bias'.
    acc_dict = {'Spatial': error_maps(...), ...}. Pixels scored fewer than min_n times are hidden."""
    nr, nc = len(acc_dict), len(seasons)
    fig, axes = plt.subplots(nr, nc, figsize=(3.3 * nc, 4.6 * nr),
                             subplot_kw={"projection": PROJ},
                             constrained_layout=True, squeeze=False)
    if kind == 'rmse':
        kw, label = dict(cmap="viridis", vmin=0, vmax=0.6), "RMSE [log$_{10}$ Chl-a]"
    else:
        kw, label = dict(cmap="RdBu_r", vmin=-0.5, vmax=0.5), "Bias (pred - true) [log$_{10}$ Chl-a]"

    for i, (name, acc) in enumerate(acc_dict.items()):
        for j, s in enumerate(seasons):
            d = acc[s]
            n = np.where(d['n'] >= min_n, d['n'], np.nan)
            data = np.sqrt(d['sq'] / n) if kind == 'rmse' else d['err'] / n
            im = axes[i, j].pcolormesh(lon, lat, data, transform=PROJ, **kw)
            axes[i, j].set_title(f"{name} - {s}", fontsize=9)
            style_map_axis(axes[i, j], show_left_labels=(j == 0))
    fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02, label=label)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# --- 5c. Numbers to compare methods: bars per season ------------------
def plot_scores(results_dict, save_path=None):
    """Grouped bars per season: RMSE (left) and bias (right), one colour per method."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, metric, ylabel, fmt in zip(
            axes, ['rmse', 'bias'],
            ['RMSE [log$_{10}$ Chl-a]', 'Bias [log$_{10}$ Chl-a]'],
            ['%.2f', '%.3f']):
        compare(results_dict, metric).T.plot.bar(ax=ax, rot=0, width=0.8)
        ax.set_ylabel(ylabel)
        ax.set_xlabel('')
        ax.grid(axis='y', alpha=0.3)
        for c in ax.containers:
            ax.bar_label(c, fmt=fmt, fontsize=7, padding=1)
    axes[1].axhline(0, color='k', lw=0.8)
    axes[1].get_legend().remove()
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# --- 5d. Why do methods fail? RMSE vs size of the artificial cloud ----
def plot_rmse_vs_hidden(results_dict, bins=(0, .1, .2, .3, .5, .7, 1.0), save_path=None):
    """Pooled RMSE per bin of 'fraction of observed pixels hidden by the artificial cloud'."""
    common = set.intersection(*[set(r.date) for r in results_dict.values()])
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for name, r in results_dict.items():
        r = r[r.date.isin(common)]
        g = r.groupby(pd.cut(r.frac, bins=bins), observed=True)[['n', 'sse']].sum()
        ax.plot([iv.mid for iv in g.index], np.sqrt(g.sse / g.n), marker='o', label=name)
    ax.set_xlabel('Fraction of observed pixels hidden')
    ax.set_ylabel('RMSE [log$_{10}$ Chl-a]')
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
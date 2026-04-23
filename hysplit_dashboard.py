import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from scipy.ndimage import gaussian_filter
from pathlib import Path
import io
import tempfile
import os
import requests


# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="HYSPLIT Trajectory Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("HYSPLIT Back-Trajectory Dashboard")
st.caption(
    "Visualize HYSPLIT back trajectories from precomputed parquet files "
    "or raw tdump files. CWT weighted by RAINFALL. "
    "Filter by date, cluster, age, and altitude."
)


# =========================
# TDUMP PARSER
# =========================

def parse_tdump(filepath):
    with open(filepath, "r") as f:
        lines = f.readlines()

    n_met = int(lines[0].split()[0])
    traj_header_idx = n_met + 1
    traj_header = lines[traj_header_idx].split()
    n_traj = int(traj_header[0])

    var_line_idx = traj_header_idx + 1 + n_traj
    var_line = lines[var_line_idx].split()
    n_extra = int(var_line[0])
    extra_var_names = var_line[1: 1 + n_extra]

    data_start = var_line_idx + 1

    start_lines = lines[traj_header_idx + 1: traj_header_idx + 1 + n_traj]
    start_coords = {}
    for i, sl in enumerate(start_lines):
        parts = sl.split()
        start_coords[i + 1] = {
            "start_lat": float(parts[4]),
            "start_lon": float(parts[5]),
            "start_alt": float(parts[6])
        }

    records = []
    for line in lines[data_start:]:
        parts = line.split()
        if len(parts) < 12:
            continue
        rec = {
            "traj_num": int(parts[0]),
            "year":     int(parts[2]),
            "month":    int(parts[3]),
            "day":      int(parts[4]),
            "hour":     int(parts[5]),
            "age_hr":   float(parts[8]),
            "traj_lat": float(parts[9]),
            "traj_lon": float(parts[10]),
            "traj_alt": float(parts[11]),
        }
        for j, var in enumerate(extra_var_names[:n_extra]):
            if 12 + j < len(parts):
                rec[var] = float(parts[12 + j])
        records.append(rec)

    df = pd.DataFrame(records)
    if not df.empty:
        df["run_date"] = pd.to_datetime(
            df[["year", "month", "day"]].rename(
                columns={"year": "year", "month": "month", "day": "day"}
            )
        )
        df["Latitude_THORNHILL"] = df["traj_num"].map(
            lambda x: start_coords.get(x, {}).get("start_lat", np.nan)
        )
        df["Longitude_THORNHILL"] = df["traj_num"].map(
            lambda x: start_coords.get(x, {}).get("start_lon", np.nan)
        )

    return df, start_coords, n_traj


@st.cache_data
def load_tdump_files(file_contents_list: list) -> pd.DataFrame:
    all_dfs = []
    for fname, content in file_contents_list:
        try:
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=".tdump", mode="wb"
            ) as tmp:
                tmp.write(content)
                tmp_path = tmp.name

            df, _, _ = parse_tdump(tmp_path)
            if not df.empty:
                df["tdump_file"] = fname
                all_dfs.append(df)
            os.unlink(tmp_path)
        except Exception as e:
            st.warning(f"Could not parse {fname}: {e}")

    if not all_dfs:
        return pd.DataFrame()
    return pd.concat(all_dfs, ignore_index=True)


@st.cache_data
def load_parquet(path: str) -> pd.DataFrame:
    """Load parquet from local path or URL."""
    if path.startswith("http"):
        try:
            response = requests.get(path, timeout=60)
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=".parquet", mode="wb"
            ) as tmp:
                tmp.write(response.content)
                tmp_path = tmp.name
            df = pd.read_parquet(tmp_path)
            os.unlink(tmp_path)
            return df
        except Exception as e:
            st.error(f"Could not load from URL: {e}")
            return pd.DataFrame()
    else:
        p = Path(path)
        if not p.exists():
            return pd.DataFrame()
        return pd.read_parquet(p)


@st.cache_data
def load_parquet_bytes(content: bytes) -> pd.DataFrame:
    with tempfile.NamedTemporaryFile(
        delete=False, suffix=".parquet", mode="wb"
    ) as tmp:
        tmp.write(content)
        tmp_path = tmp.name
    df = pd.read_parquet(tmp_path)
    os.unlink(tmp_path)
    return df


# =========================
# MEAN PATH COMPUTATION
# =========================

@st.cache_data
def compute_mean_paths(df: pd.DataFrame, n_bins: int) -> list:
    """
    Bin trajectories by mean altitude into n_bins bins.
    For each bin compute the mean lat/lon/alt at each age_hr step.
    """
    traj_means = (
        df.groupby(["run_date", "traj_num"])["traj_alt"]
        .mean()
        .reset_index()
        .rename(columns={"traj_alt": "mean_alt"})
    )

    alt_min = traj_means["mean_alt"].min()
    alt_max = traj_means["mean_alt"].max()

    if alt_min == alt_max:
        bins = [alt_min - 1, alt_max + 1]
    else:
        bins = np.linspace(alt_min, alt_max, n_bins + 1)

    traj_means["bin"] = pd.cut(
        traj_means["mean_alt"],
        bins=bins,
        labels=False,
        include_lowest=True
    )

    df = df.merge(
        traj_means[["run_date", "traj_num", "mean_alt", "bin"]],
        on=["run_date", "traj_num"],
        how="left"
    )

    results = []
    for b in sorted(df["bin"].dropna().unique()):
        bin_df = df[df["bin"] == b]
        if bin_df.empty:
            continue

        mean_path = (
            bin_df.groupby("age_hr")
            .agg(
                mean_lat=("traj_lat", "mean"),
                mean_lon=("traj_lon", "mean"),
                mean_alt=("traj_alt", "mean"),
            )
            .reset_index()
            .sort_values("age_hr")
        )

        bin_mean_alt = bin_df["mean_alt"].mean()
        lo = bins[int(b)]
        hi = bins[int(b) + 1]
        bin_label = f"{lo:.0f}–{hi:.0f} m"
        n_traj_in_bin = bin_df[["run_date", "traj_num"]].drop_duplicates().shape[0]

        results.append({
            "bin":          int(b),
            "bin_label":    bin_label,
            "bin_mean_alt": bin_mean_alt,
            "n_trajs":      n_traj_in_bin,
            "path":         mean_path,
        })

    return results


# =========================
# TRAJECTORY LINE MAP RENDERER
# =========================

@st.cache_data
def render_trajectory_map(mean_paths_data: tuple,
                           mean_rec_lat: float,
                           mean_rec_lon: float,
                           date_label: str,
                           cmap_name: str = "jet") -> bytes:
    FONT = 14

    proj = ccrs.PlateCarree()
    fig = plt.figure(figsize=(12, 9))
    ax_map = fig.add_axes([0.05, 0.35, 0.85, 0.60], projection=proj)
    ax_alt = fig.add_axes([0.05, 0.05, 0.85, 0.25])

    ax_map.set_extent([-130, -55, 15, 65], crs=proj)
    ax_map.add_feature(cfeature.LAND,      facecolor="#f5f5f0", zorder=0)
    ax_map.add_feature(cfeature.OCEAN,     facecolor="#ddeeff", zorder=0)
    ax_map.add_feature(cfeature.COASTLINE, linewidth=0.7, edgecolor="gray", zorder=2)
    ax_map.add_feature(cfeature.BORDERS,   linewidth=0.5, edgecolor="gray",
                        linestyle="--", zorder=2)
    ax_map.add_feature(
        cfeature.STATES.with_scale("50m"),
        linewidth=0.4, edgecolor="gray", facecolor="none", zorder=2
    )
    ax_map.add_feature(
        cfeature.LAKES.with_scale("50m"),
        facecolor="#ddeeff", edgecolor="gray", linewidth=0.3, zorder=1
    )

    gl = ax_map.gridlines(
        draw_labels=True, linewidth=0.4,
        color="gray", alpha=0.5, linestyle="--"
    )
    gl.top_labels   = False
    gl.right_labels = False
    gl.xlabel_style = {"size": FONT - 2}
    gl.ylabel_style = {"size": FONT - 2}

    all_alts = [d["bin_mean_alt"] for d in mean_paths_data]
    alt_min  = min(all_alts)
    alt_max  = max(all_alts)
    cmap     = plt.get_cmap(cmap_name)
    norm     = mcolors.Normalize(vmin=alt_min, vmax=alt_max)

    for d in mean_paths_data:
        path  = d["path"]
        color = cmap(norm(d["bin_mean_alt"]))
        label = f"{d['bin_label']} (n={d['n_trajs']})"

        ax_map.plot(
            path["mean_lon"].values,
            path["mean_lat"].values,
            color=color,
            linewidth=2.5,
            transform=proj,
            zorder=3,
            label=label
        )

        ax_alt.plot(
            path["age_hr"].values,
            path["mean_alt"].values,
            color=color,
            linewidth=2.0,
            label=label
        )

    ax_map.scatter(
        mean_rec_lon, mean_rec_lat,
        s=250, color="black", marker="*",
        zorder=5, transform=proj
    )
    ax_map.set_title(
        f"HYSPLIT Mean Back-Trajectories by Altitude Bin | {date_label}\n"
        f"Receptor ★ {mean_rec_lat:.2f}°N  {abs(mean_rec_lon):.2f}°W",
        fontsize=FONT + 2, fontweight="bold", pad=8
    )

    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_map, pad=0.02, fraction=0.025, shrink=0.85)
    cbar.set_label("Mean altitude (m AGL)", fontsize=FONT)
    cbar.ax.tick_params(labelsize=FONT - 2)

    ax_alt.set_xlabel("Trajectory age (hours)", fontsize=FONT)
    ax_alt.set_ylabel("Altitude (m AGL)",       fontsize=FONT)
    ax_alt.tick_params(labelsize=FONT - 2)
    ax_alt.grid(alpha=0.3)
    ax_alt.invert_xaxis()
    ax_alt.legend(
        fontsize=FONT - 4, loc="upper left",
        framealpha=0.85, ncol=2
    )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


# =========================
# CWT COMPUTATION
# =========================

@st.cache_data
def compute_cwt(df: pd.DataFrame, weight_col: str,
                res: float = 1.0) -> tuple:
    if weight_col not in df.columns:
        return None, None, None, None

    lon_min, lon_max = -140.0, -50.0
    lat_min, lat_max =   10.0,  70.0

    lons_grid = np.arange(lon_min, lon_max + res, res)
    lats_grid = np.arange(lat_min, lat_max + res, res)
    nlat = len(lats_grid)
    nlon = len(lons_grid)

    cwt_sum  = np.zeros((nlat, nlon))
    n_visits = np.zeros((nlat, nlon))
    traj_sets = [[set() for _ in range(nlon)] for _ in range(nlat)]

    df = df.copy()
    df["i_lat"] = ((df["traj_lat"] - lat_min) / res).astype(int)
    df["i_lon"] = ((df["traj_lon"] - lon_min) / res).astype(int)

    mask = (
        (df["i_lat"] >= 0) & (df["i_lat"] < nlat) &
        (df["i_lon"] >= 0) & (df["i_lon"] < nlon)
    )
    df = df[mask].copy()
    df["traj_id"] = df["run_date"].astype(str) + "_" + df["traj_num"].astype(str)

    for _, row in df.iterrows():
        i = int(row["i_lat"])
        j = int(row["i_lon"])
        cwt_sum[i, j]  += row[weight_col]
        n_visits[i, j] += 1
        traj_sets[i][j].add(row["traj_id"])

    n_traj_grid = np.array(
        [[len(traj_sets[i][j]) for j in range(nlon)] for i in range(nlat)]
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        cwt_grid = np.where(n_traj_grid > 0, cwt_sum / n_traj_grid, np.nan)

    return lons_grid, lats_grid, cwt_grid, n_traj_grid


# =========================
# CWT MAP RENDERER
# =========================

@st.cache_data
def render_cwt_map(lons_grid, lats_grid, cwt_grid,
                   receptor_lats, receptor_lons,
                   cmap_name, title, sigma=1.2):
    FONT = 24

    proj = ccrs.PlateCarree()
    fig, ax = plt.subplots(
        figsize=(14, 8),
        subplot_kw={"projection": proj}
    )

    ax.set_extent([-130, -55, 15, 65], crs=proj)
    ax.add_feature(cfeature.LAND,      facecolor="#f0ede8", zorder=0)
    ax.add_feature(cfeature.OCEAN,     facecolor="#d0e8f0", zorder=0)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8, edgecolor="gray", zorder=2)
    ax.add_feature(cfeature.BORDERS,   linewidth=0.6, edgecolor="gray",
                   linestyle="--", zorder=2)
    ax.add_feature(
        cfeature.STATES.with_scale("50m"),
        linewidth=0.5, edgecolor="gray", facecolor="none", zorder=2
    )
    ax.add_feature(
        cfeature.LAKES.with_scale("50m"),
        facecolor="#d0e8f0", edgecolor="gray", linewidth=0.3, zorder=1
    )

    XX, YY = np.meshgrid(lons_grid, lats_grid)
    cwt_filled = np.where(np.isnan(cwt_grid), 0.0, cwt_grid)
    cwt_smooth = gaussian_filter(cwt_filled, sigma=sigma)
    cwt_smooth = np.ma.masked_where(cwt_smooth < 0.01, cwt_smooth)

    vmax = (
        np.nanpercentile(cwt_smooth.compressed(), 95)
        if cwt_smooth.count() > 0 else 1.0
    )

    levels = np.linspace(0, vmax, 20)

    cf = ax.contourf(
        XX, YY, cwt_smooth,
        levels=levels,
        cmap=cmap_name,
        alpha=0.85,
        transform=proj,
        zorder=3,
        extend="max"
    )
    ax.contour(
        XX, YY, cwt_smooth,
        levels=levels[::4],
        colors="white",
        linewidths=0.3,
        alpha=0.4,
        transform=proj,
        zorder=4
    )

    cbar = fig.colorbar(cf, ax=ax, pad=0.02, fraction=0.03, shrink=0.8)
    cbar.set_label("CWT (mm)", fontsize=FONT)
    cbar.ax.tick_params(labelsize=FONT - 4)

    if len(receptor_lats) > 0:
        ax.scatter(
            receptor_lons, receptor_lats,
            s=120, color="black", marker="*",
            zorder=5, transform=proj, label="Receptors"
        )
        ax.legend(loc="lower right", fontsize=FONT - 4, framealpha=0.85)

    gl = ax.gridlines(
        draw_labels=True, linewidth=0.4,
        color="gray", alpha=0.5, linestyle="--"
    )
    gl.top_labels   = False
    gl.right_labels = False
    gl.xlabel_style = {"size": FONT - 6}
    gl.ylabel_style = {"size": FONT - 6}

    ax.set_title(title, fontsize=FONT, fontweight="bold", pad=12)
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


# =========================
# PRECIP METRICS
# =========================

@st.cache_data
def compute_precip_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rain_col = next(
        (c for c in df.columns if "RAIN" in c.upper() or "PRECIP" in c.upper()),
        None
    )
    if rain_col is None:
        return pd.DataFrame()

    group_cols = ["run_date", "traj_num"]
    optional = ["Cluster", "Latitude_THORNHILL", "Longitude_THORNHILL"]
    group_cols += [c for c in optional if c in df.columns]

    grouped = df.groupby(group_cols)[rain_col]

    metrics = pd.DataFrame({
        "APT":       grouped.sum(),
        "freq":      grouped.apply(lambda x: (x > 0).sum()) / grouped.count(),
        "intensity": grouped.apply(
            lambda x: x[x > 0].mean() if (x > 0).any() else 0.0
        ),
        "n_steps":   grouped.count(),
    }).reset_index()

    return metrics


# =========================
# HELPERS
# =========================

def assign_season(month: int) -> str:
    if month in [12, 1, 2]:
        return "Winter"
    elif month in [3, 4, 5]:
        return "Spring"
    elif month in [6, 7, 8]:
        return "Summer"
    else:
        return "Fall"


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat/2)**2 + np.cos(np.radians(lat1)) * \
        np.cos(np.radians(lat2)) * np.sin(dlon/2)**2
    return R * 2 * np.arcsin(np.sqrt(a))


# =========================
# SIDEBAR — DATA SOURCE
# =========================

st.sidebar.header("Data Source")
data_source = st.sidebar.radio(
    "Input type",
    ["Parquet file", "Raw tdump files"],
    index=0
)

df = pd.DataFrame()

if data_source == "Parquet file":
    parquet_input_mode = st.sidebar.radio(
        "Load parquet by",
        ["File path / URL", "Upload file"],
        index=0
    )

    if parquet_input_mode == "File path / URL":
        parquet_path = st.sidebar.text_input(
            "Parquet file path or URL",
            value="https://huggingface.co/datasets/AyomiT1st/hysplit-activate-trajectories/resolve/main/hysplit_slim.parquet"
        )
        if parquet_path:
            with st.spinner("Loading parquet..."):
                df = load_parquet(parquet_path)
            if df.empty:
                st.error("No data loaded. Check the file path or URL above.")
                st.stop()

    else:
        uploaded_parquet = st.sidebar.file_uploader(
            "Upload parquet file (< 200MB)",
            type=["parquet"],
            accept_multiple_files=False
        )
        if uploaded_parquet:
            df = load_parquet_bytes(uploaded_parquet.read())
            if df.empty:
                st.error("Could not load parquet file.")
                st.stop()
        else:
            st.info("Upload a parquet file to get started.")
            st.stop()

else:
    uploaded_files = st.sidebar.file_uploader(
        "Upload tdump files (multiple allowed, each < 200MB)",
        type=None,
        accept_multiple_files=True
    )
    if uploaded_files:
        file_contents = [(f.name, f.read()) for f in uploaded_files]
        df = load_tdump_files(file_contents)
        if df.empty:
            st.error("Could not parse any tdump files. Check file format.")
            st.stop()
    else:
        st.info("Upload one or more HYSPLIT tdump files to get started.")
        st.stop()

if "run_date" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["run_date"]):
    df["run_date"] = pd.to_datetime(df["run_date"])

if "run_date" in df.columns:
    df["month"] = df["run_date"].dt.month
    df["season"] = df["month"].apply(assign_season)

has_clusters = "Cluster" in df.columns and df["Cluster"].notna().any()


# =========================
# SIDEBAR — CUSTOM RECEPTOR
# =========================

st.sidebar.header("Custom Receptor Filter")
use_custom_receptor = st.sidebar.checkbox(
    "Filter by custom lat/lon", value=False
)

custom_lat = None
custom_lon = None
custom_radius_km = None

if use_custom_receptor:
    custom_lat = st.sidebar.number_input(
        "Latitude (°N)", min_value=-90.0, max_value=90.0,
        value=36.9, step=0.1, format="%.4f"
    )
    custom_lon = st.sidebar.number_input(
        "Longitude (°E, negative = West)",
        min_value=-180.0, max_value=180.0,
        value=-74.8, step=0.1, format="%.4f"
    )
    custom_radius_km = st.sidebar.number_input(
        "Radius (km)", min_value=1.0, max_value=500.0,
        value=50.0, step=10.0
    )
    st.sidebar.caption(
        f"Filtering trajectories within "
        f"{custom_radius_km:.0f} km of "
        f"{custom_lat:.2f}°N, {custom_lon:.2f}°E"
    )


# =========================
# SIDEBAR — DATE FILTER
# =========================

st.sidebar.header("Filters")

date_mode = st.sidebar.radio(
    "Date selection mode",
    ["Date range", "Single date"],
    index=1
)

date_min = df["run_date"].min().date()
date_max = df["run_date"].max().date()
available_dates = sorted(df["run_date"].dt.date.unique())

if date_mode == "Date range":
    date_range = st.sidebar.date_input(
        "Date range",
        value=(date_min, date_min),
        min_value=date_min,
        max_value=date_max
    )
    if len(date_range) == 2:
        date_mask = (
            (df["run_date"].dt.date >= date_range[0]) &
            (df["run_date"].dt.date <= date_range[1])
        )
    else:
        date_mask = pd.Series(True, index=df.index)
else:
    single_date = st.sidebar.selectbox(
        "Select date",
        available_dates,
        index=0
    )
    date_mask = df["run_date"].dt.date == single_date


# =========================
# SIDEBAR — OTHER FILTERS
# =========================

if has_clusters:
    clusters_available = sorted(df["Cluster"].dropna().unique())
    selected_clusters = st.sidebar.multiselect(
        "Clusters (optional — leave empty to show all)",
        clusters_available,
        default=[]
    )
    if selected_clusters:
        cluster_mask = df["Cluster"].isin(selected_clusters)
    else:
        cluster_mask = pd.Series(True, index=df.index)
else:
    clusters_available = []
    cluster_mask = pd.Series(True, index=df.index)

age_min = int(df["age_hr"].min())
age_max = int(df["age_hr"].max())
age_window = st.sidebar.slider(
    "Trajectory age (hrs)", age_min, age_max, (age_min, age_max)
)
age_mask = (df["age_hr"] >= age_window[0]) & (df["age_hr"] <= age_window[1])

alt_min = float(df["traj_alt"].min())
alt_max = float(df["traj_alt"].max())
alt_window = st.sidebar.slider(
    "Altitude range (m)", alt_min, alt_max, (alt_min, alt_max)
)
alt_mask = (df["traj_alt"] >= alt_window[0]) & (df["traj_alt"] <= alt_window[1])

df_filt = df[date_mask & cluster_mask & age_mask & alt_mask].copy()

# Apply custom receptor filter
if use_custom_receptor and custom_lat is not None:
    if "Latitude_THORNHILL" in df_filt.columns:
        dist = df_filt.apply(
            lambda row: haversine_km(
                custom_lat, custom_lon,
                row["Latitude_THORNHILL"], row["Longitude_THORNHILL"]
            ), axis=1
        )
        receptor_mask = dist <= custom_radius_km
        traj_keys = df_filt[receptor_mask][["run_date", "traj_num"]].drop_duplicates()
        df_filt = df_filt.merge(traj_keys, on=["run_date", "traj_num"])
        if df_filt.empty:
            st.warning(
                f"No trajectories found within {custom_radius_km:.0f} km. "
                f"Try increasing the radius."
            )

n_trajs = df_filt.groupby(["run_date", "traj_num"]).ngroups
st.sidebar.metric("Trajectories shown", f"{n_trajs:,}")
st.sidebar.metric("Time steps", f"{len(df_filt):,}")


# =========================
# SIDEBAR — DISPLAY
# =========================

st.sidebar.header("Display")

n_traj_bins = st.sidebar.slider(
    "Altitude bins (trajectory lines)",
    min_value=3, max_value=10, value=5, step=1,
    help="Number of mean trajectory lines to display."
)

traj_cmap = st.sidebar.selectbox(
    "Trajectory colorscale",
    ["jet", "viridis", "plasma", "turbo"],
    index=0
)

cwt_cmap = st.sidebar.selectbox(
    "CWT colormap",
    ["jet", "hot_r", "YlOrRd", "plasma", "RdYlBu_r"],
    index=0
)

sigma = st.sidebar.slider(
    "CWT smoothing (sigma)", 0.5, 3.0, 1.2, step=0.1,
    help="Higher = smoother plume. Lower = more detail."
)

rain_cols = [c for c in df_filt.columns if "RAIN" in c.upper() or "PRECIP" in c.upper()]
weight_col = st.sidebar.selectbox(
    "CWT weight variable",
    rain_cols if rain_cols else ["none"],
    index=0
)


# =========================
# TABS
# =========================

if has_clusters:
    tab0, tab1, tab2, tab3 = st.tabs([
        "Trajectory Lines", "CWT Map", "Precip Metrics", "Cluster Summary"
    ])
else:
    tab0, tab1, tab2 = st.tabs([
        "Trajectory Lines", "CWT Map", "Precip Metrics"
    ])


# ──────────────────────────────────────────
# TAB 0: TRAJECTORY LINES
# ──────────────────────────────────────────
with tab0:
    st.subheader("Mean Back-Trajectory Paths by Altitude Bin")

    if df_filt.empty:
        st.warning("No trajectories match the current filters.")
    else:
        mean_paths = compute_mean_paths(df_filt, n_bins=n_traj_bins)

        if not mean_paths:
            st.warning("Could not compute mean paths. Adjust filters.")
        else:
            if "Latitude_THORNHILL" in df_filt.columns:
                if use_custom_receptor and custom_lat is not None:
                    mean_rec_lat = custom_lat
                    mean_rec_lon = custom_lon
                else:
                    mean_rec_lat = df_filt["Latitude_THORNHILL"].dropna().mean()
                    mean_rec_lon = df_filt["Longitude_THORNHILL"].dropna().mean()
            else:
                mean_rec_lat = df_filt["traj_lat"].iloc[0]
                mean_rec_lon = df_filt["traj_lon"].iloc[0]

            if date_mode == "Single date":
                date_label = str(single_date)
            else:
                date_label = f"{date_range[0]} to {date_range[1]}"

            mean_paths_tuple = tuple(
                {
                    "bin":          d["bin"],
                    "bin_label":    d["bin_label"],
                    "bin_mean_alt": d["bin_mean_alt"],
                    "n_trajs":      d["n_trajs"],
                    "path":         d["path"],
                }
                for d in mean_paths
            )

            with st.spinner("Rendering trajectory map..."):
                png_bytes = render_trajectory_map(
                    mean_paths_data=mean_paths_tuple,
                    mean_rec_lat=mean_rec_lat,
                    mean_rec_lon=mean_rec_lon,
                    date_label=date_label,
                    cmap_name=traj_cmap
                )
                st.image(png_bytes, use_container_width=True)

                st.download_button(
                    "Download trajectory map (PNG)",
                    data=png_bytes,
                    file_name="trajectory_map.png",
                    mime="image/png"
                )

            st.divider()
            st.markdown("**Altitude bin summary**")
            summary_rows = []
            for d in mean_paths:
                summary_rows.append({
                    "Altitude bin":        d["bin_label"],
                    "Mean altitude (m)":   f"{d['bin_mean_alt']:.0f}",
                    "Trajectories in bin": d["n_trajs"],
                })
            st.dataframe(
                pd.DataFrame(summary_rows),
                use_container_width=True,
                hide_index=True
            )


# ──────────────────────────────────────────
# TAB 1: CWT MAP
# ──────────────────────────────────────────
with tab1:
    st.subheader("Concentration Weighted Trajectory Map")

    if weight_col == "none" or weight_col not in df_filt.columns:
        st.warning("No RAINFALL column found. Cannot compute CWT.")
    else:
        with st.spinner("Computing CWT and rendering map..."):
            lons_grid, lats_grid, cwt_grid, n_traj_grid = compute_cwt(
                df_filt, weight_col=weight_col, res=1.0
            )

            if cwt_grid is None:
                st.error("CWT computation failed. Check your data.")
            else:
                if use_custom_receptor and custom_lat is not None:
                    rec_lats = np.array([custom_lat])
                    rec_lons = np.array([custom_lon])
                elif "Latitude_THORNHILL" in df_filt.columns:
                    rec_lats = df_filt["Latitude_THORNHILL"].dropna().unique()
                    rec_lons = df_filt["Longitude_THORNHILL"].dropna().unique()
                else:
                    rec_lats = np.array([])
                    rec_lons = np.array([])

                if date_mode == "Single date":
                    title_date = str(single_date)
                else:
                    title_date = f"{date_range[0]} to {date_range[1]}"

                title = (
                    f"CWT — RAINFALL weighted | {title_date} | "
                    f"{n_trajs:,} trajectories"
                )

                if use_custom_receptor and custom_lat is not None:
                    title += f"\nCustom receptor: {custom_lat:.2f}°N, {abs(custom_lon):.2f}°W"

                png_bytes = render_cwt_map(
                    lons_grid=lons_grid,
                    lats_grid=lats_grid,
                    cwt_grid=cwt_grid,
                    receptor_lats=rec_lats,
                    receptor_lons=rec_lons,
                    cmap_name=cwt_cmap,
                    title=title,
                    sigma=sigma
                )

                st.image(png_bytes, use_container_width=True)

                col1, col2 = st.columns(2)
                col1.download_button(
                    "Download CWT map (PNG)",
                    data=png_bytes,
                    file_name="cwt_map.png",
                    mime="image/png"
                )

                buf = io.BytesIO()
                df_filt.to_parquet(buf, index=False)
                buf.seek(0)
                col2.download_button(
                    "Download filtered trajectories (.parquet)",
                    data=buf,
                    file_name="filtered_trajectories.parquet",
                    mime="application/octet-stream"
                )

                st.divider()
                valid = cwt_grid[~np.isnan(cwt_grid) & (cwt_grid > 0)]
                if len(valid) > 0:
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Max CWT (mm)",  f"{valid.max():.3f}")
                    c2.metric("Mean CWT (mm)", f"{valid.mean():.3f}")
                    c3.metric("Grid cells with signal", f"{len(valid):,}")
                    c4.metric("Trajectories", f"{n_trajs:,}")


# ──────────────────────────────────────────
# TAB 2: PRECIPITATION METRICS
# ──────────────────────────────────────────
with tab2:
    st.subheader("Precipitation Along Trajectories")

    metrics = compute_precip_metrics(df_filt)

    if metrics.empty:
        st.warning(
            "No RAINFALL or PRECIP column found in the data. "
            "Make sure RAINFALL was included in your HYSPLIT output variables."
        )
    else:
        st.markdown("**Select metrics to display:**")
        show_apt  = st.checkbox("APT (Accumulated Precipitation along Trajectory)", value=True)
        show_freq = st.checkbox("Precipitation Frequency", value=True)
        show_int  = st.checkbox("Mean Intensity", value=True)

        col_m1, col_m2, col_m3 = st.columns(3)
        if show_apt:
            col_m1.metric("Mean APT (mm)",           f"{metrics['APT'].mean():.2f}")
        if show_freq:
            col_m2.metric("Mean Frequency",           f"{metrics['freq'].mean():.2%}")
        if show_int:
            col_m3.metric("Mean Intensity (mm/step)", f"{metrics['intensity'].mean():.3f}")

        st.divider()

        group_options = []
        if has_clusters:
            group_options.append("Cluster")
        group_options += ["Month", "Season", "run_date"]

        group_by = st.selectbox(
            "Group precipitation metrics by",
            group_options,
            index=0
        )

        if show_apt and "Latitude_THORNHILL" in metrics.columns:
            st.markdown("**Mean APT by receptor location**")
            apt_by_receptor = (
                metrics.groupby(
                    ["Latitude_THORNHILL", "Longitude_THORNHILL"] +
                    ([group_by] if group_by in metrics.columns else [])
                )["APT"].mean().reset_index()
            )
            fig_apt = px.scatter_geo(
                apt_by_receptor,
                lat="Latitude_THORNHILL",
                lon="Longitude_THORNHILL",
                size="APT",
                color=group_by if group_by in apt_by_receptor.columns else None,
                hover_data={"APT": ":.2f"},
                title="Mean APT per receptor",
                scope="north america",
                size_max=25,
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            fig_apt.update_layout(height=450, margin=dict(l=0, r=0, t=40, b=0))
            st.plotly_chart(fig_apt, use_container_width=True)
            st.divider()

        if group_by == "Month" and "run_date" in metrics.columns:
            metrics["Month"] = pd.to_datetime(metrics["run_date"]).dt.month
        elif group_by == "Season" and "run_date" in metrics.columns:
            metrics["Season"] = pd.to_datetime(
                metrics["run_date"]
            ).dt.month.apply(assign_season)

        x_col = group_by if group_by in metrics.columns else "run_date"

        n_plots = sum([show_apt, show_freq, show_int])
        if n_plots > 0:
            plot_cols = st.columns(n_plots)
            col_idx = 0

            if show_apt:
                with plot_cols[col_idx]:
                    st.markdown("**APT distribution**")
                    fig_apt_box = px.box(
                        metrics, x=x_col, y="APT",
                        color=x_col,
                        color_discrete_sequence=px.colors.qualitative.Set2,
                        labels={"APT": "APT (mm)"},
                        points="outliers"
                    )
                    fig_apt_box.update_layout(showlegend=False, height=380)
                    st.plotly_chart(fig_apt_box, use_container_width=True)
                col_idx += 1

            if show_freq:
                with plot_cols[col_idx]:
                    st.markdown("**Precipitation frequency**")
                    fig_freq_box = px.box(
                        metrics, x=x_col, y="freq",
                        color=x_col,
                        color_discrete_sequence=px.colors.qualitative.Set2,
                        labels={"freq": "Frequency (fraction)"},
                        points="outliers"
                    )
                    fig_freq_box.update_layout(showlegend=False, height=380)
                    st.plotly_chart(fig_freq_box, use_container_width=True)
                col_idx += 1

            if show_int:
                with plot_cols[col_idx]:
                    st.markdown("**Mean intensity**")
                    intensity_summary = (
                        metrics.groupby(x_col)["intensity"]
                        .agg(["mean", "std"])
                        .reset_index()
                        .rename(columns={"mean": "Mean", "std": "Std Dev"})
                    )
                    fig_int = px.bar(
                        intensity_summary, x=x_col, y="Mean",
                        error_y="Std Dev",
                        color=x_col,
                        color_discrete_sequence=px.colors.qualitative.Set2,
                        labels={"Mean": "Mean Intensity (mm/step)"},
                    )
                    fig_int.update_layout(showlegend=False, height=380)
                    st.plotly_chart(fig_int, use_container_width=True)

        st.divider()
        with st.expander("View raw metrics table"):
            st.dataframe(
                metrics.sort_values("APT", ascending=False),
                use_container_width=True
            )


# ──────────────────────────────────────────
# TAB 3: CLUSTER SUMMARY
# ──────────────────────────────────────────
if has_clusters:
    with tab3:
        st.subheader("Cluster Summary Statistics")

        cluster_summary = (
            df_filt.groupby("Cluster")
            .agg(
                n_time_steps=("traj_lat", "count"),
                mean_lat=("traj_lat", "mean"),
                mean_lon=("traj_lon", "mean"),
                mean_alt=("traj_alt", "mean"),
            )
            .reset_index()
        )

        if not metrics.empty and "Cluster" in metrics.columns:
            precip_by_cluster = (
                metrics.groupby("Cluster")
                .agg(
                    mean_APT=("APT", "mean"),
                    mean_freq=("freq", "mean"),
                    mean_intensity=("intensity", "mean"),
                    n_trajectories=("APT", "count"),
                )
                .reset_index()
            )
            cluster_summary = cluster_summary.merge(
                precip_by_cluster, on="Cluster", how="left"
            )

        st.dataframe(cluster_summary.set_index("Cluster"), use_container_width=True)

        st.divider()

        st.markdown("**Mean altitude profile by cluster**")
        alt_profile = (
            df_filt.groupby(["Cluster", "age_hr"])["traj_alt"]
            .mean().reset_index()
        )
        fig_alt = px.line(
            alt_profile, x="age_hr", y="traj_alt",
            color="Cluster",
            color_discrete_sequence=px.colors.qualitative.Set2,
            labels={
                "age_hr": "Trajectory age (hours, negative = backward)",
                "traj_alt": "Mean altitude (m AGL)"
            },
        )
        fig_alt.update_layout(height=420)
        st.plotly_chart(fig_alt, use_container_width=True)


# =========================
# FOOTER
# =========================
st.divider()
st.caption(
    f"Trajectories: NOAA HYSPLIT | "
    f"Met: GDAS 1° | "
    f"Method: CWT weighted by {weight_col} | "
    f"Grid: 1° x 1° | "
    f"Dates: {date_min} to {date_max} | "
    f"Clusters: {'Yes' if has_clusters else 'No'} | "
    f"Source: {data_source}"
)
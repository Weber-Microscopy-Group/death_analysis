# Analyze before and after afm images.
# %%
import pathlib

import jpk_reader_rs as jpk
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from scipy.interpolate import RegularGridInterpolator
from skimage.registration import phase_cross_correlation

DATA_DIR = pathlib.Path(__file__).parent.parent.parent.parent / "data"
AFM_DIR = DATA_DIR / "261119_afm"
FILENAME_IMG_PRE_FULL = "pre-full.jpk"
FILENAME_IMG_PRE_ZOOM_01 = "pre-zoom-01.jpk"
FILENAME_IMG_PRE_ZOOM_02 = "pre-zoom-02.jpk"
FILENAME_IMG_PRE_ZOOM_03 = "pre-zoom-03.jpk"
FILENAME_IMG_POST_FULL = "post-full.jpk"
FILENAME_IMG_POST_ZOOM = "post-zoom.jpk"
FILENAME_IMG_POST_ZOOM_SINGLE = "post-zoom-single.jpk"


# %%
def to_grid(df: pl.DataFrame, ch: str):
    """Return (x, y, z) with z[j, i]; x and y ascending."""
    x = df.sort("i").get_column("x").unique(maintain_order=True).to_numpy()
    y = df.sort("j").get_column("y").unique(maintain_order=True).to_numpy()
    z = df.sort(["j", "i"]).get_column(ch).to_numpy().reshape(len(y), len(x))
    return x, y, z


def resample(x_src, y_src, z_src, x_dst, y_dst, dx=0.0, dy=0.0):
    """Sample z_src at the (x_dst, y_dst) grid, shifted by (dx, dy). NaN outside."""
    f = RegularGridInterpolator(
        (y_src, x_src), z_src, bounds_error=False, fill_value=np.nan
    )
    Y, X = np.meshgrid(y_dst, x_dst, indexing="ij")
    return f((Y - dy, X - dx))


def imshow(df: pl.DataFrame, ch: str, **kwargs) -> go.Figure:
    nrows = df.get_column("i").max() - df.get_column("i").min() + 1
    ncols = df.get_column("j").max() - df.get_column("j").min() + 1
    x = df.sort("i").get_column("x").unique(maintain_order=True).to_numpy()
    y = df.sort("j").get_column("y").unique(maintain_order=True).to_numpy()
    height = df.sort(["j", "i"]).get_column(ch).to_numpy().reshape(ncols, nrows)
    return px.imshow(
        height,
        x=x,
        y=y,
        origin="lower",
        labels={"x": "x", "y": "y", "color": "height"},
        **kwargs,
    )


def min_to_zero(df: pl.DataFrame, ch: str) -> pl.DataFrame:
    return df.with_columns((pl.col(ch) - pl.col(ch).min()).alias(ch))


# %%
# full scan comparison
scan_pre_full = jpk.scan.load(str(AFM_DIR / FILENAME_IMG_PRE_FULL))
scan_post_full = jpk.scan.load(str(AFM_DIR / FILENAME_IMG_POST_FULL))
# %%
scan_pre_offset_x = float(
    scan_pre_full.metadata.properties[
        "xy-scanner-position-map.xy-scanner.tip-scanner.scanner-displacement.x"
    ]
)
scan_pre_offset_y = float(
    scan_pre_full.metadata.properties[
        "xy-scanner-position-map.xy-scanner.tip-scanner.scanner-displacement.y"
    ]
)
scan_post_offset_x = float(
    scan_post_full.metadata.properties[
        "xy-scanner-position-map.xy-scanner.tip-scanner.scanner-displacement.x"
    ]
)
scan_post_offset_y = float(
    scan_post_full.metadata.properties[
        "xy-scanner-position-map.xy-scanner.tip-scanner.scanner-displacement.y"
    ]
)
if (
    scan_pre_offset_x is None
    or scan_pre_offset_y is None
    or scan_post_offset_x is None
    or scan_post_offset_y is None
):
    raise RuntimeError("invalid scanner offset")

df_pre_full = scan_pre_full.data.with_columns(
    (
        scan_pre_full.metadata.grid.x0
        + pl.col("i")
        * scan_pre_full.metadata.grid.u_length
        / scan_pre_full.metadata.grid.i_length
    ).alias("x"),
    (
        scan_pre_full.metadata.grid.y0
        - pl.col("j")
        * scan_pre_full.metadata.grid.v_length
        / scan_pre_full.metadata.grid.j_length
    ).alias("y"),
).select("x", "y", pl.exclude("x", "y"))
df_post_full = scan_post_full.data.with_columns(
    (
        scan_post_full.metadata.grid.x0
        + pl.col("i")
        * scan_post_full.metadata.grid.u_length
        / scan_post_full.metadata.grid.i_length
    ).alias("x"),
    (
        scan_post_full.metadata.grid.y0
        - pl.col("j")
        * scan_post_full.metadata.grid.v_length
        / scan_post_full.metadata.grid.j_length
    ).alias("y"),
).select("x", "y", pl.exclude("x", "y"))
# %%
df_pre_full = min_to_zero(df_pre_full, "height")
df_pre_full = min_to_zero(df_pre_full, "height_retrace")
df_post_full = min_to_zero(df_post_full, "height")
df_post_full = min_to_zero(df_post_full, "height_retrace")

# %%
zmax = max(
    df_pre_full.get_column("height").max(), df_post_full.get_column("height").max()
)
imshow(df_pre_full, "height", zmax=zmax).show()

# %%
imshow(df_post_full, "height", zmax=zmax).show()
# %%
x_pre, y_pre, z_pre = to_grid(df_pre_full, "height")
x_post, y_post, z_post = to_grid(df_post_full, "height")

z_post_on_pre = resample(x_post, y_post, z_post, x_pre, y_pre)
rows = np.isfinite(z_post_on_pre).all(axis=1)
cols = np.isfinite(z_post_on_pre).all(axis=0)
(shift_r, shift_c), *_ = phase_cross_correlation(
    z_pre[np.ix_(rows, cols)],
    z_post_on_pre[np.ix_(rows, cols)],
    upsample_factor=20,
)
dx = shift_c * (x_pre[1] - x_pre[0])
dy = shift_r * (y_pre[1] - y_pre[0])
z_post_on_pre = resample(x_post, y_post, z_post, x_pre, y_pre, dx=dx, dy=dy)

diff = z_post_on_pre - z_pre
diff -= np.nanmedian(diff)

J, I = np.meshgrid(np.arange(len(y_pre)), np.arange(len(x_pre)), indexing="ij")
Y, X = np.meshgrid(y_pre, x_pre, indexing="ij")
df_height_diff = pl.DataFrame({
    "i": I.ravel(),
    "j": J.ravel(),
    "x": X.ravel(),
    "y": Y.ravel(),
    "height": diff.ravel(),
})
imshow(
    df_height_diff.filter(pl.col("y") < 20e-6),
    "height",
    color_continuous_scale="RdBu_r",
    color_continuous_midpoint=0,
).show()

# %%

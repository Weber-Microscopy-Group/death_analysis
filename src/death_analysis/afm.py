# Analyze before and after afm images.
# %%
import pathlib

import jpk_reader_rs as jpk
import nanoplot_utils as utils
import numpy as np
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


# %%
# full scan comparison
scan_pre_full = jpk.scan.load(str(AFM_DIR / FILENAME_IMG_PRE_FULL))
scan_post_full = jpk.scan.load(str(AFM_DIR / FILENAME_IMG_POST_FULL))
# %%
df_pre_full = utils.jpk.with_absolute_coordiantes(scan_pre_full)
df_post_full = utils.jpk.with_absolute_coordinates(scan_post_full)
# %%
df_pre_full = utils.jpk.min_to_zero(df_pre_full, "height")
df_pre_full = utils.jpk.min_to_zero(df_pre_full, "height_retrace")
df_post_full = utils.jpk.min_to_zero(df_post_full, "height")
df_post_full = utils.jpk.min_to_zero(df_post_full, "height_retrace")

# %%
zmax = max(
    df_pre_full.get_column("height").max(), df_post_full.get_column("height").max()
)
utils.jpk.imshow(df_pre_full, "height", zmax=zmax).show()

# %%
utils.jpk.imshow(df_post_full, "height", zmax=zmax).show()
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
# %%
df = df_height_diff.filter(pl.col("y") < 20e-6)
utils.jpk.imshow(
    df, "height", **utils.plot.clipped_diverging(df.get_column("height"))
).show()

# %%

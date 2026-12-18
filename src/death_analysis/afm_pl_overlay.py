# Overlay of PL intensity video and AFM images.

# %%
import pathlib

import jpk_reader_rs as jpk
import nanoplot_tokupic as toku
import nanoplot_utils as utils
import numpy as np
import plotly.express as px
import polars as pl

# %%
DATA_DIR = pathlib.Path(__file__).parent.parent.parent.parent / "data"
DATA_DIR_PL = DATA_DIR / "261119_pl"
DATA_DIR_AFM = DATA_DIR / "261119_afm"
FILE_PATH_PL = DATA_DIR_PL / "good_death.dcm"
FILE_PATH_AFM_FULL = DATA_DIR_AFM / "pre-full.jpk"
FILE_PATH_AFM_ZOOM_01 = DATA_DIR_AFM / "pre-zoom-01.jpk"
FILE_PATH_AFM_ZOOM_02 = DATA_DIR_AFM / "pre-zoom-02.jpk"
FILE_PATH_AFM_ZOOM_03 = DATA_DIR_AFM / "pre-zoom-03.jpk"
FILE_PATH_AFM_POST_FULL = DATA_DIR_AFM / "post-full.jpk"
FILE_PATH_AFM_POST = DATA_DIR_AFM / "post-zoom.jpk"
FILE_PATH_AFM_POST_ZOOM = DATA_DIR_AFM / "post-zoom-single.jpk"

PL_PIXEL_SIZE = 6.5e-6
PL_MAGNIFICATION = 100

# %%
vid = toku.load(DATA_DIR_PL / FILE_PATH_PL)

afm_full = jpk.scan.load(FILE_PATH_AFM_FULL)
afm_zoom_01 = jpk.scan.load(FILE_PATH_AFM_ZOOM_01)
afm_zoom_02 = jpk.scan.load(FILE_PATH_AFM_ZOOM_02)
afm_zoom_03 = jpk.scan.load(FILE_PATH_AFM_ZOOM_03)
afm_post = jpk.scan.load(FILE_PATH_AFM_POST)
afm_post_full = jpk.scan.load(FILE_PATH_AFM_POST_FULL)
afm_post = jpk.scan.load(FILE_PATH_AFM_POST)
afm_post_zoom = jpk.scan.load(FILE_PATH_AFM_POST_ZOOM)
# %%
# AFM pre analysis
df_full = utils.jpk.with_coordinates(afm_full)
df_zoom_01 = utils.jpk.with_coordinates(afm_zoom_01)
df_zoom_02 = utils.jpk.with_coordinates(afm_zoom_02)
df_zoom_03 = utils.jpk.with_coordinates(afm_zoom_03)
df_post_full = utils.jpk.with_coordinates(afm_post_full)
df_post = utils.jpk.with_coordinates(afm_post)
df_post_zoom = utils.jpk.with_coordinates(afm_post_zoom)

df_full = utils.jpk.min_to_zero(df_full, "height")
df_full = utils.jpk.min_to_zero(df_full, "height_retrace")
df_zoom_01 = utils.jpk.min_to_zero(df_zoom_01, "height")
df_zoom_01 = utils.jpk.min_to_zero(df_zoom_01, "height_retrace")
df_zoom_02 = utils.jpk.min_to_zero(df_zoom_02, "height")
df_zoom_02 = utils.jpk.min_to_zero(df_zoom_02, "height_retrace")
df_zoom_03 = utils.jpk.min_to_zero(df_zoom_03, "height")
df_zoom_03 = utils.jpk.min_to_zero(df_zoom_03, "height_retrace")
df_post_full = utils.jpk.min_to_zero(df_post_full, "height")
df_post_full = utils.jpk.min_to_zero(df_post_full, "height_retrace")
df_post = utils.jpk.min_to_zero(df_post, "height")
df_post = utils.jpk.min_to_zero(df_post, "height_retrace")
df_post_zoom = utils.jpk.min_to_zero(df_post_zoom, "height")
df_post_zoom = utils.jpk.min_to_zero(df_post_zoom, "height_retrace")

# %%
utils.jpk.imshow(df_full, "height", x="u", y="v").show()
utils.jpk.imshow(df_zoom_01, "height", x="u", y="v").show()
utils.jpk.imshow(df_zoom_02, "height", x="u", y="v").show()
utils.jpk.imshow(df_zoom_03, "height", x="u", y="v").show()
utils.jpk.imshow(df_post_full, "height", x="u", y="v").show()
utils.jpk.imshow(df_post, "height", x="u", y="v").show()
utils.jpk.imshow(df_post_zoom, "height", x="u", y="v").show()
# %%
df_afm = df_zoom_03.with_columns(
    (pl.col("u") - pl.col("u").max() / 2).alias("uc"),
    (pl.col("v") - pl.col("v").max() / 2).alias("vc"),
)
# %%
fdx, jdx, idx = np.indices(vid.data.shape)
idx_len = np.max(idx) + 1
jdx_len = np.max(jdx) + 1
df_vid = (
    pl
    .DataFrame({
        "frame": fdx.ravel(),
        "j": jdx.ravel(),
        "i": idx.ravel(),
        "value": vid.data.ravel(),
    })
    .with_columns(
        (pl.col("i") * PL_PIXEL_SIZE / PL_MAGNIFICATION).alias("u"),
        (pl.col("j") * PL_PIXEL_SIZE / PL_MAGNIFICATION).alias("v"),
        ((pl.col("i") - int(idx_len / 2)) * PL_PIXEL_SIZE / PL_MAGNIFICATION).alias(
            "uc"
        ),
        ((pl.col("j") - int(jdx_len / 2)) * PL_PIXEL_SIZE / PL_MAGNIFICATION).alias(
            "vc"
        ),
    )
    .select("frame", "j", "i", "v", "u", "vc", "uc", "value")
)
# %%
utils.jpk.imshow(df_afm, "height", x="uc", y="vc").show()
utils.jpk.imshow(df_vid.filter(pl.col("frame") == 0), "value", x="uc", y="vc").show()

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
df_afm_zoom = df_zoom_03.with_columns(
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
utils.jpk.imshow(df_afm_zoom, "height", x="uc", y="vc").show()
utils.jpk.imshow(df_vid.filter(pl.col("frame") == 0), "value", x="uc", y="vc").show()


# %%
# Overlay: AFM sets the hue of each pixel, PL intensity sets its brightness.
def _grid(df: pl.DataFrame, ch: str, x: str, y: str):
    """Pivot an (i, j) scan into a dense image.

    Returns:
        x coordinates, y coordinates, and the image indexed as [..., y, x],
        with a leading frame axis if `df` has a `frame` column.
    """
    i = df.get_column("i").to_numpy()
    j = df.get_column("j").to_numpy()
    i0, j0 = i.min(), j.min()
    x_vals = np.sort(df.filter(pl.col("j") == j0).get_column(x).unique().to_numpy())
    y_vals = np.sort(df.filter(pl.col("i") == i0).get_column(y).unique().to_numpy())
    if "frame" in df.columns:
        frames = df.get_column("frame").to_numpy()
        f0 = frames.min()
        img = np.full((frames.max() - f0 + 1, len(y_vals), len(x_vals)), np.nan)
        img[frames - f0, j - j0, i - i0] = df.get_column(ch).to_numpy()
    else:
        img = np.full((len(y_vals), len(x_vals)), np.nan)
        img[j - j0, i - i0] = df.get_column(ch).to_numpy()
    return x_vals, y_vals, img


def _normalize(a: np.ndarray, clip: tuple[float, float] = (1, 99)) -> np.ndarray:
    lo, hi = np.nanpercentile(a, clip)
    return np.clip((a - lo) / (hi - lo), 0, 1)


def overlay(
    df_bg: pl.DataFrame,
    df_vid: pl.DataFrame,
    bg_ch: str = "height",
    vid_ch: str = "value",
    x: str = "uc",
    y: str = "vc",
    cmap: str = "viridis",
    clip: tuple[float, float] = (1, 99),
):
    """Color a video with a static background image.

    The output is sampled on the background's pixel grid, cropped to where it
    overlaps the video. Each pixel's color comes from `bg_ch` of `df_bg` mapped
    through `cmap`; its brightness is scaled by `vid_ch` of `df_vid` at the
    nearest video pixel. Both channels are normalized to [0, 1] between the
    `clip` percentiles; the video over all its frames, so brightness is
    comparable between frames.

    Returns:
        x coordinates, y coordinates, and RGB frames as uint8 of shape
        (frame, y, x, 3).
    """
    import matplotlib

    bg_x, bg_y, bg = _grid(df_bg, bg_ch, x, y)
    vid_x, vid_y, vid = _grid(df_vid, vid_ch, x, y)

    # Background pixels inside the video's field of view.
    dx = vid_x[1] - vid_x[0]
    dy = vid_y[1] - vid_y[0]
    in_x = (bg_x >= vid_x[0] - dx / 2) & (bg_x <= vid_x[-1] + dx / 2)
    in_y = (bg_y >= vid_y[0] - dy / 2) & (bg_y <= vid_y[-1] + dy / 2)
    if not (in_x.any() and in_y.any()):
        raise ValueError("Background and video do not overlap.")
    bg_x, bg_y, bg = bg_x[in_x], bg_y[in_y], bg[np.ix_(in_y, in_x)]

    # Nearest video pixel for each background pixel.
    vi = np.clip(np.rint((bg_x - vid_x[0]) / dx).astype(int), 0, len(vid_x) - 1)
    vj = np.clip(np.rint((bg_y - vid_y[0]) / dy).astype(int), 0, len(vid_y) - 1)
    intensity = _normalize(vid, clip)[:, vj[:, None], vi[None, :]]

    color = matplotlib.colormaps[cmap](_normalize(bg, clip))[..., :3]
    color[np.isnan(bg)] = 0
    rgb = color[None] * np.nan_to_num(intensity)[..., None]
    return bg_x, bg_y, (rgb * 255).round().astype(np.uint8)


def animate_overlay(x_vals, y_vals, rgb, frames=None, duration: float = 100):
    """Animate RGB frames from `overlay`.

    Args:
        frames: Frame numbers to label the slider with.
        duration: Time each frame is shown during playback, in ms.
    """
    fig = px.imshow(
        rgb,
        x=x_vals,
        y=y_vals,
        origin="lower",
        animation_frame=0,
        labels={"animation_frame": "frame"},
    )
    if frames is not None:
        for step, f in zip(fig.layout.sliders[0].steps, frames):
            step.label = str(f)
    fig.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"] = duration
    fig.layout.updatemenus[0].buttons[0].args[1]["transition"]["duration"] = 0
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)
    return fig


def overlay_to_gif(
    rgb: np.ndarray,
    out: pathlib.Path | str,
    duration: float = 100,
    scale: int = 4,
    loop: int = 0,
):
    """Save RGB frames from `overlay` as a gif.

    Args:
        rgb: Frames of shape (frame, y, x, 3) as uint8.
        out: Output file path.
        duration: Time each frame is shown, in ms.
        scale: Integer upscaling factor; pixels are enlarged without smoothing.
        loop: Number of times to loop; 0 loops forever.
    """
    from PIL import Image

    # Rows run up in y; flip so the gif matches the plot's `origin="lower"`.
    frames = rgb[:, ::-1].repeat(scale, axis=1).repeat(scale, axis=2)
    images = [Image.fromarray(np.ascontiguousarray(f)) for f in frames]
    images[0].save(
        out,
        save_all=True,
        append_images=images[1:],
        duration=duration,
        loop=loop,
        optimize=False,
    )


# %%
OVERLAY_FRAMES = range(5020, 5050)
ov_x, ov_y, ov_rgb = overlay(
    df_afm_zoom,
    df_vid.filter(pl.col("frame").is_between(OVERLAY_FRAMES[0], OVERLAY_FRAMES[-1])),
)
# %%
animate_overlay(ov_x, ov_y, ov_rgb, frames=OVERLAY_FRAMES, duration=200).show()
# %%
overlay_to_gif(ov_rgb, "afm_pl_overlay.gif", duration=300)

# %%

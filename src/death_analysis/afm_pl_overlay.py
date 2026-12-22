# Overlay of PL intensity video and AFM images.

# %%
import pathlib

import jpk_reader_rs as jpk
import matplotlib
import nanoplot_tokupic as toku
import nanoplot_utils as utils
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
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
PL_FPS = 25_000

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
        (pl.col("frame") / PL_FPS).alias("time"),
        (pl.col("j") * PL_PIXEL_SIZE / PL_MAGNIFICATION).alias("v"),
        (pl.col("i") * PL_PIXEL_SIZE / PL_MAGNIFICATION).alias("u"),
        ((pl.col("j") - int(jdx_len / 2)) * PL_PIXEL_SIZE / PL_MAGNIFICATION).alias(
            "vc"
        ),
        ((pl.col("i") - int(idx_len / 2)) * PL_PIXEL_SIZE / PL_MAGNIFICATION).alias(
            "uc"
        ),
        # `value` scaled to [0, 1] between each pixel's min and max over all frames.
        (
            (pl.col("value") - pl.col("value").min())
            / (pl.col("value").max() - pl.col("value").min())
        )
        .over("i", "j")
        .alias("value_norm"),
    )
    .select("frame", "time", "j", "i", "v", "u", "vc", "uc", "value", "value_norm")
)
# %%
utils.jpk.imshow(df_afm_zoom, "height", x="uc", y="vc").show()
utils.jpk.imshow(df_vid.filter(pl.col("frame") == 0), "value", x="uc", y="vc").show()


# %%
# pixel intensity
def plot_pixel_traces(df: pl.DataFrame, ch: str = "value", step: int = 1):
    """Plot `ch` vs `frame` for every pixel of a video, in one plot.

    All pixels are drawn as a single WebGL trace, separated by gaps, so
    thousands of lines stay responsive. The mean over all pixels is drawn on top.

    Args:
        df: Video with columns `frame`, `i`, `j` and `ch`.
        ch: Channel to plot.
        step: Plot every `step`-th frame, to thin long videos.
    """
    frames = np.sort(df.get_column("frame").unique().to_numpy())[::step]
    df = df.filter(pl.col("frame").is_in(frames)).sort("j", "i", "frame")
    n_px = df.select(pl.struct("i", "j").n_unique()).item()
    values = df.get_column(ch).to_numpy().reshape(n_px, len(frames))
    pixels = df.select("i", "j").to_numpy()[:: len(frames)]

    # Pixels in the first and last line (min and max `j`) get their own color.
    j = pixels[:, 1]
    edge = (j == j.min()) | (j == j.max())
    groups = [
        ("pixel", ~edge, "rgba(42, 120, 214, 0.11)"),
        ("pixel, edge line", edge, "rgba(230, 120, 20, 0.1)"),
    ]

    fig = go.Figure()
    for name, sel, color in groups:
        n = sel.sum()
        if n == 0:
            continue
        # One row per pixel, with a NaN gap closing each line.
        gap = np.full((n, 1), np.nan)
        x = np.hstack([np.tile(frames, (n, 1)), gap]).ravel()
        y = np.hstack([values[sel], gap]).ravel()
        ij = np.repeat(pixels[sel], len(frames) + 1, axis=0)
        fig.add_trace(
            go.Scattergl(
                x=x,
                y=y,
                mode="lines",
                name=name,
                line={"width": 1, "color": color},
                customdata=ij,
                hovertemplate="i=%{customdata[0]}, j=%{customdata[1]}<br>"
                "frame=%{x}<br>" + ch + "=%{y}<extra></extra>",
            )
        )
    fig.add_trace(
        go.Scattergl(
            x=frames,
            y=values.mean(axis=0),
            mode="lines",
            name="mean",
            line={"width": 2, "color": "rgb(20, 20, 20)"},
            hovertemplate="frame=%{x}<br>mean=%{y:.0f}<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="frame", yaxis_title=ch, hovermode="closest")
    return fig


# %%
FRAME_DEATH_START = 4950
FRAME_DEATH_END = 5050

# %%
DATA_POINTS_PER_PIXEL = 1000
plot_pixel_traces(df_vid, step=int(df_vid.shape[0] / DATA_POINTS_PER_PIXEL)).show()

# %%
DEATH_BUFFER = 100
plot_pixel_traces(
    df_vid.filter(
        pl.col("frame").is_between(
            FRAME_DEATH_START - DEATH_BUFFER, FRAME_DEATH_END + DEATH_BUFFER
        )
    )
).show()

# %%


# %%
# Overlay: AFM sets the hue of each pixel, PL intensity sets its brightness.
def _grid(
    df: pl.DataFrame, ch: str, x: str, y: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a polars style dataframe to a numpy array with corresponding indexes.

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
    neutral: tuple[float, float, float] = (0.5, 0.5, 0.5),
):
    """Color a video with a static background image.

    The output covers the video's whole field of view, sampled at the
    background's pixel spacing and aligned with its pixels. Each pixel's color
    comes from `bg_ch` of `df_bg` mapped through `cmap`; where the background
    has no data, the color is `neutral` (RGB in [0, 1]). The brightness is
    scaled by `vid_ch` of `df_vid` at the nearest video pixel. Both channels are
    normalized to [0, 1] between the `clip` percentiles; the video over all its
    frames, so brightness is comparable between frames.

    Returns:
        x coordinates, y coordinates, and RGB frames as uint8 of shape
        (frame, y, x, 3).
    """
    bg_x, bg_y, bg = _grid(df_bg, bg_ch, x, y)
    vid_x, vid_y, vid = _grid(df_vid, vid_ch, x, y)

    def axis(bg_vals, vid_vals):
        """Output coordinates on the background's grid spanning the video,
        with the background and nearest video index of each."""
        step = bg_vals[1] - bg_vals[0]
        vid_step = vid_vals[1] - vid_vals[0]
        lo = vid_vals[0] - vid_step / 2
        hi = vid_vals[-1] + vid_step / 2
        k_lo = int(np.ceil((lo - bg_vals[0]) / step))
        k_hi = int(np.floor((hi - bg_vals[0]) / step))
        k = np.arange(k_lo, k_hi + 1)
        vals = bg_vals[0] + k * step
        vid_idx = np.rint((vals - vid_vals[0]) / vid_step).astype(int)
        return vals, k, np.clip(vid_idx, 0, len(vid_vals) - 1)

    out_x, bi, vi = axis(bg_x, vid_x)
    out_y, bj, vj = axis(bg_y, vid_y)
    intensity = _normalize(vid, clip)[:, vj[:, None], vi[None, :]]

    # Background values on the output grid; NaN outside the background.
    in_x = (bi >= 0) & (bi < len(bg_x))
    in_y = (bj >= 0) & (bj < len(bg_y))
    bg_out = np.full((len(out_y), len(out_x)), np.nan)
    bg_out[np.ix_(in_y, in_x)] = bg[np.ix_(bj[in_y], bi[in_x])]

    missing = np.isnan(bg_out)
    color = np.empty((*bg_out.shape, 3))
    color[missing] = neutral
    if not missing.all():
        color[~missing] = matplotlib.colormaps[cmap](
            _normalize(bg_out[~missing], clip)
        )[..., :3]
    rgb = color[None] * np.nan_to_num(intensity)[..., None]
    return out_x, out_y, (rgb * 255).round().astype(np.uint8)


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
# raw video
OVERLAY_FRAMES = range(FRAME_DEATH_START, FRAME_DEATH_END)
ov_x, ov_y, ov_rgb = overlay(
    df_afm_zoom,
    df_vid.filter(pl.col("frame").is_between(OVERLAY_FRAMES[0], OVERLAY_FRAMES[-1])),
)
# %%
animate_overlay(ov_x, ov_y, ov_rgb, frames=OVERLAY_FRAMES, duration=200).show()
# overlay_to_gif(ov_rgb, "afm_pl_overlay.gif", duration=300)

# %%
# normalize pixel to frame range
df_vid_death = (
    df_vid
    .filter(pl.col("frame").is_between(OVERLAY_FRAMES[0], OVERLAY_FRAMES[-1]))
    .with_columns(
        # `value` scaled to [0, 1] between each pixel's min and max in the range.
        (
            (pl.col("value") - pl.col("value").min())
            / (pl.col("value").max() - pl.col("value").min())
        )
        .over("i", "j")
        .alias("value_norm_rng"),
    )
    .with_columns((pl.col("value_norm_rng").round()).alias("value_binary"))
)
# %%
ov_x, ov_y, ov_rgb = overlay(df_afm_zoom, df_vid_death, vid_ch="value_norm_rng")
# %%
animate_overlay(ov_x, ov_y, ov_rgb, frames=OVERLAY_FRAMES, duration=200).show()
# overlay_to_gif(ov_rgb, "afm_pl_overlay_norm.gif", duration=300)
# %%
# binary video
OVERLAY_FRAMES_BINARY = range(5035, 5041)
ov_x, ov_y, ov_rgb = overlay(
    df_afm_zoom,
    df_vid_death.filter(
        pl.col("frame").is_between(OVERLAY_FRAMES_BINARY[0], OVERLAY_FRAMES_BINARY[-1])
    ),
    vid_ch="value_binary",
)
# %%
animate_overlay(ov_x, ov_y, ov_rgb, frames=OVERLAY_FRAMES_BINARY, duration=750).show()
# overlay_to_gif(ov_rgb, "afm_pl_overlay_binary.gif", duration=300)
# %%
# percentile video
NUMBER_OF_PERCENTILES = 5
OVERLAY_FRAMES_PERC = range(5020, 5050)
tdf = df_vid_death.with_columns(
    (
        (pl.col("value_norm") * NUMBER_OF_PERCENTILES).round() / NUMBER_OF_PERCENTILES
    ).alias("value_perc")
)
ov_x, ov_y, ov_rgb = overlay(
    df_afm_zoom,
    tdf.filter(
        pl.col("frame").is_between(OVERLAY_FRAMES_PERC[0], OVERLAY_FRAMES_PERC[-1])
    ),
    vid_ch="value_perc",
)
# %%
animate_overlay(ov_x, ov_y, ov_rgb, frames=OVERLAY_FRAMES_PERC, duration=500).show()
overlay_to_gif(ov_rgb, "afm_pl_overlay_quintile.gif", duration=300)
# %%

# Analysis of the PL intensity video

# %%
import pathlib

import matplotlib.pyplot as plt
import nanoplot_tokupic as toku
import nanoplot_utils.plot as nplot
import numpy as np
import plotly.graph_objects as go
import polars as pl
import scipy.ndimage

DATA_DIR = pathlib.Path(__file__).parent.parent.parent.parent / "data"
FILE_PATH = "261119_pl/good_death.dcm"

PL_PIXEL_SIZE = 6.5e-6
PL_MAGNIFICATION = 100
PL_FPS = 25_000

# %%
vid = toku.load(DATA_DIR / FILE_PATH)
# %%
frame_mean = vid.data.mean(axis=(1, 2))
plt.plot(frame_mean)
# %%
FRAME_PRISTINE = 5000
FRAME_DEAD_START = 5050
FRAME_DEAD_END = 5500
# %%
mean_pristine = vid.data[:FRAME_PRISTINE].mean(axis=0)
mean_dead = vid.data[FRAME_DEAD_START:FRAME_DEAD_END].mean(axis=0)
mean_half = (mean_pristine + mean_dead) / 2

# %%
px_traces = vid.data.reshape(vid.data.shape[0], -1).T
vid_binary = (vid.data > mean_half[None, :, :]).astype(np.uint8)
# %%
vid_sm = scipy.ndimage.uniform_filter1d(vid.data.astype(float), size=50, axis=0)
sm_mean_pristine = vid_sm[:FRAME_PRISTINE].mean(axis=0)
sm_mean_dead = vid_sm[FRAME_DEAD_START:FRAME_DEAD_END].mean(axis=0)
sm_mean_half = (sm_mean_pristine + sm_mean_dead) / 2
vid_sm_binary = (vid_sm > sm_mean_half[None, :, :]).astype(np.uint8)
# %%
ANIMATE_START = FRAME_PRISTINE + 20
ANIMATE_END = FRAME_PRISTINE + 50
nplot.animate(vid_sm_binary[ANIMATE_START:ANIMATE_END], speed=10)

# %%
nplot.to_gif(
    vid_sm_binary[ANIMATE_START:ANIMATE_END], "initial_death.gif", duration=300
)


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
DATA_POINTS_PER_PIXEL = 1000
plot_pixel_traces(df_vid, step=int(vid.frames / DATA_POINTS_PER_PIXEL)).show()

# %%
FRAME_PRISTINE = 5000
FRAME_DEAD_START = 5050
FRAME_DEAD_END = 5500
DEATH_BUFFER = 100
plot_pixel_traces(
    df_vid.filter(
        pl.col("frame").is_between(
            FRAME_DEAD_START - DEATH_BUFFER, FRAME_DEAD_END + DEATH_BUFFER
        )
    )
).show()
# %%

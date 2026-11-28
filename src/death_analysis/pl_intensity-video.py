# Analysis of the PL intensity video

# %%
import matplotlib.pyplot as plt
import nanoplot_tokupic as toku
import nanoplot_utils.plot as nplot
import numpy as np
import scipy.ndimage

# %%
FILE_PATH = "261119_pl/good_death.dcm"
vid = toku.load(FILE_PATH)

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

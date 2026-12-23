# Analysis of the electrical signal.
# %%
import pathlib

import jpk_reader_rs as jpk
import nanoplot_tokupic as toku
import polars as pl
from plotly import subplots

DATA_DIR = pathlib.Path(__file__).parent.parent.parent.parent / "data"
AFM_DIR = DATA_DIR / "261119_afm"
PL_DIR = DATA_DIR / "261119_pl"
FILENAME_SCOPE = "good_death.out"
FILENAME_PL = "good_death.dcm"
# %%
record = jpk.scope.load(AFM_DIR / FILENAME_SCOPE)
vid = toku.load(PL_DIR / FILENAME_PL)

df = record.data.rename({"precision-5": "current", "axis-8": "voltage"})
# %%
fig = subplots.make_subplots(specs=[[{"secondary_y": True}]])
fig.add_scatter(x=df.get_column("time"), y=df.get_column("current"), name="current")
fig.add_scatter(
    x=df.get_column("time"),
    y=df.get_column("voltage"),
    secondary_y=True,
    name="voltage",
)
fig.update_xaxes(title_text="time / s")
fig.show()
# %%
turn_on_time = df.filter(pl.col("voltage") > 0)[0]["time"][0]  # 10.039 s
# %%
FRAME_PRISTINE = 5000
FRAME_DEAD_START = 5050
FRAME_DEAD_END = 5500
# %%
# TODO: Plot current and PL intensity traces together

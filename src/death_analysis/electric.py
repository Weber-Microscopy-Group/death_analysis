# Analysis of the electrical signal.
# %%
import pathlib

import jpk_reader_rs as jpk
from plotly import subplots
import polars as pl

DATA_DIR = pathlib.Path(__file__).parent.parent.parent.parent / "data"

# %%
AFM_DIR = DATA_DIR.joinpath("261119_afm")
FILENAME = "good_death.out"
df = jpk.scope.load_data(str(AFM_DIR.joinpath(FILENAME)))
df = df.rename({"precision-5": "current", "axis-8": "voltage"})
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

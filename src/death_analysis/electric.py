# Analysis of the electrical signal.

# %%
import jpk_reader_rs as jpk
import plotly.express as px

# %%
AFM_DIR = "../../../261119_afm"
FILENAME = "good_death.out"
df = jpk.scope.load_data(AFM_DIR + "/" + FILENAME)
# %%
px.scatter(
    x=df.get_column("time"),
    y=df.get_column("precision-5"),
)
# %%

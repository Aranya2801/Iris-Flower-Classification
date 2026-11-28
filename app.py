"""Small demo UI.  streamlit run app.py"""
import matplotlib.pyplot as plt
import streamlit as st

from iris_study.data import SPECIES, load_iris
from iris_study.plotting import COLORS
from iris_study.predict import load, predict

st.set_page_config(page_title="Iris classifier", layout="centered")
st.title("Iris species classifier")
st.write(
    "LDA trained on Fisher's iris data. Besides the most likely species, it "
    "shows a conformal prediction set: every species that can't be ruled out "
    "at the chosen confidence level."
)

df = load_iris()
bundle = load()

c1, c2 = st.columns(2)
with c1:
    sl = st.slider("sepal length (cm)", 4.0, 8.0, 5.8, 0.1)
    sw = st.slider("sepal width (cm)", 2.0, 4.5, 3.0, 0.1)
with c2:
    pl = st.slider("petal length (cm)", 1.0, 7.0, 4.4, 0.1)
    pw = st.slider("petal width (cm)", 0.1, 2.6, 1.4, 0.1)
conf = st.select_slider("confidence level", [0.8, 0.9, 0.95], value=0.9)

r = predict([sl, sw, pl, pw], alpha=1 - conf, bundle=bundle)[0]
st.subheader(f"Most likely: *Iris {r['species']}*")
st.write(f"{conf:.0%} prediction set: **{', '.join(r['prediction_set']) or 'empty'}**")
if len(r["prediction_set"]) > 1:
    st.info("This flower sits in the region where versicolor and virginica overlap.")
elif not r["prediction_set"]:
    st.warning("None of the species look typical for these measurements.")
st.bar_chart(r["probabilities"])

fig, ax = plt.subplots(figsize=(5, 3.5))
for s in SPECIES:
    d = df[df.species == s]
    ax.scatter(d.petal_length_cm, d.petal_width_cm, s=14, alpha=0.6,
               color=COLORS[s], label=s)
ax.scatter([pl], [pw], marker="*", s=250, color="black", label="your flower")
ax.set_xlabel("petal length (cm)")
ax.set_ylabel("petal width (cm)")
ax.legend(fontsize=8)
st.pyplot(fig)

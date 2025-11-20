import streamlit as st
from pathlib import Path

st.set_page_config(page_title="Graphs", layout="wide")
st.title("Stored Figures")
st.caption("Images are saved by the notebook into the /images folder. This page only displays what already exists.")

img_dir = Path("images")
if not img_dir.exists():
	st.warning("The images folder does not exist yet. Run the notebook to generate plots.")
else:
	pngs = sorted([p for p in img_dir.glob("*.png")])
	if not pngs:
		st.warning("No PNG files found in images/. Run the notebook cells that produce plots to create them.")
	else:
		cols = st.columns(3)
		for i, p in enumerate(pngs):
			col = cols[i % 3]
			col.image(str(p), caption=p.name, use_container_width=True)

st.divider()

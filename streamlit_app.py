import streamlit as st

st.set_page_config(page_title="BioLab Suite", page_icon="🧬", layout="wide")

paginas = [
    st.Page("views/home.py", title="Inicio", icon="🏠", default=True),
]
st.navigation(paginas).run()
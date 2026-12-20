"""Streamlit entry point: "Wo entsteht Verspätung im Fernverkehr?".

Two pages: the map itself and a page that explains every number.
The app only reads the small files written by ``src/build_data.py``.

Usage:
    streamlit run app/streamlit_app.py
"""

import streamlit as st

import page_method
import page_network
from core import data_ready

st.set_page_config(page_title="Wo entsteht Verspätung?", page_icon="🚆",
                   layout="wide")

if not data_ready():
    st.error("Die vorberechneten Daten fehlen. Bitte zuerst "
             "`python src/build_data.py` ausführen oder mit "
             "`docker compose up` starten.")
    st.stop()

network = st.Page(page_network.render, title="Netzkarte", icon="🗺️",
                  url_path="netz", default=True)
method = st.Page(page_method.render, title="So rechnen wir", icon="📖",
                 url_path="methode")
st.session_state["network_page"] = network
st.session_state["method_page"] = method
st.navigation([network, method]).run()

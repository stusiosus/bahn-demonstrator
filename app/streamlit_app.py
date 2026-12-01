"""Streamlit entry point: "Wann komme ich an?".

Two pages: the demonstrator itself and a page that explains every number.
The app only reads the small files written by ``src/build_data.py``.

Usage:
    streamlit run app/streamlit_app.py
"""

import streamlit as st

import page_method
import page_trip
from core import data_ready

st.set_page_config(page_title="Wann komme ich an?", page_icon="🚆",
                   layout="wide")

if not data_ready():
    st.error("Die vorberechneten Daten fehlen. Bitte zuerst "
             "`python src/build_data.py` ausführen oder mit "
             "`docker compose up` starten.")
    st.stop()

trip = st.Page(page_trip.render, title="Meine Fahrt", icon="🚆",
               url_path="fahrt", default=True)
method = st.Page(page_method.render, title="So rechnen wir", icon="📖",
                 url_path="methode")
st.session_state["trip_page"] = trip
st.session_state["method_page"] = method
st.navigation([trip, method]).run()

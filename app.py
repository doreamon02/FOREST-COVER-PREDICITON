import streamlit as st
import numpy as np
import joblib

# Load model
model = joblib.load("forest_cover_model.pkl")

st.title("🌲 Forest Cover Type Prediction")
st.write(
    "Predict the forest cover type (1–7) using "
    "environmental and geographical features."
)

# Sidebar inputs
st.sidebar.header("Enter Feature Values")

# Numeric inputs
elevation = st.sidebar.number_input("Elevation (m)", 1800, 4000, 2500)
aspect = st.sidebar.number_input("Aspect (°)", 0, 360, 100)
slope = st.sidebar.number_input("Slope (°)", 0, 90, 10)
hd_hydro = st.sidebar.number_input("Horiz. Dist to Hydrology", 0, 1000, 100)
vd_hydro = st.sidebar.number_input("Vert. Dist to Hydrology", -300, 300, 30)
hd_road = st.sidebar.number_input("Horiz. Dist to Roadways", 0, 10000, 500)
hill_9am = st.sidebar.number_input("Hillshade 9am", 0, 255, 200)
hill_noon = st.sidebar.number_input("Hillshade Noon", 0, 255, 210)
hill_3pm = st.sidebar.number_input("Hillshade 3pm", 0, 255, 180)
hd_fire = st.sidebar.number_input("Horiz. Dist to Fire Points", 0, 10000, 1000)

# Wilderness Area (4 binary)
st.sidebar.subheader("Wilderness Area")
wilderness = st.sidebar.selectbox("Select Area", [1, 2, 3, 4])
wilderness_cols = [0, 0, 0, 0]
wilderness_cols[wilderness - 1] = 1

# Soil Type (40 binary)
st.sidebar.subheader("Soil Type")
soil_type = st.sidebar.slider("Select Soil Type (1–40)", 1, 40, 10)
soil_cols = [0] * 40
soil_cols[soil_type - 1] = 1

# Combine features (10 + 4 + 40 = 54) + add 1 dummy = 55
features = [
    elevation, aspect, slope, hd_hydro, vd_hydro, hd_road,
    hill_9am, hill_noon, hill_3pm, hd_fire
] + wilderness_cols + soil_cols + [0]  # <-- extra dummy feature

if st.button("🔍 Predict Cover Type"):
    X_input = np.array(features).reshape(1, -1)
    prediction = model.predict(X_input)[0]

    cover_types = {
        1: "Spruce/Fir",
        2: "Lodgepole Pine",
        3: "Ponderosa Pine",
        4: "Cottonwood/Willow",
        5: "Aspen",
        6: "Douglas-fir",
        7: "Krummholz"
    }

    result = cover_types.get(prediction, "Unknown")
    st.success(f"🌿 Predicted Cover Type: {result} (Type {prediction})")

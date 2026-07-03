import streamlit as st
import pickle
import pandas as pd
import numpy as np

# ----------------------------
# Load Model and Data
# ----------------------------

pipe = pickle.load(open('pipe.pkl', 'rb'))
df = pickle.load(open('df.pkl', 'rb'))

# ----------------------------
# Title
# ----------------------------

st.title("💻 Laptop Price Predictor")

# ----------------------------
# User Inputs
# ----------------------------

company = st.selectbox('Brand', sorted(df['Company'].unique()))

type_name = st.selectbox('Type', sorted(df['TypeName'].unique()))

ram = st.selectbox('RAM (GB)', [2, 4, 6, 8, 12, 16, 24, 32, 64])

weight = st.number_input(
    'Weight of Laptop (kg)',
    min_value=0.5,
    max_value=5.0,
    value=2.0,
    step=0.1
)

touchscreen = st.selectbox('Touchscreen', ['No', 'Yes'])

ips = st.selectbox('IPS', ['No', 'Yes'])

screen_size = st.number_input(
    'Screen Size (Inches)',
    min_value=10.0,
    max_value=20.0,
    value=15.6,
    step=0.1
)

resolution = st.selectbox(
    'Screen Resolution',
    (
        '1920x1080',
        '1366x768',
        '1600x900',
        '3840x2160',
        '3200x1800',
        '2880x1800',
        '2560x1600',
        '2560x1440',
        '2304x1440'
    )
)

cpu = st.selectbox(
    'CPU',
    sorted(df['Cpu brand'].unique())
)

hdd = st.selectbox(
    'HDD (GB)',
    [0, 128, 256, 512, 1024, 2048]
)

ssd = st.selectbox(
    'SSD (GB)',
    [0, 8, 128, 256, 512, 1024]
)

gpu = st.selectbox(
    'GPU',
    sorted(df['Gpu_brand'].unique())
)

os = st.selectbox(
    'Operating System',
    sorted(df['os'].unique())
)

# ----------------------------
# Predict Button
# ----------------------------

if st.button('Predict Price'):

    touchscreen = 1 if touchscreen == 'Yes' else 0
    ips = 1 if ips == 'Yes' else 0

    X_res = int(resolution.split('x')[0])
    Y_res = int(resolution.split('x')[1])

    ppi = ((X_res**2 + Y_res**2) ** 0.5) / screen_size

    query = pd.DataFrame(
        {
            'Company': [company],
            'TypeName': [type_name],
            'Ram': [ram],
            'Weight': [weight],
            'Touchscreen': [touchscreen],
            'Ips': [ips],
            'ppi': [ppi],
            'Cpu brand': [cpu],
            'HDD': [hdd],
            'SSD': [ssd],
            'Gpu_brand': [gpu],
            'os': [os]
        }
    )

    prediction = np.exp(pipe.predict(query)[0])

    st.success(f"💰 Estimated Laptop Price: ₹ {int(prediction):,}")
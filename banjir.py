

import streamlit as st
import pickle
import pandas as pd
import numpy as np

st.set_page_config(layout="wide", page_title="Sistem Prediksi Risiko Banjir")

# --- 1. Memuat Model dan Pra-prosesor yang Sudah Disimpan ---
@st.cache_resource
def load_resources():
    try:
        with open('model_banjir_final.pkl', 'rb') as file:
            model = pickle.load(file)
        with open('label_encoder.pkl', 'rb') as file:
            le = pickle.load(file)
        with open('standard_scaler.pkl', 'rb') as file:
            scaler = pickle.load(file)
        return model, le, scaler
    except Exception as e:
        st.error(f"Error memuat file model atau pra-prosesor: {e}")
        st.stop() # Hentikan aplikasi jika file tidak bisa dimuat

model, le, scaler = load_resources()

# --- 2. Antarmuka Pengguna Streamlit ---
st.title("🌊 Sistem Prediksi Risiko Banjir Bandang Kota Kendari")
st.markdown("##### Prediksi Tingkat Risiko Banjir berdasarkan Curah Hujan dan Karakteristik Spasial")

st.sidebar.header("Input Data Prediksi")

# Input Widgets
curah_hujan_mm = st.sidebar.number_input(
    "Curah Hujan Bulan Ini (mm)", min_value=0.0, max_value=1000.0, value=250.0, step=10.0
)
curah_hujan_3_bulan_mm = st.sidebar.number_input(
    "Curah Hujan 3 Bulan Terakhir (mm)", min_value=0.0, max_value=3000.0, value=750.0, step=10.0
)
bulan_ke = st.sidebar.slider(
    "Bulan ke-", min_value=1, max_value=12, value=6
)

st.sidebar.subheader("Karakteristik Kerawanan Wilayah (Ha)")
sangat_rendah_ha = st.sidebar.number_input(
    "Sangat Rendah (Ha)", min_value=0.0, value=1000.0
)
rendah_ha = st.sidebar.number_input(
    "Rendah (Ha)", min_value=0.0, value=50.0
)
sedang_ha = st.sidebar.number_input(
    "Sedang (Ha)", min_value=0.0, value=20.0
)
tinggi_ha = st.sidebar.number_input(
    "Tinggi (Ha)", min_value=0.0, value=5.0
)

# Hitung proporsi dari luas area yang dimasukkan
total_area = sangat_rendah_ha + rendah_ha + sedang_ha + tinggi_ha
proporsi_kerawanan_tinggi = tinggi_ha / total_area if total_area > 0 else 0.0
proporsi_kerawanan_sedang = sedang_ha / total_area if total_area > 0 else 0.0

st.sidebar.subheader("Koordinat Lokasi")
longitude = st.sidebar.number_input(
    "Longitude", min_value=122.0, max_value=123.0, value=122.5, format="%.4f"
)
latitude = st.sidebar.number_input(
    "Latitude", min_value=-5.0, max_value=-3.0, value=-4.0, format="%.4f"
)

# Tampilkan proporsi yang dihitung (informasi saja)
st.sidebar.markdown(f"_Proporsi Kerawanan Tinggi (terhitung): {proporsi_kerawanan_tinggi:.4f}_")
st.sidebar.markdown(f"_Proporsi Kerawanan Sedang (terhitung): {proporsi_kerawanan_sedang:.4f}_")

# --- 3. Tombol Prediksi ---
if st.sidebar.button("Prediksi Risiko Banjir"):
    # Siapkan data input dalam format DataFrame
    input_data = pd.DataFrame({
        'Curah Hujan (mm)': [curah_hujan_mm],
        'Curah Hujan 3 Bulan (mm)': [curah_hujan_3_bulan_mm],
        'Bulan_ke': [bulan_ke],
        'Sangat Rendah (Ha)': [sangat_rendah_ha],
        'Rendah (Ha)': [rendah_ha],
        'Sedang (Ha)': [sedang_ha],
        'Tinggi (Ha)': [tinggi_ha],
        'Proporsi Kerawanan Tinggi': [proporsi_kerawanan_tinggi],
        'Proporsi Kerawanan Sedang': [proporsi_kerawanan_sedang],
        'Longitude': [longitude],
        'Latitude': [latitude]
    })

    # Urutan kolom harus sama dengan fitur yang digunakan saat pelatihan
    fitur_cols = [
        'Curah Hujan (mm)', 'Curah Hujan 3 Bulan (mm)', 'Bulan_ke',
        'Sangat Rendah (Ha)', 'Rendah (Ha)', 'Sedang (Ha)', 'Tinggi (Ha)',
        'Proporsi Kerawanan Tinggi', 'Proporsi Kerawanan Sedang',
        'Longitude', 'Latitude'
    ]
    input_data = input_data[fitur_cols]

    # Skala fitur input
    input_scaled = scaler.transform(input_data)

    # Lakukan prediksi
    prediction_encoded = model.predict(input_scaled)

    # Dekode hasil prediksi kembali ke label asli
    prediction_label = le.inverse_transform(prediction_encoded)

    # --- 4. Tampilkan Hasil Prediksi ---
    st.subheader("Hasil Prediksi Tingkat Risiko Banjir:")
    risiko = prediction_label[0]

    # Berikan warna berdasarkan tingkat risiko
    if risiko == 'Sangat Tinggi':
        st.error(f"Tingkat Risiko: **{risiko}**")
    elif risiko == 'Tinggi':
        st.warning(f"Tingkat Risiko: **{risiko}**")
    elif risiko == 'Sedang':
        st.info(f"Tingkat Risiko: **{risiko}**")
    else:
        st.success(f"Tingkat Risiko: **{risiko}**")

    st.write("Data Yang Dimasukan : ")
    st.dataframe(input_data)

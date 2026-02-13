
import streamlit as st
import pandas as pd
import pickle
import numpy as np
from sklearn.preprocessing import LabelEncoder

st.set_page_config(layout='wide')

st.title('Prediksi Gaji Peserta Pelatihan Vokasi')

# 1. Muat Model dan Scaler yang Telah Disimpan
with open('best_model.pkl', 'rb') as file:
    loaded_model = pickle.load(file)

with open('scaler.pkl', 'rb') as file:
    loaded_scaler = pickle.load(file)

with open('df_bersih_for_streamlit.pkl', 'rb') as file:
    df_bersih_artifact = pickle.load(file)

with open('X_train_columns_for_streamlit.pkl', 'rb') as file:
    X_train_columns_artifact = pickle.load(file)

# 2. Fungsi untuk Preprocessing Data Input Baru dan Prediksi
def predict_salary(usia, durasi_jam, nilai_ujian, pendidikan, jurusan, jenis_kelamin, status_bekerja):
    new_data = pd.DataFrame([{
        'Usia': usia,
        'Durasi_Jam': durasi_jam,
        'Nilai_Ujian': nilai_ujian,
        'Pendidikan': pendidikan,
        'Jurusan': jurusan,
        'Jenis_Kelamin': jenis_kelamin,
        'Status_Bekerja': status_bekerja
    }])

    # a. Label Encoding untuk 'Pendidikan' dan 'Jurusan'
    list_label_enc = ['Pendidikan', 'Jurusan']
    df_label_new = pd.DataFrame()
    for col in list_label_enc:
        le = LabelEncoder()
        le.fit(df_bersih_artifact[col].unique())
        df_label_new[col] = le.transform(new_data[col])

    # b. One-Hot Encoding untuk 'Jenis_Kelamin' dan 'Status_Bekerja'
    list_one_hot = ['Jenis_Kelamin', 'Status_Bekerja']
    df_onehot_temp = pd.get_dummies(new_data[list_one_hot], prefix=list_one_hot)

    original_onehot_cols = [col for col in X_train_columns_artifact if col.startswith(('Jenis_Kelamin_', 'Status_Bekerja_'))]
    df_onehot_new = pd.DataFrame(0, index=new_data.index, columns=original_onehot_cols)
    for col in df_onehot_temp.columns:
        if col in df_onehot_new.columns:
            df_onehot_new[col] = df_onehot_temp[col]
    df_onehot_new = df_onehot_new.astype(int)

    # c. Kolom Numerik
    kolom_numerik = ['Usia', 'Durasi_Jam', 'Nilai_Ujian']
    df_numerik_new = new_data[kolom_numerik].copy()

    # Gabungkan semua fitur yang sudah diproses (sebelum scaling)
    unscaled_processed_data = pd.concat([df_numerik_new, df_label_new, df_onehot_new], axis=1)
    final_features_order = X_train_columns_artifact.tolist()
    processed_data = pd.DataFrame(loaded_scaler.transform(unscaled_processed_data[final_features_order]), columns=final_features_order)

    # Lakukan prediksi
    predicted_value = loaded_model.predict(processed_data)
    return predicted_value[0]

# Streamlit UI untuk input
st.header("Masukkan Data Peserta:")

col1, col2, col3 = st.columns(3)

with col1:
    usia = st.slider("Usia", min_value=18, max_value=60, value=25)
    durasi_jam = st.slider("Durasi Jam Pelatihan", min_value=20, max_value=100, value=50)
    nilai_ujian = st.slider("Nilai Ujian", min_value=50.0, max_value=100.0, value=75.0, step=0.1)

with col2:
    pendidikan_options = df_bersih_artifact['Pendidikan'].unique().tolist()
    pendidikan = st.selectbox("Pendidikan", options=pendidikan_options)
    jurusan_options = df_bersih_artifact['Jurusan'].unique().tolist()
    jurusan = st.selectbox("Jurusan", options=jurusan_options)

with col3:
    jenis_kelamin_options = df_bersih_artifact['Jenis_Kelamin'].unique().tolist()
    jenis_kelamin = st.selectbox("Jenis Kelamin", options=jenis_kelamin_options)
    status_bekerja_options = df_bersih_artifact['Status_Bekerja'].unique().tolist()
    status_bekerja = st.selectbox("Status Bekerja", options=status_bekerja_options)

# Tombol Prediksi
if st.button("Prediksi Gaji"):n    predicted_gaji = predict_salary(
        usia, durasi_jam, nilai_ujian, pendidikan, jurusan, jenis_kelamin, status_bekerja
    )

    st.success(f"Prediksi Gaji Awal untuk peserta ini adalah: **{predicted_gaji:.2f} juta Rupiah**")

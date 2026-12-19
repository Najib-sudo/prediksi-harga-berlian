import joblib
import pandas as pd
import streamlit as st

# Konfigurasi halaman (harus menjadi perintah Streamlit pertama)
st.set_page_config(page_title="Prediksi Harga Berlian", page_icon="💎", layout="centered")

# Konstanta aplikasi (nilai rentang dan metrik diambil dari hasil pelatihan di notebook)
MODEL_PATH = "model_berlian_pipeline.pkl"
OPSI_CUT = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
OPSI_COLOR = ["D", "E", "F", "G", "H", "I", "J"]
OPSI_CLARITY = ["IF", "VVS1", "VVS2", "VS1", "VS2", "SI1", "SI2", "I1"]
FITUR = ["carat", "cut", "color", "clarity", "depth", "table"]
RENTANG_LATIH = {'carat': (0.2, 5.01), 'depth': (43.0, 79.0), 'table': (43.0, 95.0)}
HARGA_MIN = 326.0
HARGA_MAX = 18823.0
HARGA_RATA = 3931.14
INFO = {'n_data': 53772, 'n_latih': 43017, 'n_uji': 10755, 'r2': 0.9304, 'mae': 462.65, 'rmse': 1040.03}


@st.cache_resource
def muat_model(path):
    # Memuat pipeline sekali saja dan menyimpannya di cache
    return joblib.load(path)


def segmen_harga(harga):
    # Mengelompokkan harga prediksi ke dalam segmen
    if harga < 1000:
        return "Entry (di bawah 1.000 USD)"
    elif harga < 5000:
        return "Menengah (1.000 - 5.000 USD)"
    elif harga < 10000:
        return "Premium (5.000 - 10.000 USD)"
    return "Mewah (di atas 10.000 USD)"


# Memuat model dengan penanganan error
try:
    model = muat_model(MODEL_PATH)
except FileNotFoundError:
    st.error(
        f"File model '{MODEL_PATH}' tidak ditemukan. "
        "Pastikan file berada satu folder dengan aplikasi."
    )
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

# Tampilan utama
st.title("💎 Prediksi Harga Berlian")
st.write(
    "Masukkan karakteristik berlian untuk memperoleh estimasi harga (USD) "
    "berdasarkan model regresi linear dari dataset Diamonds."
)

# Informasi singkat tentang model
with st.expander("Informasi model"):
    st.write(
        "**Algoritma:** Regresi Linear Berganda (praproses ordinal encoding dan "
        "standardisasi, carat dan harga ditransformasi logaritma).  \n"
        f"**Dataset:** Diamonds (paket ggplot2), {INFO['n_data']:,} data setelah pembersihan "
        f"({INFO['n_latih']:,} data latih dan {INFO['n_uji']:,} data uji)."
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("R²", f"{INFO['r2']:.3f}")
    m2.metric("MAE (USD)", f"{INFO['mae']:,.0f}")
    m3.metric("RMSE (USD)", f"{INFO['rmse']:,.0f}")
    try:
        reg = model.regressor_
        nama = [n.replace("carat", "carat (log)") for n in reg.named_steps["praproses"].get_feature_names_out()]
        koef = reg.named_steps["regresi"].coef_
        pengaruh = pd.DataFrame({"Koefisien terstandar": koef}, index=nama).sort_values("Koefisien terstandar")
        st.caption("Pengaruh tiap atribut terhadap log harga (koefisien terstandar):")
        st.bar_chart(pengaruh)
    except Exception:
        st.caption("Visualisasi pengaruh atribut tidak tersedia.")

# Input pengguna
st.subheader("Karakteristik berlian")
k1, k2 = st.columns(2)
with k1:
    carat = st.number_input("Berat (carat)", 0.0, 6.0, 1.0, step=0.01)
    cut = st.selectbox("Cut (kualitas potongan)", OPSI_CUT, index=3)
    color = st.selectbox("Color (D terbaik - J terburuk)", OPSI_COLOR, index=2)
with k2:
    clarity = st.selectbox("Clarity (IF terbaik - I1 terendah)", OPSI_CLARITY, index=4)
    depth = st.number_input("Depth (%)", 40.0, 80.0, 61.5, step=0.1)
    table = st.number_input("Table (%)", 40.0, 100.0, 57.0, step=0.1)

# Tombol prediksi
if st.button("Prediksi Harga"):
    nilai = {"carat": carat, "cut": cut, "color": color, "clarity": clarity, "depth": depth, "table": table}

    # Validasi input
    if carat <= 0:
        st.error("Berat (carat) harus lebih dari 0.")
    else:
        luar = [
            f for f, (bawah, atas) in RENTANG_LATIH.items()
            if not bawah <= nilai[f] <= atas
        ]
        if luar:
            rentang_txt = "; ".join(
                f"{f}: {RENTANG_LATIH[f][0]:g}-{RENTANG_LATIH[f][1]:g}" for f in RENTANG_LATIH
            )
            st.warning(
                "Nilai " + ", ".join(luar) + " berada di luar rentang data latih "
                f"({rentang_txt}). Prediksi kurang reliable."
            )

        # Inferensi
        try:
            data = pd.DataFrame([nilai], columns=FITUR)
            hasil = float(model.predict(data)[0])
        except Exception as e:
            st.error(f"Prediksi gagal dilakukan: {e}")
        else:
            asli = hasil
            hasil = min(max(hasil, HARGA_MIN), HARGA_MAX)  # Membatasi pada rentang harga data latih
            st.subheader("Hasil Prediksi")
            st.metric("Prediksi harga", f"${hasil:,.0f}")
            st.success(f"Segmen harga: {segmen_harga(hasil)}")
            if hasil != asli:
                st.info(
                    f"Nilai asli prediksi model ${asli:,.0f} berada di luar rentang harga data latih "
                    f"(${HARGA_MIN:,.0f} - ${HARGA_MAX:,.0f}) sehingga ditampilkan pada batas terdekat."
                )

            # Visualisasi
            grafik = pd.DataFrame(
                {"Harga (USD)": [hasil, HARGA_RATA]},
                index=["Prediksi", "Rata-rata data latih"],
            )
            st.bar_chart(grafik)

st.caption(
    "Hasil merupakan estimasi model berdasarkan pola pada data latih, "
    "bukan harga pasar yang pasti."
)

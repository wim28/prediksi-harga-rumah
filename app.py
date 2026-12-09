"""Aplikasi Streamlit: Prediksi Harga Rumah (Ames Housing).
Jalankan:  streamlit run app.py
"""
import streamlit as st
from predictor import (load_artifacts, validate, build_row, price_range,
                       USER_CATEGORICAL, LIMITS)

st.set_page_config(page_title="Prediksi Harga Rumah", page_icon="🏠", layout="wide")


@st.cache_resource
def get_artifacts():
    return load_artifacts(".")


model, defaults, meta = get_artifacts()
choices = defaults["choices"]
nd = defaults["numeric_defaults"]

st.title("🏠 Prediksi Harga Rumah")
st.caption(f"Model: {meta['model_name']} · data Ames Housing (Iowa, AS) · harga dalam USD. "
           f"Pada data uji: R² {meta['metrics_test']['R2']:.3f}, rata-rata meleset ±${meta['metrics_test']['MAE']:,.0f}.")


def num(label, key, step=1, help=None):
    lo, hi = LIMITS[key]
    val = int(min(max(nd.get(key, lo), lo), hi))
    return st.number_input(label, min_value=lo, max_value=hi, value=val, step=step, help=help)


with st.form("form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Kualitas dan lokasi")
        neighborhood = st.selectbox("Lingkungan (Neighborhood)", choices["Neighborhood"],
                                    index=choices["Neighborhood"].index(defaults["categorical_defaults"]["Neighborhood"]))
        zoning = st.selectbox("Zona (MSZoning)", choices["MSZoning"],
                              index=choices["MSZoning"].index(defaults["categorical_defaults"]["MSZoning"]))
        qual = num("Kualitas material dan finishing (1-10)", "OverallQual")
        cond = num("Kondisi keseluruhan (1-10)", "OverallCond")
        kitchen = st.selectbox("Kualitas dapur", choices["KitchenQual"],
                               index=choices["KitchenQual"].index(defaults["categorical_defaults"]["KitchenQual"]),
                               help="Ex=istimewa, Gd=baik, TA=rata-rata, Fa=cukup, Po=buruk")
        exter = st.selectbox("Kualitas eksterior", choices["ExterQual"],
                             index=choices["ExterQual"].index(defaults["categorical_defaults"]["ExterQual"]))
        ac = st.selectbox("AC sentral (CentralAir)", choices["CentralAir"],
                          index=choices["CentralAir"].index(defaults["categorical_defaults"]["CentralAir"]))
    with c2:
        st.subheader("Luas (sq ft)")
        lot = num("Luas tanah", "LotArea", step=100)
        f1 = num("Luas lantai 1", "1stFlrSF", step=10)
        f2 = num("Luas lantai 2 (0 jika tidak ada)", "2ndFlrSF", step=10)
        bsmt = num("Luas basemen (0 jika tidak ada)", "TotalBsmtSF", step=10)
        gcars = num("Kapasitas garasi (mobil)", "GarageCars")
        garea = num("Luas garasi (0 jika tidak ada)", "GarageArea", step=10)
    with c3:
        st.subheader("Umur dan ruangan")
        yb = num("Tahun dibangun", "YearBuilt")
        yr = num("Tahun renovasi (sama dengan tahun bangun jika belum)", "YearRemodAdd")
        ys = num("Tahun dijual", "YrSold")
        full = num("Kamar mandi penuh", "FullBath")
        half = num("Kamar mandi setengah", "HalfBath")
        bfull = num("Kamar mandi penuh di basemen", "BsmtFullBath")
        bhalf = num("Kamar mandi setengah di basemen", "BsmtHalfBath")
        bed = num("Kamar tidur (di atas tanah)", "BedroomAbvGr")
        rooms = num("Total ruangan (di atas tanah)", "TotRmsAbvGrd")
        fire = num("Jumlah perapian", "Fireplaces")
    go = st.form_submit_button("Prediksi harga", type="primary")

if go:
    inp = {"OverallQual": qual, "OverallCond": cond, "LotArea": lot, "1stFlrSF": f1, "2ndFlrSF": f2,
           "TotalBsmtSF": bsmt, "YearBuilt": yb, "YearRemodAdd": yr, "YrSold": ys, "FullBath": full,
           "HalfBath": half, "BsmtFullBath": bfull, "BsmtHalfBath": bhalf, "BedroomAbvGr": bed,
           "TotRmsAbvGrd": rooms, "Fireplaces": fire, "GarageCars": gcars, "GarageArea": garea,
           "Neighborhood": neighborhood, "MSZoning": zoning, "KitchenQual": kitchen,
           "ExterQual": exter, "CentralAir": ac}
    errs = validate(inp)
    if errs:
        for e in errs:
            st.error(e)
    else:
        row = build_row(inp, defaults)
        price = float(model.predict(row)[0])
        lo, hi = price_range(price, meta)
        m1, m2, m3 = st.columns(3)
        m1.metric("Perkiraan harga jual", f"${price:,.0f}")
        m2.metric("Rentang perkiraan (±MAE data uji)", f"${lo:,.0f} - ${hi:,.0f}")
        m3.metric("Total luas bangunan (TotalSF)", f"{int(row['TotalSF'].iloc[0]):,} sq ft")
        st.info("Fitur yang tidak ditanyakan (misalnya atap, pondasi, kolam, dll.) diisi nilai tipikal data latih. "
                "Model hanya berlaku untuk pasar Ames, Iowa pada 2006-2010; hasil ini perkiraan, bukan penilaian resmi.")

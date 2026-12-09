"""Logika prediksi yang dipakai bersama oleh notebook dan aplikasi Streamlit.

Pengguna hanya mengisi sekitar 20 informasi rumah. Sisa fitur (total 83 kolom,
sesuai data latih) diisi dengan nilai tipikal dari data latih (median untuk
numerik, modus untuk kategorikal) lewat defaults.json. Fitur turunan
(TotalSF, HouseAge, RemodAge, TotalBath) dihitung dengan rumus yang sama
seperti pada Bagian 1.6 notebook, sehingga input aplikasi konsisten dengan
input saat training.
"""
import json
import joblib
import pandas as pd

MODEL_PATH = "model_harga_rumah.joblib"
DEFAULTS_PATH = "defaults.json"
META_PATH = "meta.json"

# Kolom yang diisi pengguna (nama = nama kolom pada data latih)
USER_NUMERIC = [
    "OverallQual", "OverallCond", "LotArea", "1stFlrSF", "2ndFlrSF", "TotalBsmtSF",
    "YearBuilt", "YearRemodAdd", "YrSold", "FullBath", "HalfBath",
    "BsmtFullBath", "BsmtHalfBath", "BedroomAbvGr", "TotRmsAbvGrd",
    "Fireplaces", "GarageCars", "GarageArea",
]
USER_CATEGORICAL = ["Neighborhood", "MSZoning", "KitchenQual", "ExterQual", "CentralAir"]

# Batas nilai yang masuk akal (mengikuti rentang data Ames, sedikit dilonggarkan)
LIMITS = {
    "OverallQual": (1, 10), "OverallCond": (1, 10), "LotArea": (1000, 215000),
    "1stFlrSF": (300, 5000), "2ndFlrSF": (0, 3000), "TotalBsmtSF": (0, 6500),
    "YearBuilt": (1870, 2010), "YearRemodAdd": (1950, 2010), "YrSold": (2006, 2010),
    "FullBath": (0, 4), "HalfBath": (0, 3), "BsmtFullBath": (0, 3), "BsmtHalfBath": (0, 2),
    "BedroomAbvGr": (0, 8), "TotRmsAbvGrd": (2, 14), "Fireplaces": (0, 4),
    "GarageCars": (0, 5), "GarageArea": (0, 1500),
}


def load_artifacts(base_dir="."):
    model = joblib.load(f"{base_dir}/{MODEL_PATH}")
    defaults = json.load(open(f"{base_dir}/{DEFAULTS_PATH}"))
    meta = json.load(open(f"{base_dir}/{META_PATH}"))
    return model, defaults, meta


def validate(inp):
    """Kembalikan daftar pesan kesalahan (kosong = input valid)."""
    errs = []
    for k, (lo, hi) in LIMITS.items():
        v = inp.get(k)
        if v is None:
            errs.append(f"{k} wajib diisi.")
        elif not (lo <= v <= hi):
            errs.append(f"{k} harus di antara {lo} dan {hi} (diisi {v}).")
    if errs:
        return errs
    if inp["YearRemodAdd"] < inp["YearBuilt"]:
        errs.append("Tahun renovasi tidak boleh lebih awal dari tahun dibangun.")
    if inp["YrSold"] < inp["YearBuilt"]:
        errs.append("Tahun jual tidak boleh lebih awal dari tahun dibangun.")
    if inp["GarageCars"] == 0 and inp["GarageArea"] > 0:
        errs.append("Garasi 0 mobil tetapi luas garasi lebih dari 0.")
    if inp["GarageCars"] > 0 and inp["GarageArea"] == 0:
        errs.append("Garasi lebih dari 0 mobil tetapi luas garasi 0.")
    if inp["Fireplaces"] < 0:
        errs.append("Jumlah perapian tidak boleh negatif.")
    return errs


def build_row(inp, defaults):
    """Susun satu baris data dengan 83 kolom, urutan dan tipe sama dengan X saat training."""
    row = dict(defaults["numeric_defaults"])
    row.update(defaults["categorical_defaults"])
    row.update({k: inp[k] for k in USER_NUMERIC + USER_CATEGORICAL})

    # Konsistensi antar kolom
    row["GrLivArea"] = inp["1stFlrSF"] + inp["2ndFlrSF"] + row.get("LowQualFinSF", 0)
    row["MSSubClass"] = defaults["categorical_defaults"]["MSSubClass"]

    if inp["GarageCars"] == 0:                      # tanpa garasi
        for c in ["GarageType", "GarageFinish", "GarageQual", "GarageCond"]:
            row[c] = "None"
        row["GarageYrBlt"] = None                   # diimputasi median oleh pipeline
    else:
        row["GarageYrBlt"] = inp["YearBuilt"]

    if inp["TotalBsmtSF"] == 0:                     # tanpa basemen
        for c in ["BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"]:
            row[c] = "None"
        for c in ["BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF"]:
            row[c] = 0
    else:
        # Jaga agar BsmtFinSF1 + BsmtFinSF2 + BsmtUnfSF = TotalBsmtSF dengan proporsi tipikal data latih
        d_total = max(defaults["numeric_defaults"]["TotalBsmtSF"], 1)
        ratio = min(defaults["numeric_defaults"]["BsmtFinSF1"] / d_total, 1.0)
        row["BsmtFinSF1"] = round(inp["TotalBsmtSF"] * ratio)
        row["BsmtFinSF2"] = 0
        row["BsmtUnfSF"] = inp["TotalBsmtSF"] - row["BsmtFinSF1"]

    if inp["Fireplaces"] == 0:
        row["FireplaceQu"] = "None"

    # Fitur turunan: rumus identik dengan Bagian 1.6 notebook
    row["TotalSF"] = row["TotalBsmtSF"] + row["1stFlrSF"] + row["2ndFlrSF"]
    row["HouseAge"] = row["YrSold"] - row["YearBuilt"]
    row["RemodAge"] = row["YrSold"] - row["YearRemodAdd"]
    row["TotalBath"] = (row["FullBath"] + 0.5 * row["HalfBath"]
                        + row["BsmtFullBath"] + 0.5 * row["BsmtHalfBath"])

    df = pd.DataFrame([row])[defaults["features"]]
    for c in defaults["numeric"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df


def predict_price(model, defaults, inp):
    errs = validate(inp)
    if errs:
        raise ValueError(" ".join(errs))
    return float(model.predict(build_row(inp, defaults))[0])


def price_range(price, meta):
    """Rentang perkiraan memakai MAE data uji (kira-kira rata-rata meleset)."""
    mae = meta["metrics_test"]["MAE"]
    return max(price - mae, 0), price + mae

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from supabase import create_client, Client
from sklearn.ensemble import RandomForestClassifier

app = FastAPI()

# ===== 1. KONEKSI SUPABASE =====
# JANGAN LUPA: Ganti dengan kredensial asli dari akun Supabase-mu!
SUPABASE_URL = "https://rbesvcfmbiuvnjfouwkn.supabase.co"
SUPABASE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InJiZXN2Y2ZtYml1dm5qZm91d2tuIiwicm9sZSI6ImFub24iLCJpYXQiOjE3ODIzODUzNDQsImV4cCI6MjA5Nzk2MTM0NH0.ZBcb9YxHfgU2i9RUOVzSne-AFerIOYyr4n_eEdOurEI"
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# ===== 2. STRUKTUR REQUEST DATA =====
# Format data atribut boneka yang akan dikirim oleh aplikasi Web nantinya
class ItemAtribut(BaseModel):
    kategori: str
    ukuran: str
    kondisi: str

# ===== 3. PROSES SIMULASI / TRAINING AI =====
def latih_model_ai():
    """
    Fungsi ini mensimulasikan proses pembelajaran AI (Machine Learning)
    berdasarkan riwayat data barang thrifting yang terjual.
    """
    # Contoh data historis penjualan untuk melatih AI
    data_historis = {
        'kategori': ['Anime', 'Kartun', 'Hewan', 'Anime', 'Kartun', 'Hewan'],
        'ukuran': ['Kecil', 'Jumbo', 'Sedang', 'Gantungan', 'Sedang', 'Jumbo'],
        'kondisi': ['Like New', 'Good', 'Minus', 'Like New', 'Minus', 'Good'],
        'kecepatan_terjual': ['Cepat', 'Normal', 'Lambat', 'Cepat', 'Lambat', 'Normal']
    }
    df = pd.DataFrame(data_historis)
    
    # Mengubah teks (kategori/ukuran/kondisi) menjadi angka agar bisa dibaca algoritma AI
    X = pd.get_dummies(df[['kategori', 'ukuran', 'kondisi']])
    y = df['kecepatan_terjual']
    
    # Menggunakan Algoritma Keren untuk Skripsi: Random Forest Classifier
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X, y)
    
    return model, X.columns

# Latih model secara otomatis saat backend dijalankan
model_ai, daftar_kolom = latih_model_ai()

# ===== 4. ENDPOINT API UNTUK PREDIKSI =====
@app.post("/predict")
def prediksi_penjualan(item: ItemAtribut):
    # Buat dataframe baru dari input user
    input_user = pd.DataFrame([{
        'kategori': item.kategori,
        'ukuran': item.ukuran,
        'kondisi': item.kondisi
    }])
    
    # Samakan format kolom angka (One-Hot Encoding) dengan model latih
    input_encoded = pd.get_dummies(input_user)
    input_encoded = input_encoded.reindex(columns=daftar_kolom, fill_value=0)
    
    # Jalankan prediksi menggunakan model AI
    hasil_prediksi = model_ai.predict(input_encoded)[0]
    
    # Berikan rekomendasi berdasarkan hasil prediksi
    if hasil_prediksi == "Cepat":
        rekomendasi = "Rekomendasi: Naikkan harga jual 10%-20% karena potensi laku tinggi."
    elif hasil_prediksi == "Lambat":
        rekomendasi = "Rekomendasi: Berikan diskon atau bundel promo agar perputaran stok lancar."
    else:
        rekomendasi = "Rekomendasi: Gunakan harga pasar standar."

    return {
        "status_kecepatan": hasil_prediksi,
        "strategi_manajemen": rekomendasi
    }

# ===== 5. CEK KONEKSI DATABASE =====
@app.get("/items")
def ambil_data_stok():
    # Mengambil data dari tabel 'products' di Supabase
    respon = supabase.table("products").select("*").execute()
    return {"data_stok": respon.data}
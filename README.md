# Pendahuluan
Proyek ini berfokus pada tahapan kritis dalam data preprocessing (prapemrosesan data), yaitu membersihkan data dan mempersiapkannya untuk analisis atau pemodelan machine learning. Data penjualan seringkali mengandung nilai-nilai ekstrem (outlier) yang dapat mendistorsi hasil analisis, serta membutuhkan penskalaan fitur (feature scaling) agar model dapat belajar secara efisien.

# Tujuan Proyek
Tujuan utama dari proyek ini adalah menghasilkan dataset penjualan yang bersih, seragam, dan siap dikonsumsi oleh model prediktif, melalui tiga tahap utama:

Pembersihan Outlier: Menghilangkan atau memitigasi nilai-nilai ekstrem (outlier) pada kolom target (SALES) menggunakan metode Interquartile Range (IQR) Trimming untuk meningkatkan akurasi statistik dan kualitas data.

Normalisasi: Menyesuaikan skala nilai SALES yang sudah bersih ke dalam rentang [0,1] menggunakan MinMaxScaler, memastikan bahwa fitur ini tidak mendominasi proses pelatihan model hanya karena memiliki rentang nilai yang lebih besar.

Penyimpanan Data: Menyimpan hasil akhir ke dalam file CSV baru (sales_data_sample_iqr_normalized.csv) untuk digunakan pada tahap data modeling berikutnya.

# Langkah-Langkah Pemrosesan Data (Step-by-Step)
Proses ini dilakukan pada kolom target SALES dalam dataset sales_data_sample.csv (atau Sales.csv sebagai fallback).

Langkah 1: Pemuatan Data dan Pengaturan Encoding

Memuat file CSV ke dalam DataFrame Pandas. Parameter encoding='latin1' digunakan untuk mengatasi masalah umum UnicodeDecodeError.


import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Pemuatan data dengan encoding yang sesuai
try:
    df = pd.read_csv("sales_data_sample.csv", encoding='latin1')
except FileNotFoundError:
    df = pd.read_csv("Sales.csv", encoding='latin1')
Langkah 2: Pembersihan Outlier dengan IQR (Trimming)

Metode IQR digunakan untuk menentukan batas yang wajar, di mana nilai di luar batas tersebut akan dianggap sebagai outlier dan dihapus (trimming).

Hitung Kuartil dan IQR: Tentukan Kuartil 1 (Q1) dan Kuartil 3 (Q3), lalu hitung IQR (Q3−Q1).

Tentukan Batas: Hitung batas atas dan bawah menggunakan formula Tukey (Q1−1.5×IQR dan Q3+1.5×IQR).

Filtrasi Data: Buat DataFrame baru (df_bersih_iqr) yang hanya berisi baris-baris yang nilainya berada di dalam batas yang ditentukan.

# Hitung IQR dan Batas
Q1 = df['SALES'].quantile(0.25)
Q3 = df['SALES'].quantile(0.75)
IQR = Q3 - Q1
batas_bawah = Q1 - 1.5 * IQR
batas_atas = Q3 + 1.5 * IQR

# Trimming
mask_inlier = (df['SALES'] >= batas_bawah) & (df['SALES'] <= batas_atas)
df_bersih_iqr = df[mask_inlier].copy()
Langkah 3: Normalisasi Data dengan MinMaxScaler

Setelah data bersih, nilainya diskalakan ke rentang [0,1]. Ini penting agar data dengan rentang nilai besar (SALES) tidak memiliki bobot yang tidak proporsional saat pemodelan.

Inisialisasi Scaler: Buat objek MinMaxScaler.

Transformasi Data: Terapkan fit_transform pada kolom SALES yang sudah bersih.

Hasil: Simpan hasil penskalaan ke kolom baru, SALES_Normalized.


# Normalisasi
scaler = MinMaxScaler()
data_sales = df_bersih_iqr[['SALES']]

df_bersih_iqr['SALES_Normalized'] = scaler.fit_transform(data_sales)
Langkah 4: Penyimpanan Hasil Akhir

DataFrame akhir yang berisi data yang sudah dibersihkan dari outlier dan telah memiliki kolom yang dinormalisasi akan disimpan sebagai file CSV.


# Penyimpanan
output_filename = "sales_data_sample_iqr_normalized.csv"
df_bersih_iqr.to_csv(output_filename, index=False)
print(f"Data akhir berhasil disimpan ke: {output_filename}")

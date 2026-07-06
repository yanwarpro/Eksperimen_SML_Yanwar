import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

def clean_and_preprocess_data(file_path, target_column):
    """
    Fungsi otomatis untuk memuat, membersihkan, dan memproses dataset 
    sehingga siap digunakan untuk pelatihan model SML.
    
    Parameters:
    - file_path (str): Jalur lokasi file dataset mentah (.csv)
    - target_column (str): Nama kolom yang menjadi target/label
    
    Returns:
    - X_train_scaled, X_test_scaled, y_train, y_test: Data fitur dan target yang siap dilatih
    """
    # 1. Memuat Dataset
    print(f"[INFO] Memuat dataset dari {file_path}...")
    df = pd.read_csv(file_path)
    print(f"[INFO] Dataset dimuat: {df.shape[0]} baris, {df.shape[1]} kolom")
    
    # 2. Menghapus Data Duplikat
    duplicate_count = df.duplicated().sum()
    if duplicate_count > 0:
        print(f"[INFO] Menghapus {duplicate_count} data duplikat.")
        df = df.drop_duplicates()
    else:
        print("[INFO] Tidak ada data duplikat.")
        
    # 3. Menangani Missing Values (Imputasi dengan Median untuk numerik, Modus untuk kategorikal)
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    if target_column in numeric_cols:
        numeric_cols.remove(target_column)

    for col in numeric_cols:
        missing = df[col].isnull().sum()
        if missing > 0:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"[INFO] Kolom '{col}': {missing} missing values diisi dengan median ({median_val}).")

    categorical_cols = df.select_dtypes(include='object').columns.tolist()
    for col in categorical_cols:
        missing = df[col].isnull().sum()
        if missing > 0:
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            print(f"[INFO] Kolom '{col}': {missing} missing values diisi dengan modus ('{mode_val}').")
            
    # 4. Encoding Data Kategorikal (Label Encoding untuk fitur teks/objek)
    categorical_cols = df.select_dtypes(include='object').columns.tolist()
    if len(categorical_cols) > 0:
        print(f"[INFO] Mengubah kolom kategorikal: {categorical_cols}")
        le = LabelEncoder()
        for col in categorical_cols:
            if col != target_column:
                df[col] = le.fit_transform(df[col].astype(str))  # type: ignore

    # 5. Memisahkan Fitur (X) dan Target (y)
    if target_column not in df.columns:
        raise ValueError(f"Kolom target '{target_column}' tidak ditemukan dalam dataset!")
        
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    # Jika target berupa string/kategori, encode targetnya juga
    if y.dtype == 'object':
        le_target = LabelEncoder()
        y = le_target.fit_transform(y)
        print(f"[INFO] Target column '{target_column}' telah di-encode.")

    print(f"[INFO] Fitur: {X.columns.tolist()}")
    print(f"[INFO] Distribusi target:\n{pd.Series(y).value_counts().to_dict()}")

    # 6. Split Dataset (80% Training, 20% Testing)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"[INFO] Ukuran training set: {X_train.shape}, testing set: {X_test.shape}")
    
    # 7. Standarisasi Fitur (Standard Scaling)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("[SUCCESS] Proses preprocessing otomatis selesai!")
    return X_train_scaled, X_test_scaled, y_train, y_test


# Contoh pengujian fungsi secara lokal:
if __name__ == "__main__":
    import os
    dataset_path = os.path.join(os.path.dirname(__file__), '..', 'nama_dataset.csv')
    try:
        X_train, X_test, y_train, y_test = clean_and_preprocess_data(dataset_path, 'target_column')
        print(f"\nDimensi X_train setelah diproses: {X_train.shape}")
        print(f"Dimensi X_test setelah diproses: {X_test.shape}")
    except Exception as e:
        print(f"[ERROR] Gagal menjalankan otomatisasi: {e}")
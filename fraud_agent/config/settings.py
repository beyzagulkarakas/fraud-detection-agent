"""
config/settings.py
──────────────────
Tüm sabitler, dosya yolları ve eşik değerleri buradadır.
Başka bir dosyadan değer değiştirmek istersen buraya gelirsin.
"""

import os

# ── Proje kökü ────────────────────────────────────────────────────────────────
# Bu dosya fraud_agent/config/ altında, proje kökü bir üst klasör.
_HERE    = os.path.dirname(os.path.abspath(__file__))
ROOT     = os.path.dirname(_HERE)                        # fraud_agent/
TEZ_ROOT = os.path.dirname(ROOT)                         # Bitirme/

# ── Veri ve model yolları ─────────────────────────────────────────────────────
MODELS_DIR  = os.path.join(TEZ_ROOT, "TEZ", "03_Modeller")
RESULTS_DIR = os.path.join(TEZ_ROOT, "TEZ", "04_Sonuclar")
DATA_DIR    = os.path.join(ROOT, "ieee-fraud-detection")  # ham CSV'ler burada

MODEL_PATH  = os.path.join(MODELS_DIR, "lgb_optuna_v2_model.pkl")

# Ham veri dosyaları (velocity checker için eğitim seti lazım)
TRAIN_CSV = os.path.join(DATA_DIR, "train_transaction.csv")
TEST_CSV  = os.path.join(DATA_DIR, "test_transaction.csv")

# Önceden hesaplanmış test özellikleri (feature engineering çıktısı)
# Agent bu dosyayı kullanarak TransactionID'ye göre satır bulur.
PRECOMPUTED_FEATURES_PATH = os.path.join(
    RESULTS_DIR, "test_features_precomputed.csv"
)

# ── Karar eşikleri ────────────────────────────────────────────────────────────
SCORE_LOW  = 0.01   # Bu değerin altı → otomatik ONAYLA
SCORE_HIGH = 0.80   # Bu değerin üstü → otomatik BAYRAKLA
# Arasındaki bölge → ayrıntılı analiz → ONAYLA / İNCELE / BAYRAKLA

# ── SHAP ayarları ─────────────────────────────────────────────────────────────
TOP_SHAP_N = 5      # Karar gerekçesinde gösterilecek özellik sayısı

# ── Velocity (hız) ayarları ───────────────────────────────────────────────────
VELOCITY_WINDOW_SECONDS = 3600   # 1 saatlik pencere (TransactionDT cinsinden)
VELOCITY_HIGH_THRESHOLD = 3      # 1 saatte 3+ işlem → yüksek hız uyarısı

# ── Risk kuralları ────────────────────────────────────────────────────────────
HIGH_AMOUNT_THRESHOLD = 1000.0   # Dolar cinsinden yüksek tutar sınırı
NIGHT_HOURS = list(range(0, 5))  # 00:00–04:59 → gece saati

# ── Model özellikleri (135 adet, sıralı) ─────────────────────────────────────
# Modele veri göndermeden önce DataFrame'in bu sütun sırasına sahip
# olduğundan emin olmak için kullanılır.
FEATURE_COLUMNS = [
    "card1", "card1_target_enc", "addr1", "D4_norm", "card2",
    "uid_std_amt", "uid_mean_amt", "D15_norm", "D10_norm", "uid_max_amt",
    "amt_zscore", "amt_ratio", "id_02", "tx_day", "D1n", "uid_hour_mean",
    "uid_amt_mean", "dist1", "D11_norm", "tx_hour", "uid_amt_std", "id_19",
    "amt_dollars", "TransactionAmt", "id_20", "log_amt", "uid_count",
    "amt_cents", "D5", "P_emaildomain_target_enc", "D3", "D2", "DeviceInfo",
    "P_emaildomain", "id_05", "D15", "D4", "card5", "uid_M4_mean", "id_31",
    "C13", "id_06", "uid_tx_count", "day_of_week", "uid_M3_mean", "D10",
    "id_13", "id_01", "uid_M2_mean", "D11", "C1", "uid_M9_mean", "C2",
    "uid_fraud_mean", "uid_M6_mean", "uid_target_enc", "R_emaildomain",
    "uid_M5_mean", "C14", "R_emaildomain_target_enc", "uid_M8_mean", "C6",
    "C11", "uid_M7_mean", "D1", "uid_M1_mean", "C9", "V45", "id_11", "V87",
    "V233", "C5", "C10", "C8", "V257", "V5", "V44", "V86", "C4",
    "card4_target_enc", "V74", "C12", "V244", "V242", "V246", "M4", "card4",
    "V52", "M5", "V40", "C7", "card3", "V79", "id_17", "ProductCD", "V125",
    "DeviceType", "M6", "ProductCD_target_enc", "V3", "V11", "V123", "id_15",
    "uid_nunique_card2", "V303", "V93", "V51", "card6", "V34", "V18",
    "id_16", "V10", "addr2", "id_12", "M9", "V33", "id_29", "id_38", "M8",
    "card6_target_enc", "V17", "id_37", "M3", "M2", "V304", "is_night",
    "M7", "id_28", "V9", "id_36", "V302", "V94", "id_35", "C3", "M1",
]

"""
pipeline/feature_engineer.py
─────────────────────────────
Agent'ın Algı Katmanı (Perception Layer).

Görev:
  Kullanıcıdan (veya demo script'inden) gelen TransactionID'yi alır,
  önceden hesaplanmış test özelliklerinden ilgili satırı bulur ve
  modele verilmeye hazır bir feature vektörü (pandas Series) döndürür.

Neden önceden hesaplanmış?
  Eğitim pipeline'ında uid_fraud_mean, uid_target_enc, amt_zscore gibi
  özellikler tüm eğitim seti istatistiklerine dayanır. Tek bir işlem
  geldiğinde bu istatistikleri yeniden üretmek mümkün değildir.
  Gerçek zamanlı bir sistemde bu istatistikler bir veritabanında tutulurdu;
  bu demo için önceden hesaplanmış Parquet dosyası aynı rolü üstlenir.
"""

import pandas as pd
import numpy as np
import os
import sys

# Proje kökünü Python yoluna ekle (diğer modüllere erişim için)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import PRECOMPUTED_FEATURES_PATH, FEATURE_COLUMNS


class FeatureEngineer:
    """
    TransactionID → feature vektörü dönüşümünü yönetir.

    Sorumluluk (Single Responsibility):
      Sadece veri yükleme ve satır seçme işini yapar.
      Skorlama, açıklama veya karar verme bu sınıfın işi değil.
    """

    def __init__(self, features_path: str = PRECOMPUTED_FEATURES_PATH):
        self.features_path = features_path
        self._data: pd.DataFrame | None = None

    def load(self) -> None:
        """
        Önceden hesaplanmış test özelliklerini belleğe yükler.
        Dosya yoksa açıklayıcı hata mesajı verir.
        """
        if not os.path.exists(self.features_path):
            raise FileNotFoundError(
                f"Özellik dosyası bulunamadı: {self.features_path}\n"
                "Lütfen önce 'Export_Pipeline_Artifacts.ipynb' notebook'unu çalıştırın."
            )
        ext = os.path.splitext(self.features_path)[1].lower()
        if ext == ".csv":
            self._data = pd.read_csv(self.features_path)
        elif ext == ".parquet":
            self._data = pd.read_parquet(self.features_path)
        else:
            raise ValueError(f"Desteklenmeyen dosya formatı: {ext}")

        print(f"[FeatureEngineer] {len(self._data):,} işlem yüklendi.")

    @property
    def is_loaded(self) -> bool:
        return self._data is not None

    def get_features(self, transaction_id: int) -> pd.Series:
        """
        Verilen TransactionID için 135 özelliği döndürür.

        Parameters
        ----------
        transaction_id : int
            Test setindeki TransactionID.

        Returns
        -------
        pd.Series
            Model için hazır feature vektörü (index = özellik adları).

        Raises
        ------
        ValueError
            TransactionID test setinde yoksa.
        """
        if not self.is_loaded:
            self.load()

        if "TransactionID" in self._data.columns:
            row = self._data[self._data["TransactionID"] == transaction_id]
        else:
            # TransactionID index olarak saklanmışsa
            if transaction_id not in self._data.index:
                raise ValueError(
                    f"TransactionID {transaction_id} test setinde bulunamadı."
                )
            row = self._data.loc[[transaction_id]]

        if row.empty:
            raise ValueError(
                f"TransactionID {transaction_id} test setinde bulunamadı."
            )

        # Sadece model özelliklerini al, sütun sırasını garantile
        available = [c for c in FEATURE_COLUMNS if c in row.columns]
        missing   = [c for c in FEATURE_COLUMNS if c not in row.columns]
        if missing:
            print(f"[FeatureEngineer] UYARI: {len(missing)} özellik eksik, NaN ile dolduruldu.")

        feature_vec = row[available].iloc[0]

        # Eksik özellikler için NaN ekle
        for col in missing:
            feature_vec[col] = np.nan

        return feature_vec[FEATURE_COLUMNS]

    def get_raw_info(self, transaction_id: int) -> dict:
        """
        TransactionID'nin ham bilgilerini döndürür (hız kontrolü ve
        kural motoru için: tutar, saat, kart).
        """
        if not self.is_loaded:
            self.load()

        if "TransactionID" in self._data.columns:
            row = self._data[self._data["TransactionID"] == transaction_id]
        else:
            row = self._data.loc[[transaction_id]]

        if row.empty:
            return {}

        r = row.iloc[0]
        return {
            "TransactionID":  transaction_id,
            "TransactionAmt": float(r.get("TransactionAmt", np.nan)),
            "tx_hour":        int(r.get("tx_hour", -1)),
            "tx_day":         int(r.get("tx_day", -1)),
            "card1":          r.get("card1", None),
            "addr1":          r.get("addr1", None),
            "D1n":            r.get("D1n", None),
            "uid_tx_count":   r.get("uid_tx_count", np.nan),
            "is_night":       int(r.get("is_night", 0)),
        }

    def sample_transaction_ids(self, n: int = 10, seed: int = 42) -> list:
        """Demo ve test için rastgele n TransactionID döndürür."""
        if not self.is_loaded:
            self.load()
        col = "TransactionID" if "TransactionID" in self._data.columns else None
        if col:
            return self._data[col].sample(n=n, random_state=seed).tolist()
        return self._data.sample(n=n, random_state=seed).index.tolist()

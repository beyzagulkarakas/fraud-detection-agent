"""
tools/velocity_checker.py
──────────────────────────
Kart hız (velocity) kontrolü yapar.

UID tanımı: card1 + addr1 + D1n  (eğitim pipeline'ındakiyle aynı)
Mantık: Aynı UID'ye ait işlemler arasında VELOCITY_WINDOW_SECONDS içinde
        kaç işlem olduğuna bakılır. Eğitim seti "geçmiş veritabanı" olarak
        kullanılır.

Beklenen input_data anahtarları:
    raw_info : dict — FeatureEngineer.get_raw_info() çıktısı

Döndürülen ToolResult.data:
    uid            : str   — kart UID'si
    recent_count   : int   — zaman penceresi içindeki işlem sayısı
    velocity_flag  : bool  — eşiği aşıyor mu?
    window_seconds : int   — kullanılan pencere
"""

import pandas as pd
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import (
    PRECOMPUTED_FEATURES_PATH,
    VELOCITY_WINDOW_SECONDS,
    VELOCITY_HIGH_THRESHOLD,
    FEATURE_COLUMNS,
)
from tools.base_tool import BaseTool, ToolResult


class VelocityCheckerTool(BaseTool):
    """
    UID bazında işlem hızı kontrolü.

    Sorumluluk (Single Responsibility):
      Sadece aynı UID'nin kısa süredeki işlem yoğunluğunu ölçer.
      Karar vermez, modeli çağırmaz.

    Mimari not:
      Gerçek bir sistemde bu araç bir zaman serisi veritabanına bağlanır
      (Redis, ClickHouse vb.). Bu demoda test setindeki TransactionDT
      değerleri pencere hesabı için kullanılır.
    """

    def __init__(
        self,
        features_path: str   = PRECOMPUTED_FEATURES_PATH,
        window_sec:    int   = VELOCITY_WINDOW_SECONDS,
        threshold:     int   = VELOCITY_HIGH_THRESHOLD,
    ):
        self.features_path = features_path
        self.window_sec    = window_sec
        self.threshold     = threshold
        self._data: pd.DataFrame | None = None

    def _load(self) -> None:
        """Test setini yükle (ilk kullanımda)."""
        if self._data is not None:
            return
        if not os.path.exists(self.features_path):
            raise FileNotFoundError(
                f"Özellik dosyası bulunamadı: {self.features_path}"
            )
        ext = os.path.splitext(self.features_path)[1].lower()
        if ext == ".parquet":
            df = pd.read_parquet(self.features_path)
        else:
            df = pd.read_csv(self.features_path)

        # UID oluştur (eğitim pipeline'ıyla aynı formül)
        card1 = df["card1"].astype(str)
        addr1 = df["addr1"].fillna(-1).astype(int).astype(str)
        d1n   = df["D1n"].fillna(-999).astype(int).astype(str)
        df["_uid"] = card1 + "_" + addr1 + "_" + d1n

        # tx_day * 86400 + tx_hour * 3600 ≈ TransactionDT (saniye cinsinden)
        # Daha doğrusu: tx_day = TransactionDT // 86400, tx_hour = (TransactionDT % 86400) // 3600
        df["_approx_dt"] = df["tx_day"] * 86400 + df["tx_hour"] * 3600

        self._data = df[["TransactionID", "_uid", "_approx_dt"]].copy()
        print(f"[VelocityCheckerTool] {len(self._data):,} işlem yüklendi.")

    def run(self, input_data: dict) -> ToolResult:
        """
        Parameters
        ----------
        input_data : dict
            "raw_info" anahtarı altında FeatureEngineer.get_raw_info() çıktısı.

        Returns
        -------
        ToolResult
            data = {
                "uid"           : str,
                "recent_count"  : int,
                "velocity_flag" : bool,
                "window_seconds": int,
            }
        """
        self._load()

        raw: dict = input_data.get("raw_info", {})

        import math

        def _safe_int(val, default):
            """NaN veya None içeren float değerlerini güvenle int'e çevirir."""
            if val is None:
                return default
            try:
                f = float(val)
                return default if math.isnan(f) else int(f)
            except (TypeError, ValueError):
                return default

        card1 = str(raw.get("card1", "nan"))
        addr1 = str(_safe_int(raw.get("addr1"), -1))
        d1n   = str(_safe_int(raw.get("D1n"),   -999))
        uid   = f"{card1}_{addr1}_{d1n}"

        # Mevcut işlemin yaklaşık TransactionDT'si
        tx_day  = int(raw.get("tx_day",  0))
        tx_hour = int(raw.get("tx_hour", 0))
        current_dt = tx_day * 86400 + tx_hour * 3600

        # Aynı UID, zaman penceresi içindeki işlemler
        uid_rows = self._data[self._data["_uid"] == uid]
        window_rows = uid_rows[
            (uid_rows["_approx_dt"] >= current_dt - self.window_sec) &
            (uid_rows["_approx_dt"] <  current_dt)
        ]
        recent_count = len(window_rows)

        return ToolResult(
            tool_name=self.name,
            success=True,
            data={
                "uid":            uid,
                "recent_count":   recent_count,
                "velocity_flag":  recent_count >= self.threshold,
                "window_seconds": self.window_sec,
            },
        )

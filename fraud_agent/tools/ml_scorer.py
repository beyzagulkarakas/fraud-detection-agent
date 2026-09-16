"""
tools/ml_scorer.py
──────────────────
LightGBM Optuna V2 modelini çalıştıran tool.

Beklenen input_data anahtarları:
    features : pd.Series — 135 özellikten oluşan vektör

Döndürülen ToolResult.data:
    score      : float  — dolandırıcılık olasılığı [0, 1]
    risk_band  : str    — "DÜŞÜK" / "ORTA" / "YÜKSEK"
    model_name : str    — kullanılan model adı
"""

import joblib
import numpy as np
import pandas as pd
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import MODEL_PATH, FEATURE_COLUMNS, SCORE_LOW, SCORE_HIGH
from tools.base_tool import BaseTool, ToolResult


class MLScorerTool(BaseTool):
    """
    LightGBM modelini yükler ve bir işlem için olasılık skoru hesaplar.

    Sorumluluk (Single Responsibility):
      Sadece tahmin üretir. Karar vermez, açıklamaz, kural kontrol etmez.

    Dependency Inversion:
      model_path constructor'a inject edilebilir; varsayılan settings'ten gelir.
      Test sırasında mock model yolu verilebilir.
    """

    def __init__(self, model_path: str = MODEL_PATH):
        self.model_path = model_path
        self._model = None

    def _load_model(self) -> None:
        """Modeli ilk kullanımda yükler (lazy loading)."""
        if self._model is not None:
            return
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Model dosyası bulunamadı: {self.model_path}"
            )
        self._model = joblib.load(self.model_path)
        print(f"[MLScorerTool] Model yüklendi: {os.path.basename(self.model_path)}")

    def run(self, input_data: dict) -> ToolResult:
        """
        Parameters
        ----------
        input_data : dict
            "features" anahtarı altında pd.Series beklenir.

        Returns
        -------
        ToolResult
            data = {"score": float, "risk_band": str, "model_name": str}
        """
        self._load_model()

        features: pd.Series = input_data["features"]

        # DataFrame'e çevir, sütun sırasını garantile
        X = pd.DataFrame([features], columns=features.index)[FEATURE_COLUMNS]

        # ── id_36 dağılım kayması düzeltmesi ──────────────────────────────────
        # Eğitim döneminde id_36=2 nadir ve fraud ile güçlü ilişkiliydi.
        # Test döneminde bu değer tüm işlemlerin %80'ine yayıldı → artık
        # fraud ayırt edici değil. NaN yaparak modelin bu sinyali yok saymasını
        # ve kalan 134 özelliğe dayanmasını sağlıyoruz (drift correction).
        if "id_36" in X.columns:
            X = X.copy()
            X.loc[X["id_36"] == 2, "id_36"] = np.nan

        # LightGBM predict_proba — sınıf 1 (fraud) olasılığı
        # sklearn API (LGBMClassifier) → predict_proba döndürür
        if hasattr(self._model, "predict_proba"):
            score = float(self._model.predict_proba(X)[0, 1])
        else:
            # Native LightGBM Booster API
            best_iter = getattr(self._model, "best_iteration", -1)
            if isinstance(best_iter, int) and best_iter > 0:
                score = float(self._model.predict(X, num_iteration=best_iter)[0])
            else:
                score = float(self._model.predict(X)[0])

        # Risk bandı: SOLID O ilkesi — eşikler settings'te, buraya dokunmak gerekmez
        if score < SCORE_LOW:
            risk_band = "DÜŞÜK"
        elif score >= SCORE_HIGH:
            risk_band = "YÜKSEK"
        else:
            risk_band = "ORTA"

        return ToolResult(
            tool_name=self.name,
            success=True,
            data={
                "score":      round(score, 6),
                "risk_band":  risk_band,
                "model_name": "LightGBM Optuna V2",
            },
        )

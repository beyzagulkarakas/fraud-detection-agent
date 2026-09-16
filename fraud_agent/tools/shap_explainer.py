"""
tools/shap_explainer.py
────────────────────────
SHAP TreeExplainer ile tahmin gerekçesini üretir.

Beklenen input_data anahtarları:
    features : pd.Series — 135 özellikli vektör
    score    : float     — MLScorerTool'dan gelen skor (log için)

Döndürülen ToolResult.data:
    top_features : list[dict]
        Her eleman: {"feature": str, "shap_value": float, "direction": str}
        direction → "fraud_yönünde" veya "meşru_yönünde"
    base_value   : float — SHAP baz değeri (ortalama model çıktısı)
    shap_sum     : float — tüm SHAP değerlerinin toplamı
"""

import numpy as np
import pandas as pd
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import MODEL_PATH, FEATURE_COLUMNS, TOP_SHAP_N
from tools.base_tool import BaseTool, ToolResult


class SHAPExplainerTool(BaseTool):
    """
    LightGBM modeli için SHAP değerlerini hesaplar.

    Sorumluluk (Single Responsibility):
      Sadece açıklama üretir. Kararı etkileyen tek durum:
      Karar Verici bu çıktıyı yorumlamak için kullanır, bu sınıf vermez.

    Dependency Inversion:
      model_path ve top_n constructor'a inject edilebilir.
    """

    def __init__(self, model_path: str = MODEL_PATH, top_n: int = TOP_SHAP_N):
        self.model_path = model_path
        self.top_n      = top_n
        self._explainer = None
        self._model     = None

    def _load(self) -> None:
        """Model ve SHAP explainer'ı ilk kullanımda yükler."""
        if self._explainer is not None:
            return
        try:
            import shap
        except ImportError:
            raise ImportError("shap paketi kurulu değil: pip install shap")

        import joblib
        self._model = joblib.load(self.model_path)

        self._explainer = shap.TreeExplainer(self._model)
        print("[SHAPExplainerTool] SHAP explainer hazır.")

    def run(self, input_data: dict) -> ToolResult:
        """
        Parameters
        ----------
        input_data : dict
            "features" (pd.Series) beklenir.

        Returns
        -------
        ToolResult
            data = {
                "top_features": [{"feature", "shap_value", "direction"}, ...],
                "base_value"  : float,
                "shap_sum"    : float,
            }
        """
        self._load()

        features: pd.Series = input_data["features"]
        X = pd.DataFrame([features], columns=features.index)[FEATURE_COLUMNS]

        # id_36 drift correction — MLScorerTool ile tutarlılık için
        # Scorer'la aynı dönüşüm uygulanmazsa SHAP açıklamaları skorla çelişir
        if "id_36" in X.columns:
            X = X.copy()
            X.loc[X["id_36"] == 2, "id_36"] = np.nan

        # SHAP değerlerini hesapla
        shap_values = self._explainer.shap_values(X)

        # LightGBM ikili sınıflandırma: çıktı tek boyutlu array
        if isinstance(shap_values, list):
            sv = shap_values[1][0]   # fraud sınıfı
        else:
            sv = shap_values[0]

        base_value = float(self._explainer.expected_value
                           if not isinstance(self._explainer.expected_value, list)
                           else self._explainer.expected_value[1])

        # En yüksek mutlak etkili özellikleri sırala
        abs_sv      = np.abs(sv)
        top_indices = np.argsort(abs_sv)[::-1][: self.top_n]

        top_features = []
        for idx in top_indices:
            val = float(sv[idx])
            top_features.append({
                "feature":    FEATURE_COLUMNS[idx],
                "shap_value": round(val, 5),
                "direction":  "fraud_yönünde" if val > 0 else "meşru_yönünde",
            })

        return ToolResult(
            tool_name=self.name,
            success=True,
            data={
                "top_features": top_features,
                "base_value":   round(base_value, 5),
                "shap_sum":     round(float(sv.sum()), 5),
            },
        )

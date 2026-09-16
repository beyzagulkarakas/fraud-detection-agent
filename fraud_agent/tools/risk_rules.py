"""
tools/risk_rules.py
────────────────────
Kural tabanlı risk kontrolleri.

Beklenen input_data anahtarları:
    raw_info : dict — FeatureEngineer.get_raw_info() çıktısı

Döndürülen ToolResult.data:
    flags       : list[str] — tetiklenen kural açıklamaları
    flag_count  : int       — kaç kural tetiklendi
    severity    : str       — "DÜŞÜK" / "ORTA" / "YÜKSEK"

Yeni kural eklemek için:
    _RULES listesine bir tuple ekle: (açıklama, lambda raw_info: bool)
    Başka hiçbir dosyaya dokunmak gerekmez. (Open/Closed ilkesi)
"""

import os
import sys
import math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import HIGH_AMOUNT_THRESHOLD, NIGHT_HOURS
from tools.base_tool import BaseTool, ToolResult


# ── Kural kataloğu ────────────────────────────────────────────────────────────
# Her kural: (açıklama metni, koşul fonksiyonu)
# Koşul fonksiyonu raw_info dict'i alır, True → kural tetiklendi
_RULES: list[tuple[str, callable]] = [

    (
        f"Yüksek işlem tutarı (>${HIGH_AMOUNT_THRESHOLD:.0f})",
        lambda r: (
            not math.isnan(r.get("TransactionAmt", float("nan")))
            and r.get("TransactionAmt", 0) > HIGH_AMOUNT_THRESHOLD
        ),
    ),

    (
        "Gece saati işlemi (00:00–04:59)",
        lambda r: int(r.get("tx_hour", -1)) in NIGHT_HOURS,
    ),

    (
        "Yeni kart / hesap (D1n = 0, hesap ilk gün açıldı)",
        lambda r: (
            r.get("D1n") is not None
            and not math.isnan(float(r.get("D1n", float("nan"))))
            and float(r.get("D1n", 1)) == 0
        ),
    ),

]
# ── Kural kataloğu sonu ───────────────────────────────────────────────────────


class RiskRulesTool(BaseTool):
    """
    Kural tabanlı risk kontrolleri uygular.

    Sorumluluk (Single Responsibility):
      Sadece kural listesini işler. ML modeli veya SHAP'a bağımlı değil.

    Open/Closed:
      Yeni kural eklemek = _RULES listesine satır eklemek.
      Bu sınıfa veya başka dosyalara dokunmaya gerek yok.
    """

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
                "flags"     : list[str],
                "flag_count": int,
                "severity"  : str,
            }
        """
        raw: dict = input_data.get("raw_info", {})

        triggered = []
        for description, condition in _RULES:
            try:
                if condition(raw):
                    triggered.append(description)
            except Exception:
                # Tek bir kuralın hatası diğerlerini durdurmasın
                pass

        n = len(triggered)
        if n == 0:
            severity = "DÜŞÜK"
        elif n == 1:
            severity = "ORTA"
        else:
            severity = "YÜKSEK"

        return ToolResult(
            tool_name=self.name,
            success=True,
            data={
                "flags":      triggered,
                "flag_count": n,
                "severity":   severity,
            },
        )

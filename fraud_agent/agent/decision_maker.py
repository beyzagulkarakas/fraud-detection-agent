"""
agent/decision_maker.py
────────────────────────
Karar Verici (Decision Maker) bileşeni.

Tüm tool çıktılarını (ML skoru + SHAP + hız + kural) alır,
birleştirir ve nihai kararı + insan okunabilir gerekçeyi üretir.

Kararlar:
  ONAYLA  — düşük risk, kural ihlali yok
  İNCELE  — belirsiz bölge, insan analistine yönlendir
  BAYRAKLA — yüksek risk veya kritik kural ihlali

Bu sınıf hiçbir tool'u doğrudan çağırmaz (Dependency Inversion).
Tool sonuçları dışarıdan dict olarak inject edilir.
"""

from __future__ import annotations
import os
import sys
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import SCORE_LOW, SCORE_HIGH


# ── Karar çıktı yapısı ────────────────────────────────────────────────────────
@dataclass
class AgentDecision:
    """
    FraudDetectionAgent'ın bir işlem için ürettiği tam karar kaydı.
    """
    transaction_id:  int
    decision:        str          # "ONAYLA" | "İNCELE" | "BAYRAKLA"
    risk_level:      str          # "DÜŞÜK" | "ORTA" | "YÜKSEK"
    ml_score:        float
    top_features:    list[dict]   # SHAP top-N
    velocity_info:   dict
    rule_flags:      list[str]
    reasoning:       str          # İnsan okunabilir gerekçe
    steps:           list[str] = field(default_factory=list)   # Ajan adımları

    def summary(self) -> str:
        """Terminale veya notebook'a yazdırılacak özet."""
        sep = "─" * 60
        lines = [
            sep,
            f"  İŞLEM ID  : {self.transaction_id}",
            f"  KARAR     : {self.decision}",
            f"  RİSK      : {self.risk_level}",
            f"  ML SKORU  : {self.ml_score:.4f}",
            sep,
            "  SHAP — En Etkili Özellikler:",
        ]
        for feat in self.top_features:
            arrow = "↑" if feat["direction"] == "fraud_yönünde" else "↓"
            lines.append(
                f"    {arrow} {feat['feature']:<30} {feat['shap_value']:+.4f}"
            )
        lines.append(sep)
        if self.velocity_info:
            vc = self.velocity_info
            flag = "⚠ YÜK" if vc.get("velocity_flag") else "✓ normal"
            lines.append(
                f"  HIZ KONTROLÜ : son {vc.get('window_seconds',3600)//60} dk'da "
                f"{vc.get('recent_count', 0)} işlem — {flag}"
            )
        if self.rule_flags:
            lines.append("  KURAL İHLALLERİ:")
            for f in self.rule_flags:
                lines.append(f"    ⚠ {f}")
        else:
            lines.append("  KURAL İHLALLERİ : yok")
        lines += [sep, "  GEREKÇE:", f"  {self.reasoning}", sep]
        return "\n".join(lines)


# ── Karar Verici ──────────────────────────────────────────────────────────────
class DecisionMaker:
    """
    Tool çıktılarını birleştirerek AgentDecision üretir.

    Karar mantığı:
      1. Skor < SCORE_LOW  → ONAYLA (2+ kural ihlali varsa İNCELE'ye çek)
      2. Skor ≥ SCORE_HIGH → BAYRAKLA (doğrudan)
      3. Arasında (ORTA bölge):
           - Kritik SHAP VE severity=YÜKSEK (2+ kural) → BAYRAKLA
           - Kritik SHAP VEYA (hız uyarısı VEYA 2+ kural ihlali) → İNCELE
           - Hiçbiri yoksa → ONAYLA

    Sorumluluk (Single Responsibility):
      Sadece karar mantığını yürütür. Model çalıştırmaz, SHAP hesaplamaz.
    """

    # Doğrudan BAYRAKLA kararı için kritik SHAP özellik eşiği
    CRITICAL_SHAP_THRESHOLD = 0.10

    def decide(
        self,
        transaction_id: int,
        scorer_data:    dict,
        shap_data:      dict,
        velocity_data:  dict,
        rules_data:     dict,
        steps:          list[str],
    ) -> AgentDecision:

        score       = scorer_data.get("score", 0.0)
        risk_band   = scorer_data.get("risk_band", "ORTA")
        top_feats   = shap_data.get("top_features", [])
        recent_cnt  = velocity_data.get("recent_count", 0)
        vel_flag    = velocity_data.get("velocity_flag", False)
        rule_flags  = rules_data.get("flags", [])
        rule_sev    = rules_data.get("severity", "DÜŞÜK")

        # ── Karar ağacı ───────────────────────────────────────────────────────
        decision = self._apply_decision_tree(
            score, risk_band, top_feats, vel_flag, rule_sev, rule_flags
        )

        # ── Risk seviyesi ─────────────────────────────────────────────────────
        risk_level = self._compute_risk_level(score, vel_flag, rule_sev)

        # ── Gerekçe metni ─────────────────────────────────────────────────────
        reasoning = self._build_reasoning(
            decision, score, risk_band, top_feats,
            recent_cnt, vel_flag, rule_flags
        )

        return AgentDecision(
            transaction_id=transaction_id,
            decision=decision,
            risk_level=risk_level,
            ml_score=score,
            top_features=top_feats,
            velocity_info=velocity_data,
            rule_flags=rule_flags,
            reasoning=reasoning,
            steps=steps,
        )

    # ── Yardımcı metodlar ─────────────────────────────────────────────────────

    def _apply_decision_tree(
        self, score, risk_band, top_feats, vel_flag, rule_sev, rule_flags
    ) -> str:

        # Bölge 1: açıkça düşük risk
        if score < SCORE_LOW:
            if len(rule_flags) >= 2:
                return "İNCELE"
            return "ONAYLA"

        # Bölge 3: açıkça yüksek risk
        if score >= SCORE_HIGH:
            return "BAYRAKLA"

        # Bölge 2: ORTA — birleşik analiz
        top_shap_val = max((abs(f["shap_value"]) for f in top_feats), default=0)
        critical_shap = top_shap_val >= self.CRITICAL_SHAP_THRESHOLD

        if critical_shap and rule_sev == "YÜKSEK":
            return "BAYRAKLA"
        # Tek başına bir kural ihlali yeterli değil; en az 2 sinyal gerekli
        multi_signal = (vel_flag or len(rule_flags) >= 2)
        if critical_shap or multi_signal:
            return "İNCELE"
        return "ONAYLA"

    def _compute_risk_level(self, score, vel_flag, rule_sev) -> str:
        base = "DÜŞÜK" if score < SCORE_LOW else ("YÜKSEK" if score >= SCORE_HIGH else "ORTA")
        # Hız veya kural skoru yükseltebilir
        if base == "DÜŞÜK" and (vel_flag or rule_sev == "YÜKSEK"):
            return "ORTA"
        if base == "ORTA" and vel_flag and rule_sev == "YÜKSEK":
            return "YÜKSEK"
        return base

    def _build_reasoning(
        self, decision, score, risk_band, top_feats,
        recent_cnt, vel_flag, rule_flags
    ) -> str:
        parts = []

        # ML bulgusu
        parts.append(
            f"Model dolandırıcılık olasılığını {score:.4f} ({risk_band} risk) "
            "olarak tahmin etti."
        )

        # SHAP bulgusu
        if top_feats:
            fraud_dir = [f for f in top_feats if f["direction"] == "fraud_yönünde"]
            if fraud_dir:
                feat_names = ", ".join(f["feature"] for f in fraud_dir[:3])
                parts.append(
                    f"SHAP analizi fraud yönünde en güçlü katkı yapan "
                    f"özelliklerin {feat_names} olduğunu gösterdi."
                )
            else:
                parts.append(
                    "SHAP analizi, belirgin bir fraud sinyali taşıyan "
                    "özellik tespit etmedi."
                )

        # Hız bulgusu
        if vel_flag:
            parts.append(
                f"Kart son 1 saatte {recent_cnt} işlem gerçekleştirdi "
                "(yüksek işlem hızı uyarısı)."
            )
        else:
            parts.append(f"Kart hızı normal ({recent_cnt} işlem/son saat).")

        # Kural bulgusu
        if rule_flags:
            parts.append(
                "Kural motoru şu ihlalleri tespit etti: "
                + "; ".join(rule_flags) + "."
            )

        # Sonuç
        decision_map = {
            "ONAYLA":   "Tüm sinyaller kabul edilebilir sınırlar içinde. İşlem onaylandı.",
            "İNCELE":   "Sinyaller belirsiz. İnsan analistine yönlendirildi.",
            "BAYRAKLA": "Birden fazla yüksek riskli sinyal tespit edildi. İşlem engellendi.",
        }
        parts.append(decision_map.get(decision, ""))

        return " ".join(parts)

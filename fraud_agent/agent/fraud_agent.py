"""
agent/fraud_agent.py
─────────────────────
FraudDetectionAgent — ana orkestratör.

Kullanımı:
    agent = FraudDetectionAgent()
    agent.setup()
    decision = agent.analyze(transaction_id=2987654)
    print(decision.summary())

Akış:
  1. TransactionID al
  2. Feature engineering (FeatureEngineer)
  3. ML skorla (MLScorerTool)
  4. SHAP açıkla (SHAPExplainerTool)
  5. Hız kontrolü (VelocityCheckerTool)
  6. Kural kontrolü (RiskRulesTool)
  7. Karar ver (DecisionMaker)
  8. AgentDecision döndür

SOLID bağlantısı:
  D (Dependency Inversion):
    Agent, somut tool sınıflarına değil BaseTool arayüzüne bağlıdır.
    Tool'lar constructor'dan inject edilir → test için mock tool verilebilir.

  O (Open/Closed):
    Yeni bir tool eklemek için sadece __init__'teki listeye eklenir,
    run_tools() değişmez.
"""

from __future__ import annotations
import time
import os
import sys
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.feature_engineer import FeatureEngineer
from tools.base_tool import BaseTool, ToolResult
from tools.ml_scorer import MLScorerTool
from tools.shap_explainer import SHAPExplainerTool
from tools.velocity_checker import VelocityCheckerTool
from tools.risk_rules import RiskRulesTool
from agent.decision_maker import DecisionMaker, AgentDecision


class FraudDetectionAgent:
    """
    Dolandırıcılık tespit ajanı.

    Constructor parametreleri:
        tools         : Tool listesi (varsayılan: 4 standart tool)
        feature_eng   : FeatureEngineer örneği (varsayılan: yeni oluşturulur)
        decision_maker: DecisionMaker örneği (varsayılan: yeni oluşturulur)
        verbose       : Her adımı terminale yazdır (demo için True)
    """

    def __init__(
        self,
        tools:          Optional[list[BaseTool]] = None,
        feature_eng:    Optional[FeatureEngineer] = None,
        decision_maker: Optional[DecisionMaker]   = None,
        verbose:        bool = True,
    ):
        # Dependency Injection — dışarıdan tool listesi alınabilir
        self.tools = tools or [
            MLScorerTool(),
            SHAPExplainerTool(),
            VelocityCheckerTool(),
            RiskRulesTool(),
        ]
        self.feature_eng    = feature_eng    or FeatureEngineer()
        self.decision_maker = decision_maker or DecisionMaker()
        self.verbose        = verbose
        self._ready         = False

    # ── Hazırlık ─────────────────────────────────────────────────────────────

    def setup(self) -> None:
        """
        Veri ve model dosyalarını önceden belleğe yükler.
        analyze() çağrısından önce bir kez çalıştırılır.
        """
        self._log("Sistem başlatılıyor...")
        self.feature_eng.load()
        self._ready = True
        self._log("Hazır. analyze(transaction_id) ile analiz başlatabilirsiniz.")

    # ── Tekil analiz ─────────────────────────────────────────────────────────

    def analyze(self, transaction_id: int) -> AgentDecision:
        """
        Tek bir işlemi analiz eder ve karar döndürür.

        Parameters
        ----------
        transaction_id : int
            Test setindeki TransactionID.

        Returns
        -------
        AgentDecision
            Karar, risk seviyesi, SHAP bulguları ve gerekçe.
        """
        if not self._ready:
            self.setup()

        t0    = time.time()
        steps = []

        # ── Adım 1: Girdi al ─────────────────────────────────────────────────
        self._log(f"\n[ADIM 1] TransactionID = {transaction_id} alındı.")
        steps.append(f"Adım 1: TransactionID={transaction_id} alındı.")

        raw_info = self.feature_eng.get_raw_info(transaction_id)
        self._log(
            f"         Tutar: ${raw_info.get('TransactionAmt', '?'):.2f}  "
            f"Saat: {raw_info.get('tx_hour', '?'):02d}:xx"
        )

        # ── Adım 2: Feature engineering ──────────────────────────────────────
        self._log("[ADIM 2] Özellik vektörü hazırlanıyor...")
        features = self.feature_eng.get_features(transaction_id)
        steps.append("Adım 2: 135 özellik vektörü hazırlandı.")
        self._log(f"         {len(features)} özellik yüklendi.")

        # ── Adımlar 3–6: Tool'ları çalıştır ──────────────────────────────────
        tool_results: dict[str, ToolResult] = {}

        tool_inputs = {
            "MLScorerTool":       {"features": features},
            "SHAPExplainerTool":  {"features": features},
            "VelocityCheckerTool":{"raw_info": raw_info},
            "RiskRulesTool":      {"raw_info": raw_info},
        }

        step_num = 3
        for tool in self.tools:
            self._log(f"[ADIM {step_num}] {tool.name} çalışıyor...")
            result = tool.safe_run(tool_inputs.get(tool.name, {}))
            tool_results[tool.name] = result

            if result.success:
                self._log_tool_result(tool.name, result)
                steps.append(f"Adım {step_num}: {tool.name} tamamlandı.")
            else:
                self._log(f"         ⚠ Hata: {result.error}")
                steps.append(f"Adım {step_num}: {tool.name} başarısız — {result.error}")

            step_num += 1

        # ── Adım 7: Karar ver ─────────────────────────────────────────────────
        self._log("[ADIM 7] Karar Verici çalışıyor...")

        scorer_data   = tool_results.get("MLScorerTool",        ToolResult("",False)).data
        shap_data     = tool_results.get("SHAPExplainerTool",   ToolResult("",False)).data
        velocity_data = tool_results.get("VelocityCheckerTool", ToolResult("",False)).data
        rules_data    = tool_results.get("RiskRulesTool",       ToolResult("",False)).data

        decision = self.decision_maker.decide(
            transaction_id=transaction_id,
            scorer_data=scorer_data,
            shap_data=shap_data,
            velocity_data=velocity_data,
            rules_data=rules_data,
            steps=steps,
        )

        elapsed = time.time() - t0
        self._log(f"[TAMAMLANDI] {elapsed:.2f} sn")
        if self.verbose:
            print(decision.summary())

        return decision

    # ── Toplu analiz ─────────────────────────────────────────────────────────

    def analyze_batch(self, transaction_ids: list[int]) -> list[AgentDecision]:
        """
        Birden fazla işlemi sırayla analiz eder.
        Demo'nun batch bölümü için kullanılır.
        """
        if not self._ready:
            self.setup()

        results = []
        for i, tid in enumerate(transaction_ids):
            if self.verbose:
                print(f"\n{'='*60}")
                print(f"  Batch [{i+1}/{len(transaction_ids)}]")
                print(f"{'='*60}")
            results.append(self.analyze(tid))

        return results

    # ── Log yardımcıları ─────────────────────────────────────────────────────

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    def _log_tool_result(self, name: str, result: ToolResult) -> None:
        d = result.data
        if name == "MLScorerTool":
            self._log(
                f"         Skor: {d.get('score', '?'):.4f}  "
                f"Risk: {d.get('risk_band', '?')}"
            )
        elif name == "SHAPExplainerTool":
            feats = d.get("top_features", [])[:3]
            for f in feats:
                arrow = "↑" if f["direction"] == "fraud_yönünde" else "↓"
                self._log(
                    f"         {arrow} {f['feature']:<28} {f['shap_value']:+.4f}"
                )
        elif name == "VelocityCheckerTool":
            flag = "⚠ YÜKSEK" if d.get("velocity_flag") else "✓ normal"
            self._log(
                f"         Son 1 saatte {d.get('recent_count', 0)} işlem — {flag}"
            )
        elif name == "RiskRulesTool":
            flags = d.get("flags", [])
            if flags:
                self._log(f"         ⚠ {len(flags)} kural tetiklendi: {', '.join(flags[:2])}")
            else:
                self._log("         ✓ Kural ihlali yok.")

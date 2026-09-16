"""
demo_sunum.py — Sunum demosu
─────────────────────────────
3 farklı karar senaryosu: ONAYLA · İNCELE · BAYRAKLA

Çalıştırma:
    python demo_sunum.py
"""

import sys, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent.fraud_agent import FraudDetectionAgent

# ── Renk kodları (terminal) ──────────────────────────────
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
BLUE   = "\033[94m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

# ── Demo işlemler ────────────────────────────────────────
DEMO_ISLEMLER = [
    {
        "id"   : 3461642,
        "acik" : "Düşük riskli, rutin bir işlem",
        "beklenen": "ONAYLA"
    },
    {
        "id"   : 3462450,
        "acik" : "Gece saati + şüpheli sinyal — analist onayı gerekli",
        "beklenen": "İNCELE"
    },
    {
        "id"   : 3467101,
        "acik" : "Yüksek riskli fraud işlemi",
        "beklenen": "BAYRAKLA"
    },
]

def karar_rengi(karar):
    if karar == "ONAYLA":   return GREEN
    if karar == "İNCELE":   return YELLOW
    if karar == "BAYRAKLA": return RED
    return RESET

def baslik(metin):
    print(f"\n{BOLD}{BLUE}{'═'*62}{RESET}")
    print(f"{BOLD}{BLUE}  {metin}{RESET}")
    print(f"{BOLD}{BLUE}{'═'*62}{RESET}\n")

def separator():
    print(f"{BLUE}{'─'*62}{RESET}")

def yazdir_karar(d, acik):
    renk = karar_rengi(d.decision)
    print(f"  {BOLD}İŞLEM ID   :{RESET} {d.transaction_id}")
    print(f"  {BOLD}AÇIKLAMA   :{RESET} {acik}")
    separator()
    print(f"  {BOLD}ML SKORU   :{RESET} {d.ml_score:.4f}  ({d.risk_level} risk)")
    print(f"  {BOLD}KARAR      :{RESET} {renk}{BOLD}{d.decision}{RESET}")
    separator()
    print(f"  {BOLD}SHAP — En Etkili 5 Özellik:{RESET}")
    for f in d.top_features:
        yon  = "↑" if f["shap_value"] > 0 else "↓"
        yonr = RED if f["shap_value"] > 0 else GREEN
        print(f"    {yonr}{yon} {f['feature']:<30} {f['shap_value']:+.4f}{RESET}")
    separator()
    v = d.velocity_info
    print(f"  {BOLD}HIZ        :{RESET} son 60 dk'da {v.get('recent_count', 0)} işlem  "
          f"{'⚠ YÜKSEK' if v.get('velocity_flag') else '✓ normal'}")
    if d.rule_flags:
        print(f"  {BOLD}KURAL      :{RESET} {', '.join(d.rule_flags)}")
    else:
        print(f"  {BOLD}KURAL      :{RESET} ✓ ihlal yok")
    separator()
    print(f"  {BOLD}GEREKÇE    :{RESET}")
    # 60 karakter satır uzunluğuyla sar
    import textwrap
    for satir in textwrap.wrap(d.reasoning, width=56):
        print(f"    {satir}")
    print()

def main():
    baslik("FraudDetectionAgent — Sunum Demosu")
    print(f"  {BOLD}Sistem başlatılıyor...{RESET}")
    agent = FraudDetectionAgent(verbose=False)
    agent.setup()
    print(f"  ✓ Model yüklendi  ✓ SHAP hazır  ✓ {BOLD}3 senaryo demosu başlıyor{RESET}\n")

    for i, item in enumerate(DEMO_ISLEMLER, 1):
        input(f"{BOLD}  ▶  Senaryo {i}/3 — \"{item['acik']}\"  [Enter'a bas]{RESET}")
        print()
        d = agent.analyze(item["id"])
        yazdir_karar(d, item["acik"])

    baslik("DEMO TAMAMLANDI")
    print(f"  3 senaryo çalıştırıldı: {GREEN}ONAYLA{RESET} · {YELLOW}İNCELE{RESET} · {RED}BAYRAKLA{RESET}\n")

if __name__ == "__main__":
    main()

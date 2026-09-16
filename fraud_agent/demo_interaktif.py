"""
demo_interaktif.py
──────────────────
TransactionID elle girerek ajan analizi yap.
Çıkmak için: q + Enter

Kullanım:
    python demo_interaktif.py
"""

import sys, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent.fraud_agent import FraudDetectionAgent

GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
BLUE   = "\033[94m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

def renk(karar):
    return {
        "ONAYLA":   f"{GREEN}{BOLD}✓  ONAYLA{RESET}",
        "İNCELE":   f"{YELLOW}{BOLD}⚲  İNCELE{RESET}",
        "BAYRAKLA": f"{RED}{BOLD}⚑  BAYRAKLA{RESET}",
    }.get(karar, karar)

print(f"\n{BOLD}{BLUE}{'═'*58}{RESET}")
print(f"{BOLD}{BLUE}  FraudDetectionAgent — İnteraktif Demo{RESET}")
print(f"{BOLD}{BLUE}{'═'*58}{RESET}\n")
print("  Sistem yükleniyor...\n")

agent = FraudDetectionAgent(verbose=False)
agent.setup()

print(f"  ✓ Hazır. TransactionID girerek analiz başlatabilirsiniz.")
print(f"  Çıkmak için: {BOLD}q{RESET}\n")

while True:
    print(f"{BLUE}{'─'*58}{RESET}")
    try:
        girdi = input(f"  {BOLD}TransactionID girin: {RESET}").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n  Çıkılıyor...")
        break

    if girdi.lower() == 'q':
        print("  Çıkılıyor...")
        break

    try:
        tid = int(girdi)
    except ValueError:
        print(f"  {RED}Hata: Lütfen geçerli bir sayı girin.{RESET}")
        continue

    try:
        d = agent.analyze(tid)
    except Exception as e:
        print(f"  {RED}Hata: {e}{RESET}")
        continue

    print()
    print(f"  {BOLD}İŞLEM ID   :{RESET} {d.transaction_id}")
    print(f"  {BOLD}ML SKORU   :{RESET} {d.ml_score:.4f}  ({d.risk_level} risk)")
    print(f"  {BOLD}KARAR      :{RESET} {renk(d.decision)}")
    print()
    print(f"  {BOLD}SHAP — En Etkili 5 Özellik:{RESET}")
    for f in d.top_features:
        yon  = "↑" if f["shap_value"] > 0 else "↓"
        yonr = RED if f["shap_value"] > 0 else GREEN
        print(f"    {yonr}{yon} {f['feature']:<30} {f['shap_value']:+.4f}{RESET}")
    print()

    if d.rule_flags:
        print(f"  {BOLD}KURAL İHLALİ:{RESET} {YELLOW}{', '.join(d.rule_flags)}{RESET}")
    else:
        print(f"  {BOLD}KURAL       :{RESET} ✓ ihlal yok")

    v = d.velocity_info
    print(f"  {BOLD}HIZ         :{RESET} son 60 dk'da {v.get('recent_count',0)} işlem")
    print()
    print(f"  {BOLD}GEREKÇE:{RESET}")
    import textwrap
    for satir in textwrap.wrap(d.reasoning, width=54):
        print(f"    {satir}")
    print()

"""
main.py
────────
Terminal'den çalıştırma giriş noktası.

Kullanım:
    python main.py                          # Rastgele 3 örnek analiz et
    python main.py --id 2987654             # Belirli bir işlem
    python main.py --batch 20              # Rastgele 20 işlem toplu analiz
    python main.py --id 2987654 --quiet    # Sadece özet, log yok
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent.fraud_agent import FraudDetectionAgent


def main():
    parser = argparse.ArgumentParser(
        description="IEEE-CIS Fraud Detection Agent"
    )
    parser.add_argument("--id",    type=int, help="Analiz edilecek TransactionID")
    parser.add_argument("--batch", type=int, default=0,
                        help="Rastgele N işlem üzerinde toplu analiz")
    parser.add_argument("--quiet", action="store_true",
                        help="Adım adım log'u gizle, sadece özet göster")
    args = parser.parse_args()

    agent = FraudDetectionAgent(verbose=not args.quiet)
    agent.setup()

    if args.id:
        # Tekil analiz
        agent.analyze(args.id)

    elif args.batch > 0:
        # Toplu analiz
        ids = agent.feature_eng.sample_transaction_ids(n=args.batch)
        decisions = agent.analyze_batch(ids)

        # Özet istatistik
        from collections import Counter
        counts = Counter(d.decision for d in decisions)
        print("\n" + "="*60)
        print("  BATCH ANALİZ ÖZET")
        print("="*60)
        for karar, n in counts.items():
            print(f"  {karar:<12}: {n:>4} işlem ({n/len(decisions)*100:.1f}%)")
        print("="*60)

    else:
        # Varsayılan: 3 rastgele örnek
        ids = agent.feature_eng.sample_transaction_ids(n=3)
        for tid in ids:
            agent.analyze(tid)


if __name__ == "__main__":
    main()

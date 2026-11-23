#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""融合 A/B 精度验收：逐对比较 base/fused 的 dump-tokens json。
用法：python tools/token_ab.py base1.json fused1.json [base2.json fused2.json ...]
判据：ids 逐位一致=理想；否则 SequenceMatcher 相似度>=99.9% 且 text 一致=合格。
"""
import json
import sys
from difflib import SequenceMatcher


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def main():
    args = sys.argv[1:]
    if len(args) % 2 or not args:
        raise SystemExit(__doc__)
    all_ok = True
    for i in range(0, len(args), 2):
        b, f = load(args[i]), load(args[i + 1])
        bi, fi = b["ids"], f["ids"]
        exact = bi == fi
        sim = 1.0 if exact else SequenceMatcher(None, bi, fi).ratio()
        text_ok = b.get("text") == f.get("text")
        ok = exact or (sim >= 0.999 and text_ok)
        all_ok &= ok
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {args[i].split('/')[-1]} vs {args[i+1].split('/')[-1]}: "
              f"n_base={len(bi)} n_fused={len(fi)} ids_exact={exact} sim={sim*100:.3f}% text_ok={text_ok}")
        if not exact:
            for k, (x, y) in enumerate(zip(bi, fi)):
                if x != y:
                    print(f"    first ids diff @{k}: base={x} fused={y}")
                    break
            if not text_ok:
                print(f"    base text: {b.get('text')}")
                print(f"    fused text: {f.get('text')}")
    print("RESULT", "PASS" if all_ok else "FAIL")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
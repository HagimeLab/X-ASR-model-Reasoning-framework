# -*- coding: utf-8 -*-
"""两版转写互比 CER：剥掉空白/标点后按字算编辑距离，并打印 diff 片段。

用法: python tools/cer_pair.py a.txt b.txt [--ref a|b]
"""
import sys
import difflib
import re

PUNCT = "，。！？：；、,.!?;:·…—「」『』（）()《》<>\"'“”‘’"


def norm(s: str) -> str:
    s = s.replace("<unk>", "")
    s = re.sub(r"\s+", "", s)
    return "".join(c for c in s if c not in PUNCT)


def lev(a: str, b: str):
    # 只求距离，滚动数组
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    a = norm(open(sys.argv[1], encoding="utf-8").read())
    b = norm(open(sys.argv[2], encoding="utf-8").read())
    d = lev(a, b)
    print(f"A={sys.argv[1]} len={len(a)}")
    print(f"B={sys.argv[2]} len={len(b)}")
    print(f"edit_distance={d}  CER_A={d/max(1,len(a)):.4f}  CER_B={d/max(1,len(b)):.4f}")
    print("--- diff (A 为基准，- 只在 A / + 只在 B) ---")
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        ctx_a = a[max(0, i1 - 8):i1]
        ctx_b = b[max(0, j1 - 8):j1]
        print(f"[{tag}] ctx=…{ctx_a}…  A:{a[i1:i2]!r}  B:{b[j1:j2]!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

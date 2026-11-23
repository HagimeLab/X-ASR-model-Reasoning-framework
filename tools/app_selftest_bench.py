# -*- coding: utf-8 -*-
"""App 内整轨自检串行计时：一次只跑一个，等到结果出现再跑下一个。

用法：python tools/app_selftest_bench.py 3
依赖：adb forward tcp:9333 已指向 WebView devtools；页面已挂 giAsrStatus 钩子。
"""
import json
import subprocess
import sys
import time

CDP = r"D:\desktop\加速推理框架\tools\cdp_eval.py"


def ev(expr):
    out = subprocess.run([sys.executable, CDP, expr], capture_output=True, text=True,
                         encoding="utf-8", errors="replace")
    try:
        return json.loads(out.stdout)["result"]["result"].get("value", "")
    except Exception:
        return ""


def msgs():
    try:
        return json.loads(ev("JSON.stringify(window.__asrMsgs||[])"))
    except Exception:
        return []


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    ev("window.__asrMsgs=[]; window.giAsrStatus=window.giAsrStatus||function(o){"
       "window.__asrMsgs.push(o&&o.msg||'');}; 'ok'")
    results = []
    for i in range(n):
        base = len(msgs())
        ev("Android.asrSelfTestTrack(); 'go'")
        got = None
        for _ in range(40):
            time.sleep(2.5)
            m = msgs()
            if len(m) > base:
                got = m[-1]
                break
        results.append(got or "TIMEOUT")
        print("run %d: %s" % (i + 1, results[-1]), flush=True)
    print("RESULTS", json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()

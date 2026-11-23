#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""触发 App 整轨自检，并在运行中采样进程线程名，判断实际走的是 Rust(ORT) 还是 sherpa。"""
import json
import subprocess
import sys
import time

CDP = r"D:\desktop\加速推理框架\tools\cdp_eval.py"


def adb(*args):
    return subprocess.run(["adb"] + list(args), capture_output=True, text=True,
                          encoding="utf-8", errors="replace").stdout


def ev(expr):
    try:
        out = subprocess.run([sys.executable, CDP, expr], capture_output=True,
                             text=True, encoding="utf-8", errors="replace").stdout
        return json.loads(out)["result"]["result"].get("value", "")
    except Exception:
        return ""


def threads():
    pid = adb("shell", "pidof com.fan.shuatiku").strip().split()[0]
    names = adb("shell", "for t in /proc/%s/task/*; do cat $t/comm; done" % pid)
    return pid, [n.strip() for n in names.splitlines() if n.strip()]


def main():
    ev("window.__asrMsgs=[]; window.giAsrStatus=window.giAsrStatus||function(o){"
       "window.__asrMsgs.push(o&&o.msg||'');}; 'ok'")
    pid, before = threads()
    print("pid", pid, "threads before", len(before), flush=True)
    ev("Android.asrSelfTestTrack(); 'go'")
    seen = {}
    for i in range(14):
        time.sleep(3)
        pid, now = threads()
        new = sorted(set(now) - set(before))
        for n in new:
            seen[n] = seen.get(n, 0) + 1
        print("t=%2ds threads=%d new=%s" % ((i + 1) * 3, len(now), new), flush=True)
    print("NEW_THREADS", json.dumps(seen, ensure_ascii=False), flush=True)
    m = ev("JSON.stringify(window.__asrMsgs||[])")
    print("MSGS", m, flush=True)


if __name__ == "__main__":
    main()

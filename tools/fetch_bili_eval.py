# -*- coding: utf-8 -*-
"""精度验收素材抓取：B 站新视频 → 16k 单声道 wav + 官方 AI 字幕参考。

用法：python tools/fetch_bili_eval.py
产物：tests/acc_20261119/<bvid>/{audio.wav, subs.json, meta.json}
参考字幕来自 /x/player/v2 的 ai-zh 轨（B 站自家 ASR，作相对参考非金标准）。
"""
import json
import os
import subprocess
import sys
import urllib.request

H = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Referer": "https://www.bilibili.com/",
    "Accept": "application/json, text/plain, */*",
}
ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "tests", "acc_20261119")
VIDS = ["BV1JRsw66E1s", "BV1VBs76qE16", "BV1b2sK6aEJ9"]


def _init_cookie():
    """优先用 App 登录态（cookie_header.txt）；否则取 buvid 指纹。"""
    import time
    ck = os.path.join(ROOT, "cookie_header.txt")
    if os.path.isfile(ck):
        H["Cookie"] = open(ck, encoding="utf-8").read().strip()
        print("cookie: app login")
        return
    try:
        req = urllib.request.Request("https://api.bilibili.com/x/frontend/finger/spi", headers=H)
        j = json.loads(urllib.request.urlopen(req, timeout=20).read().decode("utf-8"))
        d = j.get("data") or {}
        if d.get("b_3"):
            H["Cookie"] = "buvid3=%s; buvid4=%s; b_nut=%d" % (
                d["b_3"], d.get("b_4", ""), int(time.time()))
            print("cookie ok")
    except Exception as e:
        print("cookie fail:", e)


def get(url):
    import time
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers=H)
            return json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (412, 429) and attempt < 3:
                time.sleep(5 * (attempt + 1))
                continue
            raise


def download(url, path):
    req = urllib.request.Request(url, headers=H)
    with urllib.request.urlopen(req, timeout=120) as r, open(path, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)


def main():
    _init_cookie()
    os.makedirs(ROOT, exist_ok=True)
    for bvid in VIDS:
        d = os.path.join(ROOT, bvid)
        os.makedirs(d, exist_ok=True)
        v = get("https://api.bilibili.com/x/web-interface/view?bvid=" + bvid)["data"]
        cid = v["pages"][0]["cid"]
        meta = {"bvid": bvid, "cid": cid, "title": v["title"],
                "duration": v["duration"], "owner": v["owner"]["name"],
                "tname": v.get("tname", "")}
        print("==", bvid, meta["title"], "%ds" % meta["duration"])

        # 官方 AI 字幕（无登录态可能拿不到，拿不到就记空）
        subs = []
        try:
            p = get("https://api.bilibili.com/x/player/v2?bvid=%s&cid=%d" % (bvid, cid))["data"]
            arr = (p.get("subtitle") or {}).get("subtitles") or []
            url = ""
            for s in arr:
                if s.get("lan", "").startswith("ai-zh"):
                    url = s.get("subtitle_url", "")
                    break
            if not url:
                for s in arr:
                    if s.get("lan", "").startswith("zh"):
                        url = s.get("subtitle_url", "")
                        break
            if url:
                if url.startswith("//"):
                    url = "https:" + url
                j = get(url)
                subs = [{"s": b["from"], "e": b["to"], "t": b["content"]}
                        for b in j.get("body", []) if b.get("content", "").strip()]
                meta["sub_lan"] = "ai-zh/zh"
        except Exception as e:
            print("  subs fail:", e)
        meta["sub_segs"] = len(subs)
        sp = os.path.join(d, "subs.json")
        # 空响应不覆盖已有参考（接口偶发风控返回空）
        if subs or not os.path.isfile(sp):
            with open(sp, "w", encoding="utf-8") as f:
                json.dump(subs, f, ensure_ascii=False)
        elif os.path.isfile(sp):
            meta["sub_segs"] = len(json.load(open(sp, encoding="utf-8")))
        print("  ref segs:", meta["sub_segs"])

        # 音频（fnval=1 合一 mp4，html5 平台直链；360P 足够取音频）
        wav = os.path.join(d, "audio.wav")
        if not os.path.isfile(wav):
            pu = get("https://api.bilibili.com/x/player/playurl?bvid=%s&cid=%d"
                     "&qn=16&fnval=1&fourk=1&platform=html5&high_quality=1" % (bvid, cid))["data"]
            mp4 = os.path.join(d, "v.mp4")
            download(pu["durl"][0]["url"], mp4)
            subprocess.run(["ffmpeg", "-y", "-i", mp4, "-vn", "-ac", "1", "-ar", "16000",
                            "-c:a", "pcm_s16le", wav],
                           check=True, capture_output=True)
            os.remove(mp4)
        meta["wav"] = wav
        with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        print("  wav ok:", os.path.getsize(wav))
        import time
        time.sleep(5)
    print("ALL DONE")


if __name__ == "__main__":
    main()
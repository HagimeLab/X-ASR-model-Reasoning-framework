#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""最小 CDP 客户端：在 GIme 的 WebView 里执行一段 JS。

用法：
  python tools/cdp_eval.py "Android.asrSelfTest()"
"""
import base64
import json
import os
import socket
import struct
import sys
import urllib.request


def ws_connect(url):
    # ws://127.0.0.1:9333/devtools/page/XXX
    assert url.startswith("ws://")
    hostport, path = url[5:].split("/", 1)
    host, port = hostport.split(":")
    s = socket.create_connection((host, int(port)), timeout=30)
    key = base64.b64encode(os.urandom(16)).decode()
    req = (
        f"GET /{path} HTTP/1.1\r\nHost: {hostport}\r\nUpgrade: websocket\r\n"
        f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
        f"Sec-WebSocket-Version: 13\r\n\r\n"
    )
    s.sendall(req.encode())
    buf = b""
    while b"\r\n\r\n" not in buf:
        buf += s.recv(4096)
    if b"101" not in buf.split(b"\r\n")[0]:
        raise RuntimeError(f"handshake failed: {buf[:200]}")
    return s


def send_text(s, text):
    data = text.encode()
    hdr = bytearray([0x81])
    n = len(data)
    if n < 126:
        hdr.append(0x80 | n)
    elif n < 65536:
        hdr.append(0x80 | 126)
        hdr += struct.pack(">H", n)
    else:
        hdr.append(0x80 | 127)
        hdr += struct.pack(">Q", n)
    mask = os.urandom(4)
    hdr += mask
    masked = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
    s.sendall(bytes(hdr) + masked)


def recv_text(s):
    h = s.recv(2)
    if len(h) < 2:
        return None
    b1, b2 = h[0], h[1]
    n = b2 & 0x7F
    if n == 126:
        n = struct.unpack(">H", s.recv(2))[0]
    elif n == 127:
        n = struct.unpack(">Q", s.recv(8))[0]
    data = b""
    while len(data) < n:
        chunk = s.recv(n - len(data))
        if not chunk:
            break
        data += chunk
    op = b1 & 0x0F
    if op == 8:
        return None
    return data.decode(errors="replace")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    expr = sys.argv[1] if len(sys.argv) > 1 else "1"
    targets = json.load(urllib.request.urlopen("http://127.0.0.1:9333/json", timeout=10))
    pages = [t for t in targets if t.get("type") == "page"]
    # 页面可能不止一个（抖音/豆包/B站都会开自己的 WebView），优先挑 GIme 自己的 appassets 页
    page = next((t for t in pages if "appassets" in (t.get("url") or "")),
                pages[0] if pages else None)
    if page is None:
        print("no page target")
        return
    s = ws_connect(page["webSocketDebuggerUrl"])
    msg = json.dumps({"id": 1, "method": "Runtime.evaluate",
                      "params": {"expression": expr, "returnByValue": True,
                                 "awaitPromise": True}})
    send_text(s, msg)
    for _ in range(40):
        r = recv_text(s)
        if r is None:
            print("closed")
            return
        try:
            d = json.loads(r)
        except Exception:
            continue
        if d.get("id") == 1:
            print(json.dumps(d, ensure_ascii=False, indent=1))
            return
    print("no response")


if __name__ == "__main__":
    main()

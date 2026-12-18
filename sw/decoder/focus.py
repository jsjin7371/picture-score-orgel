"""카메라 초점 맞추기용 실시간 화면. 펌웨어 수정 없음.

보드에 시리얼 'p'를 반복해서 보내고, 보드가 올리는 사진을 받아 http://localhost:8000 에 보여줌.
곡 대신 422를 돌려주므로 스피커에서 소리가 나지 않음. server.py를 먼저 끄고 실행할 것.

  python focus.py [COM10]
"""
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

import card

sys.path.append(os.path.expanduser("~/.venvs/pio/Lib/site-packages"))  # pyserial은 PlatformIO 환경의 것을 씀
import serial  # noqa: E402

PAGE = """<!doctype html><meta charset="utf-8"><title>초점 확인</title>
<style>body{margin:12px;background:#111;color:#eee;font-family:'Malgun Gothic',sans-serif}
img{max-width:49%;vertical-align:top;border:1px solid #555}#s{font-size:34px}button{font-size:16px}</style>
<div id="s">사진 기다리는 중...</div><button onclick="fetch('/reset')">최고값 초기화</button>
<p>조명 밝기: <span id="b"></span></p>
<p>왼쪽: 전체 / 오른쪽: 가운데 확대. 선명도 숫자가 클수록 초점이 맞음.</p><img id="f"><img id="z">
<script>for(const k of '1234567890'){const e=document.createElement('button');e.textContent=(+k||10)*10+'%';e.onclick=()=>fetch('/light?'+k);b.append(e)}
let n=0;setInterval(async()=>{const d=await(await fetch('/info')).json();
if(d.n==n){s.textContent=d.text+(d.age>5?'  (새 사진 없음 '+d.age+'초)':'');return}
n=d.n;s.textContent=d.text;f.src='/full?'+n;z.src='/zoom?'+n},300)</script>"""

state = {"n": 0, "full": b"", "zoom": b"", "text": "사진 기다리는 중...", "best": 0.0, "t": time.time(), "cmd": ""}
arrived = threading.Event()


def analyse(jpg):
    img = cv2.rotate(cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR), cv2.ROTATE_180)  # 카메라가 거꾸로
    jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
    h, w = img.shape[:2]
    center = img[h * 3 // 10:h * 7 // 10, w * 3 // 10:w * 7 // 10]
    sharp = float(cv2.Laplacian(cv2.cvtColor(center, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    zoom = cv2.resize(center, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    state["best"] = max(state["best"], sharp)
    found = "카드 인식 O" if card.rectify(img) is not None else "카드 인식 X"
    state.update(full=jpg, zoom=cv2.imencode(".jpg", zoom)[1].tobytes(), t=time.time(),
                 text=f"선명도 {sharp:.0f} (최고 {state['best']:.0f}) · {found} · 밝기 {img.mean():.0f}")
    state["n"] += 1


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, kind, body):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            self.reply(200, "text/html; charset=utf-8", PAGE.encode())
        elif path in ("/full", "/zoom"):
            self.reply(200, "image/jpeg", state[path[1:]])
        elif path == "/info":
            info = {"n": state["n"], "text": state["text"], "age": int(time.time() - state["t"])}
            self.reply(200, "application/json", json.dumps(info).encode())
        elif path == "/light":
            key = self.path.partition("?")[2]
            if len(key) == 1 and key in "0123456789":
                state["cmd"] = key
            self.reply(200, "text/plain", b"ok")
        elif path == "/reset":
            state["best"] = 0.0
            self.reply(200, "text/plain", b"ok")
        else:
            self.reply(404, "text/plain", b"not found")

    def do_POST(self):
        if self.path != "/melody":
            return self.reply(404, "text/plain", b"not found")
        analyse(self.rfile.read(int(self.headers["Content-Length"])))
        self.reply(422, "text/plain; charset=utf-8", b"focus mode")
        arrived.set()

    def log_message(self, *args):
        pass


def main(port):
    httpd = ThreadingHTTPServer(("0.0.0.0", 8000), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    s = serial.serial_for_url(port, baudrate=115200, timeout=0.2, do_not_open=True)
    s.dtr, s.rts = True, False
    s.open()
    print("http://localhost:8000  (Ctrl+C로 종료)", flush=True)
    last = ""
    while True:
        arrived.clear()
        if state["cmd"]:  # 밝기 버튼 (펌웨어가 숫자 키를 지원해야 함)
            s.write(state["cmd"].encode())
            state["cmd"] = ""
            time.sleep(0.1)
        s.write(b"p")
        ok = arrived.wait(12)  # 한 장이 도착한 뒤에 다음 'p' (명령이 쌓이지 않게)
        time.sleep(0.3)
        out = s.read(s.in_waiting or 1).decode("utf-8", "replace").strip()
        if not ok and out != last:  # 사진이 안 올 때만 보드 메시지를 보여줌
            print("no photo:", out or "(보드 응답 없음)", flush=True)
            state["text"] = "사진이 안 옴: " + (out.splitlines()[-1] if out else "보드 응답 없음")
            last = out


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "COM10")

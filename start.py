"""
start.py — 一鍵啟動非法廢棄物棄置辨識系統

執行方式：
    python start.py

同時啟動：
  • Streamlit 介面  → http://localhost:8501
  • FastAPI 後端    → http://localhost:8000
  • Swagger UI      → http://localhost:8000/docs
"""

import subprocess
import sys
import time
import signal
import os

STREAMLIT_PORT = 8501
FASTAPI_PORT   = 8000


def run():
    print("=" * 55)
    print("  非法廢棄物棄置辨識系統")
    print("=" * 55)
    print(f"  Streamlit  → http://localhost:{STREAMLIT_PORT}")
    print(f"  FastAPI    → http://localhost:{FASTAPI_PORT}")
    print(f"  Swagger UI → http://localhost:{FASTAPI_PORT}/docs")
    print("  [Ctrl+C 停止所有服務]")
    print("=" * 55)

    python = sys.executable
    procs = []

    try:
        # 啟動 FastAPI
        api_proc = subprocess.Popen(
            [python, "-m", "uvicorn", "api:app",
             "--host", "0.0.0.0", "--port", str(FASTAPI_PORT),
             "--reload"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        procs.append(api_proc)
        print("\n✅ FastAPI 已啟動（PID:", api_proc.pid, "）")

        time.sleep(1.5)  # 讓 FastAPI 先初始化

        # 啟動 Streamlit
        st_proc = subprocess.Popen(
            [python, "-m", "streamlit", "run", "app.py",
             "--server.port", str(STREAMLIT_PORT),
             "--server.headless", "true",
             "--browser.gatherUsageStats", "false"],
        )
        procs.append(st_proc)
        print("✅ Streamlit 已啟動（PID:", st_proc.pid, "）\n")

        # 等待任一程序結束
        for p in procs:
            p.wait()

    except KeyboardInterrupt:
        print("\n\n🛑 正在停止服務…")
    finally:
        for p in procs:
            try:
                if sys.platform == "win32":
                    p.send_signal(signal.CTRL_C_EVENT)
                else:
                    p.terminate()
                p.wait(timeout=5)
            except Exception:
                p.kill()
        print("✅ 所有服務已停止。")


if __name__ == "__main__":
    run()

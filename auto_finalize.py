"""
auto_finalize.py — Schedule end-of-day absent marking
Run this alongside app.py: python auto_finalize.py
It calls /api/finalize-day at 23:59 every day automatically.
"""

import schedule
import time
import requests
from datetime import datetime

SERVER_URL = "http://localhost:5000"
FINALIZE_TIME = "23:59"   # Change to your desired finalization time (24h)

def finalize():
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Running end-of-day finalization...")
    try:
        resp = requests.post(f"{SERVER_URL}/api/finalize-day", timeout=10)
        data = resp.json()
        print(f"  ✅ {data.get('message', 'Done')}")
    except Exception as e:
        print(f"  ❌ Failed: {e}")

# Schedule daily finalization
schedule.every().day.at(FINALIZE_TIME).do(finalize)
print(f"📅 Auto-finalize scheduler running. Will mark absences at {FINALIZE_TIME} daily.")
print("   Press Ctrl+C to stop.\n")

while True:
    schedule.run_pending()
    time.sleep(30)

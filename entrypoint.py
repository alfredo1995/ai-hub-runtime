#!/usr/bin/env python3
"""
AI HUB Inference Gateway - Signal handling wrapper
"""
import os
import signal
import subprocess
import sys

def signal_handler(signum, frame):
    print(f"[Wrapper] Received signal {signum}, forwarding to child...")
    if child_process:
        child_process.terminate()

# Set up signal handlers
signal.signal(signal.SIGTERM, signal_handler)
signal.signal(signal.SIGINT, signal_handler)

# Start the gateway
print("[Wrapper] Starting inference gateway...")
child_process = subprocess.Popen([sys.executable, "inference_gateway.py"])

# Wait for the process to exit
exit_code = child_process.wait()
print(f"[Wrapper] Child process exited with code {exit_code}")
sys.exit(exit_code)
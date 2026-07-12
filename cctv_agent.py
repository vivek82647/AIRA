"""
AIRA CCTV Agent
================
Runs on any PC in your institute connected to your CCTV/DVR/NVR network.
Reads frames from a camera feed and sends them to your AIRA backend for
face recognition + attendance marking. The video itself never leaves your
building — only single frames are sent, every few seconds.

Works with:
  - Any IP camera that provides an RTSP URL
  - Any DVR/NVR box whose channels can be accessed via RTSP
    (check your camera/DVR's network settings or manual for the exact URL
    format — usually looks like rtsp://user:pass@camera-ip:554/stream1)
  - A laptop/PC webcam (pass --rtsp 0) — handy for testing without any
    camera hardware
  - A phone camera (for testing before real CCTV is available):
      Android: install the free "IP Webcam" app, tap "Start server", and
      it'll show a URL like http://192.168.1.5:8080/video — use that as
      --rtsp (phone and PC must be on the same WiFi network)
      iPhone: similar apps exist (e.g. "IP Camera Lite") that give an
      http:// or rtsp:// URL the same way

Requirements (install once):
    pip install opencv-python requests

Usage (real CCTV/DVR):
    python cctv_agent.py --backend "https://your-institute.hf.space" \
                          --api-key "YOUR_API_KEY" \
                          --rtsp "rtsp://user:pass@192.168.1.64:554/stream1" \
                          --room "Classroom 3" \
                          --interval 5

Usage (testing with laptop webcam):
    python cctv_agent.py --backend "https://your-institute.hf.space" \
                          --api-key "YOUR_API_KEY" \
                          --rtsp 0 \
                          --room "Test"

Usage (testing with phone via IP Webcam app):
    python cctv_agent.py --backend "https://your-institute.hf.space" \
                          --api-key "YOUR_API_KEY" \
                          --rtsp "http://192.168.1.5:8080/video" \
                          --room "Test"

Press Ctrl+C to stop.
"""

import argparse
import base64
import time
import sys

import cv2
import requests


def encode_frame(frame):
    """OpenCV BGR frame -> base64 data URL the backend can decode."""
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        return None
    b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def open_stream(rtsp_url):
    # If someone passes a plain number (e.g. "0"), treat it as a local webcam
    # index -- handy for testing the whole pipeline before a real RTSP camera
    # is available. Anything else is treated as a real RTSP/video URL.
    source = int(rtsp_url) if rtsp_url.isdigit() else rtsp_url
    cap = cv2.VideoCapture(source)
    # Small buffer so we always grab a recent frame, not a stale queued one.
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def send_frame(backend, api_key, room, frame):
    data_url = encode_frame(frame)
    if not data_url:
        return None
    try:
        r = requests.post(
            f"{backend.rstrip('/')}/api/agent/recognize",
            json={"api_key": api_key, "room_name": room, "image": data_url},
            timeout=20,
        )
        if r.status_code == 401:
            print("[ERROR] Invalid API key — check it matches your institute's key in AIRA settings.")
            sys.exit(1)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        print(f"[WARN] Could not reach backend: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description="AIRA CCTV Agent")
    parser.add_argument("--backend", required=True, help="Your AIRA backend URL, e.g. https://your-institute.hf.space")
    parser.add_argument("--api-key", required=True, help="Your institute's API key (from the AIRA Live Attendance via CCTV page)")
    parser.add_argument("--rtsp", required=True, help="RTSP/HTTP URL of your camera/DVR channel, a webcam index like 0, or a phone IP-camera-app URL (for testing)")
    parser.add_argument("--room", default="", help="Room/class name to label these detections")
    parser.add_argument("--interval", type=float, default=5.0, help="Seconds between recognition checks (default: 5)")
    args = parser.parse_args()

    print(f"Connecting to camera: {args.rtsp}")
    cap = open_stream(args.rtsp)

    if not cap.isOpened():
        print("[ERROR] Could not open the RTSP stream. Double check the URL, and that this PC "
              "is on the same network as the camera/DVR.")
        sys.exit(1)

    print(f"Connected. Sending a frame to {args.backend} every {args.interval}s. Press Ctrl+C to stop.\n")

    consecutive_failures = 0

    while True:
        ok, frame = cap.read()

        if not ok:
            consecutive_failures += 1
            print(f"[WARN] Could not read frame from camera (attempt {consecutive_failures}).")
            if consecutive_failures >= 5:
                print("Reconnecting to camera stream...")
                cap.release()
                time.sleep(2)
                cap = open_stream(args.rtsp)
                consecutive_failures = 0
            time.sleep(1)
            continue

        consecutive_failures = 0
        result = send_frame(args.backend, args.api_key, args.room, frame)

        if result and "faces" in result:
            for f in result["faces"]:
                if f["status"] == "marked":
                    print(f"✅ Marked: {f['name']} ({f['roll']}) in {f['room'] or 'room'} — confidence {f['score']}")
                elif f["status"] == "matched":
                    print(f"↺ Already marked today: {f['name']} ({f['roll']})")
                # unknown faces are not logged individually to keep console output readable

        time.sleep(args.interval)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")

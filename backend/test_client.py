import io
import time
import json
import httpx
import numpy as np
from PIL import Image, ImageDraw
import wave
import struct

BASE_URL = "http://localhost:8000"


def generate_synthetic_audio_wav() -> bytes:
    """Generates a 2-second synthetic 16kHz mono PCM WAV byte buffer."""
    buffer = io.BytesIO()
    sample_rate = 16000
    duration = 2.0  # seconds
    frequency = 440.0  # A4 tone

    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        n_samples = int(sample_rate * duration)
        for i in range(n_samples):
            value = int(32767.0 * 0.1 * np.sin(2.0 * np.pi * frequency * (i / sample_rate)))
            data = struct.pack("<h", value)
            wav.writeframesraw(data)

    return buffer.getvalue()


def generate_synthetic_image(text: str, bg_color: tuple = (255, 255, 255)) -> bytes:
    """Generates a test JPEG containing readable slide text for RapidOCR."""
    img = Image.new("RGB", (800, 450), color=bg_color)
    draw = ImageDraw.Draw(img)
    
    # Header and slide body
    draw.text((50, 40), "CS698: Multimodal Machine Learning", fill=(0, 0, 0))
    draw.line([(50, 75), (750, 75)], fill=(100, 100, 100), width=2)
    draw.text((50, 100), text, fill=(20, 20, 20))
    
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG")
    return buffer.getvalue()


def run_full_pipeline_test():
    with httpx.Client(base_url=BASE_URL, timeout=60.0) as client:
        print("=" * 65)
        print("1. Testing /health & Session Reset (/reset)")
        print("=" * 65)
        
        # Reset previous session
        res = client.post("/reset")
        print(f"POST /reset -> HTTP {res.status_code}: {res.json()}")
        assert res.status_code == 200

        res = client.get("/health")
        print(f"GET /health -> HTTP {res.status_code}: {res.json()}")
        assert res.status_code == 200

        print("\n" + "=" * 65)
        print("2. Ingesting Screen OCR Frames (Distinct + Deduplication)")
        print("=" * 65)
        
        # Frame 1 @ 00:15 (Distinct Slide)
        f1_bytes = generate_synthetic_image(
            "Slide 1: Cross-Entropy Loss Equation: L = -sum(y_i * log(p_i))", 
            bg_color=(240, 248, 255)
        )
        res = client.post(
            "/ingest/frame", 
            files={"file": ("slide1.jpg", f1_bytes, "image/jpeg")}, 
            data={"timestamp_sec": 15}
        )
        print(f"Frame 1 (ts=15s) -> {res.json()}")
        assert res.json().get("status") == "indexed"

        # Frame 1 Duplicate @ 00:20 (Should be skipped by MSE check)
        res = client.post(
            "/ingest/frame", 
            files={"file": ("slide1_dup.jpg", f1_bytes, "image/jpeg")}, 
            data={"timestamp_sec": 20}
        )
        print(f"Frame 1 Duplicate (ts=20s) -> {res.json()}")
        assert res.json().get("status") == "skipped"

        # Frame 2 @ 01:10 (Distinct Slide)
        f2_bytes = generate_synthetic_image(
            "Slide 2: Adam Optimizer computes adaptive learning rates via momentum", 
            bg_color=(255, 250, 240)
        )
        res = client.post(
            "/ingest/frame", 
            files={"file": ("slide2.jpg", f2_bytes, "image/jpeg")}, 
            data={"timestamp_sec": 70}
        )
        print(f"Frame 2 (ts=70s) -> {res.json()}")
        assert res.json().get("status") == "indexed"

        print("\n" + "=" * 65)
        print("3. Ingesting Audio Slice (/ingest/audio)")
        print("=" * 65)
        audio_bytes = generate_synthetic_audio_wav()
        res = client.post(
            "/ingest/audio",
            files={"file": ("audio_chunk.wav", audio_bytes, "audio/wav")},
            data={"timestamp_sec": 10}
        )
        print(f"Audio chunk (ts=10s) -> {res.json()}")
        assert res.status_code == 200

        print("\n" + "=" * 65)
        print("4. Testing POST /query/stream (SSE Output + Inline [MM:SS] Citations)")
        print("=" * 65)
        
        query_payload = {
            "query": "What optimization method and loss function are mentioned on the slides?",
            "top_k": 5
        }
        
        with client.stream("POST", "/query/stream", json=query_payload) as stream:
            print(f"HTTP Status: {stream.status_code}")
            print("--- Beginning Token Stream ---")
            
            full_response = ""
            for line in stream.iter_lines():
                if line.startswith("data: "):
                    raw_data = line[6:].strip()
                    if not raw_data:
                        continue
                    try:
                        event = json.loads(raw_data)
                        if "citations" in event:
                            print(f"\n[Retrieved Context Citations]:\n{json.dumps(event['citations'], indent=2)}\n")
                            print("[LLM Stream Output]: ", end="", flush=True)
                        elif "token" in event:
                            print(event["token"], end="", flush=True)
                            full_response += event["token"]
                        elif event.get("done"):
                            print("\n\n[Stream Successfully Completed]")
                        elif "error" in event:
                            print(f"\n[Inference Error/Notice]: {event['error']}")
                    except Exception as e:
                        print(f"\nParse warning: {e}")

        print("\n" + "=" * 65)
        print("5. Final Verification of Ingested Index Stats")
        print("=" * 65)
        res = client.get("/health")
        print(f"GET /health -> {res.json()}\n")


if __name__ == "__main__":
    run_full_pipeline_test()
from dotenv import load_dotenv
load_dotenv()

import io
import os
import json
import time
import logging
from typing import Optional, List, Dict, Any

import cv2
import httpx
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from faster_whisper import WhisperModel
from rapidocr_onnxruntime import RapidOCR
from fastembed import TextEmbedding
import chromadb

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("multimodal_rag")

app = FastAPI(
    title="Local Multimodal Temporal RAG Server",
    description="Unified speech transcription, screen OCR, and streaming temporal RAG backend.",
    version="1.2.0",
)

# Enable CORS for Chrome Extension and local clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------
# State & Model Initialization (100% Free / CPU Compatible)
# ---------------------------------------------------------
COLLECTION_NAME = "multimodal_session"
MSE_THRESHOLD = 15.0
TEMPORAL_WINDOW_BUCKET_SEC = 10

# Inference engine configurations (Defaults to local Ollama, falls back to Groq Cloud free tier if key set)
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate").strip()
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:3b").strip()
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b").strip()

logger.info("Loading faster-whisper (base.en, CPU, int8)...")
whisper_model = WhisperModel("base.en", device="cpu", compute_type="int8")

logger.info("Initializing RapidOCR engine...")
ocr_engine = RapidOCR()

logger.info("Loading FastEmbed model (BAAI/bge-small-en-v1.5)...")
embed_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")

logger.info("Initializing Ephemeral ChromaDB client...")
chroma_client = chromadb.EphemeralClient()
collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)

# In-memory tracking state
state = {
    "last_frame_gray": None,
    "last_frame_timestamp": None,
    "total_audio_chunks": 0,
    "total_audio_segments_indexed": 0,
    "total_frames_received": 0,
    "total_frames_indexed": 0,
    "total_frames_skipped": 0,
    "session_start_time": time.time(),
}


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User search or question prompt")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of context segments to retrieve")


def format_timestamp(seconds: float) -> str:
    """Format floating point or integer seconds into MM:SS format."""
    mins, secs = divmod(int(seconds), 60)
    return f"{mins:02d}:{secs:02d}"


def get_temporal_window_id(timestamp_sec: float) -> str:
    """Computes a quantized temporal window bucket ID (10s intervals)."""
    bucket_index = int(timestamp_sec // TEMPORAL_WINDOW_BUCKET_SEC)
    start_sec = bucket_index * TEMPORAL_WINDOW_BUCKET_SEC
    end_sec = start_sec + TEMPORAL_WINDOW_BUCKET_SEC
    return f"window_{format_timestamp(start_sec)}_{format_timestamp(end_sec)}"


# ---------------------------------------------------------
# System & Ingestion Endpoints
# ---------------------------------------------------------

@app.get("/health", tags=["System"])
async def health_check():
    count = collection.count()
    return {
        "status": "healthy",
        "uptime_sec": int(time.time() - state["session_start_time"]),
        "collection": {
            "name": COLLECTION_NAME,
            "document_count": count,
        },
        "llm_provider": "Groq Cloud (Free Tier)" if GROQ_API_KEY else f"Ollama Local ({OLLAMA_MODEL})",
        "metrics": {
            "total_audio_chunks_processed": state["total_audio_chunks"],
            "total_audio_segments_indexed": state["total_audio_segments_indexed"],
            "total_frames_received": state["total_frames_received"],
            "total_frames_indexed": state["total_frames_indexed"],
            "total_frames_skipped": state["total_frames_skipped"],
        }
    }


@app.post("/reset", tags=["System"])
async def reset_session():
    global collection
    try:
        chroma_client.delete_collection(name=COLLECTION_NAME)
    except Exception as e:
        logger.warning(f"Collection deletion warning: {e}")

    collection = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    state["last_frame_gray"] = None
    state["last_frame_timestamp"] = None
    state["total_audio_chunks"] = 0
    state["total_audio_segments_indexed"] = 0
    state["total_frames_received"] = 0
    state["total_frames_indexed"] = 0
    state["total_frames_skipped"] = 0
    state["session_start_time"] = time.time()

    logger.info("Session state and vector store reset successfully.")
    return {"status": "ok", "message": "Session reset successfully"}


@app.post("/ingest/audio", tags=["Ingestion"])
async def ingest_audio(
    file: UploadFile = File(..., description="Audio slice (WebM/WAV)"),
    timestamp_sec: int = Form(..., description="Chunk starting playback time in seconds")
):
    try:
        audio_bytes = await file.read()
        if not audio_bytes:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty audio payload")

        audio_buffer = io.BytesIO(audio_bytes)
        segments, _ = whisper_model.transcribe(audio_buffer, beam_size=1)

        documents = []
        doc_ids = []
        metadatas = []
        indexed_items = []

        for seg in segments:
            text = seg.text.strip()
            if not text or len(text) < 2:
                continue

            t_start = round(float(timestamp_sec + seg.start), 2)
            t_end = round(float(timestamp_sec + seg.end), 2)
            fmt_start = format_timestamp(t_start)
            session_window_id = get_temporal_window_id(t_start)

            doc_text = f"[{fmt_start}] [Source: AUDIO] {text}"
            doc_id = f"audio_{int(t_start * 100)}_{state['total_audio_segments_indexed']}"

            documents.append(doc_text)
            doc_ids.append(doc_id)
            metadatas.append({
                "type": "audio",
                "source": "AUDIO",
                "start_sec": t_start,
                "end_sec": t_end,
                "formatted_time": fmt_start,
                "session_window_id": session_window_id,
                "created_at": time.time()
            })

            indexed_items.append({
                "id": doc_id,
                "start_sec": t_start,
                "end_sec": t_end,
                "formatted_time": fmt_start,
                "session_window_id": session_window_id,
                "text": text
            })
            state["total_audio_segments_indexed"] += 1

        state["total_audio_chunks"] += 1

        if not documents:
            return {
                "status": "empty",
                "timestamp_sec": timestamp_sec,
                "message": "No spoken dialogue detected in audio slice."
            }

        embeddings = [emb.tolist() for emb in embed_model.embed(documents)]
        collection.add(
            ids=doc_ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )

        logger.info(f"Indexed {len(documents)} audio segment(s) @ {format_timestamp(timestamp_sec)}")
        return {
            "status": "indexed",
            "chunk_timestamp_sec": timestamp_sec,
            "segments_count": len(indexed_items),
            "segments": indexed_items
        }

    except Exception as e:
        logger.error(f"Error processing audio ingestion: {e}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@app.post("/ingest/frame", tags=["Ingestion"])
async def ingest_frame(
    file: UploadFile = File(..., description="Captured video frame (JPEG/PNG)"),
    timestamp_sec: int = Form(..., description="Current video playback time in seconds")
):
    try:
        image_bytes = await file.read()
        if not image_bytes:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty frame payload")

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img_np = np.array(image)

        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        state["total_frames_received"] += 1

        if state["last_frame_gray"] is not None:
            if gray.shape != state["last_frame_gray"].shape:
                resized_last = cv2.resize(state["last_frame_gray"], (gray.shape[1], gray.shape[0]))
                mse = float(np.mean((gray.astype("float") - resized_last.astype("float")) ** 2))
            else:
                mse = float(np.mean((gray.astype("float") - state["last_frame_gray"].astype("float")) ** 2))

            if mse < MSE_THRESHOLD:
                state["total_frames_skipped"] += 1
                return {
                    "status": "skipped",
                    "reason": "static_frame",
                    "mse": round(mse, 2),
                    "timestamp_sec": timestamp_sec
                }
        else:
            mse = 999.0

        state["last_frame_gray"] = gray
        state["last_frame_timestamp"] = timestamp_sec

        ocr_results, _ = ocr_engine(img_np)
        extracted_lines = [line[1].strip() for line in ocr_results] if ocr_results else []
        extracted_lines = [line for line in extracted_lines if len(line) > 1]
        ocr_text = " | ".join(extracted_lines).strip()

        if not ocr_text:
            return {
                "status": "skipped",
                "reason": "no_text_detected",
                "mse": round(mse, 2),
                "timestamp_sec": timestamp_sec
            }

        t_start = float(timestamp_sec)
        t_end = float(timestamp_sec + 5)
        fmt_start = format_timestamp(t_start)
        session_window_id = get_temporal_window_id(t_start)

        doc_text = f"[{fmt_start}] [Source: SCREEN] {ocr_text}"
        doc_id = f"frame_{int(t_start)}_{state['total_frames_received']}"

        embedding = list(embed_model.embed([doc_text]))[0].tolist()

        collection.add(
            ids=[doc_id],
            embeddings=[embedding],
            documents=[doc_text],
            metadatas=[{
                "type": "screen_ocr",
                "source": "SCREEN",
                "start_sec": t_start,
                "end_sec": t_end,
                "formatted_time": fmt_start,
                "session_window_id": session_window_id,
                "mse": round(mse, 2),
                "created_at": time.time()
            }]
        )

        state["total_frames_indexed"] += 1
        logger.info(f"Indexed screen OCR @ {fmt_start} (Window: {session_window_id}): '{ocr_text[:50]}...'")

        return {
            "status": "indexed",
            "id": doc_id,
            "start_sec": t_start,
            "end_sec": t_end,
            "formatted_time": fmt_start,
            "session_window_id": session_window_id,
            "mse": round(mse, 2),
            "ocr_text": ocr_text
        }

    except Exception as e:
        logger.error(f"Error processing frame ingestion: {e}", exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


# ---------------------------------------------------------
# Streaming RAG Endpoint (SSE / text/event-stream)
# ---------------------------------------------------------

@app.post("/query/stream", tags=["RAG"])
async def query_stream(payload: QueryRequest):
    """
    1. Retrieves top_k relevant chunks from ChromaDB using FastEmbed embeddings.
    2. Sorts retrieved documents in strict chronological order by `start_sec`.
    3. Streams response token deltas via Server-Sent Events (SSE) with [MM:SS] inline citations.
    """
    total_docs = collection.count()
    if total_docs == 0:
        async def empty_stream():
            msg = "No audio or slide context has been recorded yet in this session."
            yield f"data: {json.dumps({'token': msg})}\n\n"
            yield f"data: {json.dumps({'done': True})}\n\n"
        return StreamingResponse(empty_stream(), media_type="text/event-stream")

    # 1. Semantic retrieval with FastEmbed
    query_vector = list(embed_model.embed([payload.query]))[0].tolist()
    k = min(payload.top_k, total_docs)
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=k,
        include=["documents", "metadatas", "distances"]
    )

    retrieved_docs = results["documents"][0] if results.get("documents") else []
    retrieved_meta = results["metadatas"][0] if results.get("metadatas") else []

    # 2. Chronological re-sorting based on start_sec
    paired_results = list(zip(retrieved_docs, retrieved_meta))
    paired_results.sort(key=lambda item: item[1].get("start_sec", 0.0))

    sorted_context_lines = [doc for doc, _ in paired_results]
    context_block = "\n".join(sorted_context_lines)

    # 3. Grounded System Prompt
    system_prompt = (
        "You are a live meeting/lecture assistant answering user questions based ONLY on the provided "
        "chronological transcript and screen text chunks.\n"
        "RULES:\n"
        "1. You must cite your sources using exact inline brackets [MM:SS] matching the timestamps of the source chunks.\n"
        "2. Differentiate between spoken content ([Source: AUDIO]) and slide content ([Source: SCREEN]) if relevant.\n"
        "3. If the answer cannot be found in the provided context, concisely state that it wasn't mentioned.\n"
        "4. Be clear, concise, and technically precise.\n\n"
        f"--- CHRONOLOGICAL CONTEXT ---\n{context_block}\n----------------------------"
    )

    async def sse_generator():
        # First event sends the list of retrieved context segments
        citations = [
            {
                "time": meta.get("formatted_time"),
                "start_sec": meta.get("start_sec"),
                "source": meta.get("source"),
                "type": meta.get("type")
            }
            for _, meta in paired_results
        ]
        yield f"data: {json.dumps({'type': 'citations', 'citations': citations})}\n\n"

        async with httpx.AsyncClient(timeout=60.0) as client:
            try:
                # Option A: Groq Cloud API (Free Tier)
                if GROQ_API_KEY:
                    headers = {
                        "Authorization": f"Bearer {GROQ_API_KEY}",
                        "Content-Type": "application/json"
                    }
                    body = {
                        "model": GROQ_MODEL,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": payload.query}
                        ],
                        "stream": True,
                        "temperature": 0.2
                    }
                    async with client.stream(
                        "POST",
                        "https://api.groq.com/openai/v1/chat/completions",
                        headers=headers,
                        json=body
                    ) as response:
                        if response.status_code != 200:
                            err_text = await response.aread()
                            yield f"data: {json.dumps({'error': f'Groq Error: {err_text.decode()}'})}\n\n"
                            return

                        async for line in response.aiter_lines():
                            if line.startswith("data: "):
                                data_str = line[6:].strip()
                                if data_str == "[DONE]":
                                    break
                                try:
                                    chunk = json.loads(data_str)
                                    delta = chunk["choices"][0]["delta"].get("content", "")
                                    if delta:
                                        yield f"data: {json.dumps({'token': delta})}\n\n"
                                except Exception:
                                    continue

                # Option B: Local Ollama (Offline fallback)
                else:
                    body = {
                        "model": OLLAMA_MODEL,
                        "prompt": f"{system_prompt}\nUser Question: {payload.query}\nAnswer:",
                        "stream": True,
                        "options": {"temperature": 0.2}
                    }
                    async with client.stream(
                        "POST",
                        OLLAMA_URL,
                        json=body
                    ) as response:
                        if response.status_code != 200:
                            err_text = await response.aread()
                            yield f"data: {json.dumps({'error': f'Ollama Error: Check local instance ({err_text.decode()})'})}\n\n"
                            return

                        async for line in response.aiter_lines():
                            if line:
                                try:
                                    chunk = json.loads(line)
                                    token = chunk.get("response", "")
                                    if token:
                                        yield f"data: {json.dumps({'token': token})}\n\n"
                                    if chunk.get("done", False):
                                        break
                                except Exception:
                                    continue

            except Exception as e:
                logger.error(f"Inference streaming error: {e}", exc_info=True)
                yield f"data: {json.dumps({'error': str(e)})}\n\n"

        yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(
        sse_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
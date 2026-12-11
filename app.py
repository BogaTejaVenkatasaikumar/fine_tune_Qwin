"""FastAPI web interface and SSE streaming API for Qwen2.5-0.5B SFT."""

import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import threading
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from Data import TOPIC_MODULES, data as dataset_rows
from model_service import ADAPTER_DIR, BASE_MODEL_DIR, QwenTutorService

PROJECT_DIR = Path(__file__).resolve().parent
STATIC_DIR = PROJECT_DIR / "static"
DEFAULT_SYSTEM_PROMPT = "You are a helpful AI engineering and Python tutor."


def _load_model_metadata() -> dict:
    config_path = BASE_MODEL_DIR / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    adapter_cfg_path = ADAPTER_DIR / "adapter_config.json"
    adapter_cfg = (
        json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
        if adapter_cfg_path.is_file()
        else {}
    )
    finetuned_dir = PROJECT_DIR / "qwen-0.5b-finetuned"
    trainer_states = sorted(finetuned_dir.glob("checkpoint-*/trainer_state.json")) if finetuned_dir.is_dir() else []
    trainer_state = (
        json.loads(trainer_states[-1].read_text(encoding="utf-8"))
        if trainer_states
        else {}
    )
    return {
        "architecture": (config.get("architectures") or ["Qwen2ForCausalLM"])[0],
        "hidden_size": config.get("hidden_size"),
        "num_hidden_layers": config.get("num_hidden_layers"),
        "num_attention_heads": config.get("num_attention_heads"),
        "num_key_value_heads": config.get("num_key_value_heads"),
        "vocab_size": config.get("vocab_size"),
        "lora_r": adapter_cfg.get("r"),
        "lora_alpha": adapter_cfg.get("lora_alpha"),
        "target_modules": adapter_cfg.get("target_modules", []),
        "last_train_epochs": trainer_state.get("epoch"),
        "dataset_total": len(dataset_rows),
        "dataset_topics": [
            {"name": mod.__name__.split(".")[-1], "count": len(mod.ENTRIES)}
            for mod in TOPIC_MODULES
        ],
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    if getattr(app.state, "service", None) is None:
        app.state.service = await asyncio.to_thread(QwenTutorService)
    if getattr(app.state, "metadata", None) is None:
        app.state.metadata = _load_model_metadata()
    yield


app = FastAPI(
    title="Qwen2.5-0.5B Tutor Studio",
    description="Local inference and LoRA comparison interface for Qwen2.5-0.5B.",
    lifespan=lifespan,
)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)

    @field_validator("content")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message content cannot be blank.")
        return cleaned


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1, max_length=32)
    system: str = Field(default=DEFAULT_SYSTEM_PROMPT, max_length=1000)
    max_new_tokens: int = Field(default=160, ge=16, le=512)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.05, le=1.0)
    repetition_penalty: float = Field(default=1.15, ge=1.0, le=2.0)
    do_sample: bool = False
    use_adapter: bool = True


class ChatResponse(BaseModel):
    text: str
    prompt_tokens: int
    generated_tokens: int
    elapsed_seconds: float
    used_adapter: bool


def _prepare_messages(req: ChatRequest, service: QwenTutorService) -> list[dict[str, str]]:
    if service.is_merged and not req.use_adapter:
        raise HTTPException(
            status_code=400,
            detail="LoRA adapter is merged at startup for low-latency inference; base-only mode is disabled.",
        )
    non_system = [{"role": m.role, "content": m.content} for m in req.messages if m.role != "system"]
    if not non_system:
        raise HTTPException(status_code=422, detail="At least one user message is required.")
    system_text = req.system.strip() or DEFAULT_SYSTEM_PROMPT
    return [{"role": "system", "content": system_text}, *non_system]


def _get_service(request: Request) -> QwenTutorService:
    service = getattr(request.app.state, "service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Model service is still initializing.")
    return service


@app.get("/", include_in_schema=False)
async def index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="Frontend static/index.html not found.")
    return FileResponse(index_path)


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return Response(status_code=204)


@app.get("/api/health")
async def health(request: Request):
    service = _get_service(request)
    return {
        "status": "ok",
        "device": service.device_label,
        "dtype": str(service.dtype).replace("torch.", ""),
        "has_adapter": service.has_adapter,
        "merged": service.is_merged,
    }


@app.get("/api/info")
async def info(request: Request):
    service = _get_service(request)
    metadata = getattr(request.app.state, "metadata", None) or _load_model_metadata()
    return {
        "device": service.device_label,
        "dtype": str(service.dtype).replace("torch.", ""),
        "has_adapter": service.has_adapter,
        "merged": service.is_merged,
        "eos_token": service.tokenizer.eos_token,
        "pad_token": service.tokenizer.pad_token,
        **metadata,
    }


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, request: Request):
    service = _get_service(request)
    messages = _prepare_messages(req, service)
    result = await asyncio.to_thread(
        service.generate,
        messages,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
        repetition_penalty=req.repetition_penalty,
        do_sample=req.do_sample,
        use_adapter=req.use_adapter,
    )
    return ChatResponse(
        text=result.text,
        prompt_tokens=result.prompt_tokens,
        generated_tokens=result.generated_tokens,
        elapsed_seconds=result.elapsed_seconds,
        used_adapter=bool(service.has_adapter and req.use_adapter),
    )


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest, request: Request):
    service = _get_service(request)
    messages = _prepare_messages(req, service)
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[dict | None] = asyncio.Queue()
    stop_event = threading.Event()

    def _produce():
        try:
            for event in service.stream_generate(
                messages,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                repetition_penalty=req.repetition_penalty,
                do_sample=req.do_sample,
                use_adapter=req.use_adapter,
                stop_event=stop_event,
            ):
                loop.call_soon_threadsafe(queue.put_nowait, event)
        except Exception as exc:
            loop.call_soon_threadsafe(queue.put_nowait, {"type": "error", "message": str(exc)})
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    threading.Thread(target=_produce, daemon=True).start()

    async def event_stream():
        try:
            while True:
                if await request.is_disconnected():
                    stop_event.set()
                    break
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=0.25)
                except asyncio.TimeoutError:
                    continue
                if item is None:
                    break
                if item.get("type") == "done":
                    item["used_adapter"] = bool(service.has_adapter and req.use_adapter)
                yield f"data: {json.dumps(item)}\n\n"
        finally:
            stop_event.set()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

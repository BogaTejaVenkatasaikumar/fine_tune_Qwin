"""Shared model loading, prompt formatting, and streaming generation service."""

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
import os
import threading
import time
from typing import Iterator

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)

PROJECT_DIR = Path(__file__).resolve().parent
BASE_MODEL_DIR = PROJECT_DIR
ADAPTER_DIR = PROJECT_DIR / "qwen-0.5b-final-adapter"
DEFAULT_HF_BASE_MODEL = os.getenv("BASE_MODEL_ID", "Qwen/Qwen2.5-0.5B")


def _is_lfs_pointer(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size > 1024:
        return False
    return path.read_text(encoding="utf-8", errors="ignore").startswith(
        "version https://git-lfs.github.com/spec/v1"
    )


class _EventStopCriteria(StoppingCriteria):
    """Stop token generation immediately when a cancellation event is set."""

    def __init__(self, stop_event: threading.Event | None):
        self.stop_event = stop_event

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        return bool(self.stop_event is not None and self.stop_event.is_set())


@dataclass
class GenerationResult:
    text: str
    prompt_tokens: int
    generated_tokens: int
    elapsed_seconds: float


class QwenTutorService:
    """Thread-safe wrapper around Qwen2.5-0.5B and its LoRA fine-tuned adapter."""

    def __init__(
        self,
        base_dir: Path = BASE_MODEL_DIR,
        adapter_dir: Path = ADAPTER_DIR,
        *,
        load_adapter: bool = True,
        merge_adapter: bool = True,
        device_map: str | None = "auto",
    ):
        self.base_dir = base_dir
        self.adapter_dir = adapter_dir
        self.has_adapter = bool(load_adapter and adapter_dir.is_dir())
        self.is_merged = False
        self._lock = threading.Lock()

        tokenizer_source = adapter_dir if self.has_adapter else base_dir
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(base_dir)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        use_cuda = torch.cuda.is_available()
        if device_map is None:
            # ZeroGPU mocks cuda.is_available() at startup before a GPU is attached
            self.dtype = torch.bfloat16 if use_cuda else torch.float32
            self.device_label = "ZeroGPU" if use_cuda else "CPU"
        else:
            try:
                use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
                self.dtype = (
                    torch.bfloat16 if use_bf16 else (torch.float16 if use_cuda else torch.float32)
                )
                self.device_label = torch.cuda.get_device_name(0) if use_cuda else "CPU"
            except Exception:
                self.dtype = torch.float32
                self.device_label = "CPU"

        weights_file = base_dir / "model.safetensors"
        base_source = (
            DEFAULT_HF_BASE_MODEL
            if (not weights_file.is_file() or _is_lfs_pointer(weights_file))
            else base_dir
        )
        load_kwargs: dict = {"dtype": self.dtype}
        if device_map is not None:
            load_kwargs["device_map"] = device_map
        base_model = AutoModelForCausalLM.from_pretrained(
            base_source,
            **load_kwargs,
        )
        if self.has_adapter:
            adapter_weights = adapter_dir / "adapter_model.safetensors"
            if _is_lfs_pointer(adapter_weights):
                raise RuntimeError(
                    f"{adapter_weights} is a Git LFS pointer. Run 'git lfs pull' or commit the adapter weights before deploying."
                )
            peft_kwargs = {"torch_device": "cpu"} if device_map is None else {}
            peft_model = PeftModel.from_pretrained(base_model, adapter_dir, **peft_kwargs)
            if merge_adapter:
                # Fuse LoRA + TrainableTokensLayer into base weights to eliminate per-token overhead
                self.model = peft_model.merge_and_unload()
                self.is_merged = True
            else:
                self.model = peft_model
        else:
            self.model = base_model
        self.model.eval()

        raw_eos = [
            self.tokenizer.eos_token_id,
            self.tokenizer.convert_tokens_to_ids("<|im_end|>"),
        ]
        self.eos_ids = list(
            dict.fromkeys(
                tid for tid in raw_eos if tid is not None and tid != self.tokenizer.unk_token_id
            )
        )

    def format_prompt(self, messages: list[dict[str, str]]) -> str:
        """Render chat messages into Qwen ChatML prompt text."""
        if self.tokenizer.chat_template:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        lines = [f"{m['role'].capitalize()}: {m['content']}" for m in messages]
        lines.append("Assistant:")
        return "\n".join(lines)

    def _build_generate_kwargs(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float,
        do_sample: bool,
        stop_event: threading.Event | None = None,
    ) -> tuple[dict, int]:
        prompt = self.format_prompt(messages)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {name: tensor.to(self.model.device) for name, tensor in inputs.items()}
        prompt_tokens = int(inputs["input_ids"].shape[1])

        kwargs: dict = {
            **inputs,
            "max_new_tokens": max_new_tokens,
            "eos_token_id": self.eos_ids,
            "pad_token_id": self.tokenizer.pad_token_id,
            "repetition_penalty": repetition_penalty,
            "do_sample": do_sample,
        }
        if do_sample:
            kwargs["temperature"] = max(temperature, 1e-4)
            kwargs["top_p"] = top_p
        if stop_event is not None:
            kwargs["stopping_criteria"] = StoppingCriteriaList([_EventStopCriteria(stop_event)])
        return kwargs, prompt_tokens

    def _adapter_context(self, use_adapter: bool):
        if (
            self.has_adapter
            and not self.is_merged
            and not use_adapter
            and hasattr(self.model, "disable_adapter")
        ):
            return self.model.disable_adapter()
        return nullcontext()

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 160,
        temperature: float = 0.2,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        do_sample: bool = False,
        use_adapter: bool = True,
    ) -> GenerationResult:
        """Generate a complete response synchronously."""
        with self._lock:
            start = time.perf_counter()
            kwargs, prompt_tokens = self._build_generate_kwargs(
                messages,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                do_sample=do_sample,
            )
            with self._adapter_context(use_adapter), torch.inference_mode():
                output = self.model.generate(**kwargs)
            elapsed = time.perf_counter() - start

        generated_ids = output[0, prompt_tokens:]
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        return GenerationResult(
            text=text,
            prompt_tokens=prompt_tokens,
            generated_tokens=int(generated_ids.shape[0]),
            elapsed_seconds=round(elapsed, 3),
        )

    def stream_generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 160,
        temperature: float = 0.2,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        do_sample: bool = False,
        use_adapter: bool = True,
        stop_event: threading.Event | None = None,
    ) -> Iterator[dict]:
        """Yield incremental text chunks and a final usage summary dictionary."""
        with self._lock:
            start = time.perf_counter()
            kwargs, prompt_tokens = self._build_generate_kwargs(
                messages,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                do_sample=do_sample,
                stop_event=stop_event,
            )
            streamer = TextIteratorStreamer(
                self.tokenizer,
                skip_prompt=True,
                skip_special_tokens=True,
            )
            kwargs["streamer"] = streamer
            errors: list[BaseException] = []

            def _run():
                try:
                    with self._adapter_context(use_adapter), torch.inference_mode():
                        self.model.generate(**kwargs)
                except BaseException as exc:  # pragma: no cover
                    errors.append(exc)

            worker = threading.Thread(target=_run, daemon=True)
            worker.start()

            chunks: list[str] = []
            for piece in streamer:
                if piece:
                    chunks.append(piece)
                    yield {"type": "token", "text": piece}
                if stop_event is not None and stop_event.is_set():
                    break

            worker.join(timeout=5.0)
            if errors:
                raise errors[0]

            elapsed = round(time.perf_counter() - start, 3)
            full_text = "".join(chunks).strip()
            generated_tokens = len(self.tokenizer.encode(full_text, add_special_tokens=False))
            yield {
                "type": "done",
                "text": full_text,
                "prompt_tokens": prompt_tokens,
                "generated_tokens": generated_tokens,
                "elapsed_seconds": elapsed,
            }

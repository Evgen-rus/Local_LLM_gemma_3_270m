# -*- coding: utf-8 -*-
"""
Локальный запуск Qwen3-0.6B из Hugging Face.
Модель: Qwen/Qwen3-0.6B
"""

import os
import sys
import threading
from typing import Optional

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TextIteratorStreamer,
)
import torch
from config import setup_logging

MODEL_ID = "Qwen/Qwen3-0.6B"
MAX_NEW_TOKENS = 4000
STREAM_OUTPUT = True

# Глобальные переменные для модели
_TOKENIZER = None
_MODEL = None
_DEVICE = None


def select_device() -> torch.device:
    """Выбираем доступное устройство: CUDA, MPS (Apple) или CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model_and_tokenizer(model_id: str = MODEL_ID):
    """Загружаем модель и токенизатор."""
    print(f"Загрузка модели {model_id} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
    device = select_device()
    model.to(device)
    return tokenizer, model, device


def init_session():
    global _TOKENIZER, _MODEL, _DEVICE
    if _MODEL is None:
        _TOKENIZER, _MODEL, _DEVICE = load_model_and_tokenizer(MODEL_ID)
    return _TOKENIZER, _MODEL, _DEVICE


def stream_generate_text(prompt: str):
    """Стриминговая генерация: выдаёт кусочки текста по мере появления.

    Возвращает итератор строк (чанки), которые можно сразу печатать.
    """
    tokenizer, model, device = init_session()

    messages = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    def _run_generate():
        with torch.no_grad():
            model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, streamer=streamer)

    thread = threading.Thread(target=_run_generate)
    thread.start()
    for new_text in streamer:
        yield new_text
    thread.join()
def main() -> int:
    # Включаем подробные логи Transformers
    setup_logging()

    print("Добро пожаловать в чат с Qwen3-0.6B. Напечатайте вопрос и нажмите Enter.")
    print("Для выхода введите: exit | quit | :q | выход")

    try:
        while True:
            try:
                prompt = input("Вы: ")
            except EOFError:
                break
            if not prompt:
                continue
            if prompt.strip().lower() in {"exit", "quit", ":q", "выход"}:
                break
            print("Модель:\n")
            if STREAM_OUTPUT:
                for chunk in stream_generate_text(prompt=prompt):
                    print(chunk, end="", flush=True)
            else:
                # Если нужно обычный вывод, но пока не реализовано
                pass
            print()
        return 0
    except Exception as exc:
        print("Ошибка при генерации. Проверьте доступ к модели или ресурсы.")
        print(f"Детали: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
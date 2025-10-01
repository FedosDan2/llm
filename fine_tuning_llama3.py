"""
Fine-tuning script (Unsloth / TRL / PEFT) — адаптирован для healthvision_dataset.json
Изменения и улучшения:
- Безопасная инициализация токенизатора (pad_token, padding_side)
- Корректный map() для datasets (batched + remove_columns)
- Более надёжный выбор fp16/bf16
- Явная отправка входов на device при генерации
- Сохранение LoRA/PEFT адаптеров
- Поддержка русскоязычных инструкций в шаблоне промпта
"""

import os
import math
import torch
import json
from typing import Optional, Dict, Any, List
from unsloth import FastLanguageModel
from datasets import load_dataset, Dataset
from trl import SFTTrainer
from transformers import TrainingArguments
from transformers import TextStreamer


def check_cuda() -> Dict[str, Any]:
    info = {"available": False}
    if torch.cuda.is_available():
        try:
            major, minor = torch.cuda.get_device_capability()
            props = torch.cuda.get_device_properties(0)
            info.update({
                "available": True,
                "capability": (major, minor),
                "name": props.name,
                "total_memory_gb": round(props.total_memory / 1024**3, 3),
            })
        except Exception as e:
            info["error"] = str(e)
    return info

def build_alpaca_prompt(instruction: str, input_text: str, output_text: str, eos_token: str) -> str:
    # Шаблон на русском — ясно указывает роль модели как медицинского эксперта.
    alpaca_prompt = """
        Ниже приведена инструкция, описывающая задачу, и вход, содержащий дополнительный контекст.
        Дайте ответ, который корректно выполняет запрос.

        ### Instruction:
        Вы — медицинский эксперт с продвинутыми знаниями в клиническом рассуждении, диагностике и планах лечения.
        Пожалуйста, ответьте на следующий медицинский вопрос.

        ### Input:
        {}

        ### Output:
        <think>{}"""
    
    if input_text.strip():
        full_instruction = f"{instruction}\n\n{input_text}"
    else:
        full_instruction = instruction

    # Мы вставляем ожидаемый (целевой) ответ в тренировочный пример (SFT)
    return alpaca_prompt.format(full_instruction, output_text) + eos_token

def formatting_prompts_func(batch: Dict[str, List[str]], eos_token: str) -> Dict[str, List[str]]:
    # Ожидается batch с полями "instruction", "input", "output"
    texts = []
    instructions = batch.get("instruction", [])
    inputs = batch.get("input", [])
    outputs = batch.get("output", [])
    for instr, inp, out in zip(instructions, inputs, outputs):
        texts.append(build_alpaca_prompt(instr, inp, out, eos_token))
    return {"text": texts}

def prepare_model_and_tokenizer(model_name: str = "unsloth/llama-3-8b-bnb-4bit",
                                max_seq_length: int = 2048,
                                dtype = None,
                                load_in_4bit: bool = True,
                                peft_r: int = 16,
                                peft_target_modules: Optional[list] = None):
    """Загружает модель через FastLanguageModel и применяет LoRA (PEFT)."""
    if peft_target_modules is None:
        peft_target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_name,
        max_seq_length = max_seq_length,
        dtype = dtype,
        load_in_4bit = load_in_4bit,
    )

    # Безопасные настройки токенизатора: pad_token может отсутствовать
    if tokenizer.pad_token is None:
        # часто безопасно назначить pad_token == eos_token
        tokenizer.pad_token = tokenizer.eos_token
    # ставим правую паддинг-сторону (для causal models обычно right)
    tokenizer.padding_side = getattr(tokenizer, "padding_side", "right")

    # Применяем PEFT (LoRA)
    model = FastLanguageModel.get_peft_model(
        model,
        r = peft_r,
        target_modules = peft_target_modules,
        lora_alpha = 16,
        lora_dropout = 0,
        bias = "none",
        use_gradient_checkpointing = "unsloth",
        random_state = 3407,
        use_rslora = False,
        loftq_config = None,
    )

    return model, tokenizer

def prepare_dataset(tokenizer, eos_token: str, dataset_path: str = "healthvision_dataset.json", split: str = "train"):
    """Загружает и форматирует датасет из JSON файла для SFTTrainer.
    Ожидается, что JSON содержит объекты с полями: instruction, input, output (в любом порядке).
    """
    # Загружаем датасет
    ds = load_dataset('json', data_files=dataset_path, split=split)

    # Если в данных есть лишние колонки — удаляем их при map()
    # Форматируем промпты (batched) и возвращаем поле "text"
    mapped = ds.map(lambda ex: formatting_prompts_func(ex, eos_token),
                    batched=True,
                    remove_columns=ds.column_names)
    # TRL SFTTrainer ожидает поле с необработанным текстом (dataset_text_field="text")
    return mapped

def build_trainer(model, tokenizer, train_dataset, max_seq_length: int = 2048):
    # Надёжный выбор fp16/bf16: bf16 только если аппаратно поддерживается.
    bf16_support = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    fp16_flag = torch.cuda.is_available() and not bf16_support

    training_args = TrainingArguments(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        warmup_steps = 5,
        max_steps = 120,
        num_train_epochs = 1,
        learning_rate = 2e-4,
        fp16 = fp16_flag,
        bf16 = bf16_support,
        logging_steps = 1,
        optim = "adamw_8bit",  # требует bitsandbytes
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        seed = 3407,
        output_dir = "outputs",
        save_strategy = "no",  # можно настроить на "steps" и save_steps если нужно
    )

    trainer = SFTTrainer(
        model = model,
        tokenizer = tokenizer,
        train_dataset = train_dataset,
        dataset_text_field = "text",
        max_seq_length = max_seq_length,
        dataset_num_proc = 2,
        packing = False,
        args = training_args,
    )
    return trainer

def print_gpu_stats(stage: str = "start"):
    if not torch.cuda.is_available():
        print("CUDA not available.")
        return
    props = torch.cuda.get_device_properties(0)
    start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024**3, 3)
    max_memory = round(props.total_memory / 1024**3, 3)
    print(f"[{stage}] GPU = {props.name}. Max memory = {max_memory} GB.")
    print(f"[{stage}] {start_gpu_memory} GB of memory reserved.")

def run_training_and_save(model, tokenizer, trainer):
    print_gpu_stats("before training")
    trainer_stats = trainer.train()
    print_gpu_stats("after training")

    # Сохранение LoRA-адаптеров/модели (PEFT)
    try:
        model.save_pretrained("lora_model")
        # если требуется сохранить также tokenizer
        tokenizer.save_pretrained("lora_model")
        print("Saved lora_model/ (LoRA adapters + tokenizer)")
    except Exception as e:
        print("Ошибка при сохранении модели/адаптеров:", str(e))

    # Лёгкая статистика по тренировке (если есть)
    try:
        used_memory = round(torch.cuda.max_memory_reserved() / 1024**3, 3)
        props = torch.cuda.get_device_properties(0)
        max_memory = round(props.total_memory / 1024**3, 3)
        used_percentage = round(used_memory / max_memory * 100, 3)
        print(f"Peak reserved memory = {used_memory} GB ({used_percentage} % of max).")
    except Exception:
        pass

    return trainer_stats

def example_generation(model, tokenizer, prompt_instruction: str, prompt_input: str, max_new_tokens: int = 256, device: str = "cuda"):
    eos = tokenizer.eos_token
    prompt_text = build_alpaca_prompt(prompt_instruction, prompt_input, "", eos)
    tokenized = tokenizer([prompt_text], return_tensors="pt", padding=True, truncation=True)
    # отправляем на устройство
    device_torch = torch.device(device if torch.cuda.is_available() else "cpu")
    tokenized = {k: v.to(device_torch) for k, v in tokenized.items()}
    # generate
    outputs = model.generate(**tokenized, max_new_tokens=max_new_tokens, use_cache=True)
    decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    return decoded

def main():
    cuda_info = check_cuda()
    print("CUDA info:", cuda_info)

    MAX_SEQ_LENGTH = 2048
    LOAD_IN_4BIT = True
    MODEL_NAME = "unsloth/llama-3-8b-bnb-4bit"

    # Подготовка модели и токенизатора
    model, tokenizer = prepare_model_and_tokenizer(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=None,
        load_in_4bit=LOAD_IN_4BIT,
    )

    eos = tokenizer.eos_token or "</s>"

    # Подготовка датасета
    dataset_path = "healthvision_dataset.json"  # укажите путь
    dataset = prepare_dataset(
        tokenizer,
        eos,
        dataset_path=dataset_path,
        split="train"
    )

    # Собираем trainer
    trainer = build_trainer(model, tokenizer, dataset, max_seq_length=MAX_SEQ_LENGTH)

    # Тренируем и сохраняем
    stats = run_training_and_save(model, tokenizer, trainer)
    print("Training stats:", getattr(stats, "metrics", stats))

    # Примеры генерации
    print("\nExample generation 1 (медицинский вопрос):")
    result1 = example_generation(
        model,
        tokenizer,
        "Какие жалобы характерны для фибрилляции предсердий?",
        "",
        max_new_tokens=256
    )
    print(result1[0])

    print("\nExample generation 2 (медицинский вопрос):")
    result2 = example_generation(
        model,
        tokenizer,
        "Дайте краткое определение артериальной гипертензии и основные рекомендации по контролю.",
        "",
        max_new_tokens=256
    )
    print(result2[0])

    # Streamed generation (если нужен streamer)
    print("\nExample generation 3 (streamed):")
    streamer = TextStreamer(tokenizer)
    prompt = build_alpaca_prompt("Опишите основные симптомы сахарного диабета", "", "", eos)
    tokenized = tokenizer([prompt], return_tensors="pt", padding=True, truncation=True)
    tokenized = {k: v.to("cuda") for k, v in tokenized.items()} if torch.cuda.is_available() else tokenized
    _ = model.generate(**tokenized, streamer=streamer, max_new_tokens=256)

if __name__ == "__main__":
    main()

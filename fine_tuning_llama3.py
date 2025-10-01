"""
Отформатированный скрипт для fine-tuning с Unsloth / TRL / PEFT.
Адаптирован для использования healthvision_dataset.json
"""

import os
import math
import torch
import json
from typing import Optional, Dict, Any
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
    alpaca_prompt = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
You are a medical expert with advanced knowledge in clinical reasoning, diagnostic and treatment planning.
Please answer the following medical question.

### Question:
{}

### Response:
{}"""
    
    # Форматируем промпт с инструкцией и ответом
    if input_text.strip():
        full_instruction = f"{instruction}\n\n{input_text}"
    else:
        full_instruction = instruction
        
    return alpaca_prompt.format(full_instruction, output_text) + eos_token

def formatting_prompts_func(examples, eos_token: str):
    instructions = examples["instruction"]
    inputs = examples["input"]
    outputs = examples["output"]
    texts = []
    for instr, inp, out in zip(instructions, inputs, outputs):
        text = build_alpaca_prompt(instr, inp, out, eos_token)
        texts.append(text)
    return {"text": texts}

def prepare_model_and_tokenizer(model_name: str = "unsloth/llama-3-8b-bnb-4bit",
                                max_seq_length: int = 2048,
                                dtype = None,
                                load_in_4bit: bool = True,
                                peft_r: int = 16,
                                peft_target_modules: Optional[list] = None):
    """Загружает модель через unsloth.FastLanguageModel и применяет LoRA (PEFT)."""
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
    """Загружает и форматирует датасет из JSON файла для SFTTrainer."""
    
    # Загружаем датасет из JSON файла
    ds = load_dataset('json', data_files=dataset_path, split=split)
    
    # Форматируем промпты
    mapped = ds.map(lambda ex: formatting_prompts_func(ex, eos_token), batched=True)
    return mapped

def build_trainer(model, tokenizer, train_dataset, max_seq_length: int = 2048):
    trainer = SFTTrainer(
        model = model,
        tokenizer = tokenizer,
        train_dataset = train_dataset,
        dataset_text_field = "text",
        max_seq_length = max_seq_length,
        dataset_num_proc = 2,
        packing = False,
        args = TrainingArguments(
            per_device_train_batch_size = 2,
            gradient_accumulation_steps = 4,
            warmup_steps = 5,
            max_steps = 120,
            num_train_epochs = 1,
            learning_rate = 2e-4,
            fp16 = not torch.cuda.is_bf16_supported(),
            bf16 = torch.cuda.is_bf16_supported(),
            logging_steps = 1,
            optim = "adamw_8bit",
            weight_decay = 0.01,
            lr_scheduler_type = "linear",
            seed = 3407,
            output_dir = "outputs",
        ),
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

    used_memory = round(torch.cuda.max_memory_reserved() / 1024**3, 3)
    try:
        props = torch.cuda.get_device_properties(0)
        max_memory = round(props.total_memory / 1024**3, 3)
        used_percentage = round(used_memory / max_memory * 100, 3)
        print(f"{trainer_stats.metrics.get('train_runtime', 'N/A')} seconds used for training.")
        print(f"{round(trainer_stats.metrics.get('train_runtime', 0) / 60, 2)} minutes used for training.")
        print(f"Peak reserved memory = {used_memory} GB. Peak reserved memory % of max memory = {used_percentage} %.")
    except Exception:
        pass

    # Сохранение LoRA-адаптеров/модели
    model.save_pretrained("lora_model")
    print("Saved lora_model/ (LoRA adapters)")

def example_generation(model, tokenizer, prompt_instruction: str, prompt_input: str, max_new_tokens: int = 512):
    eos = tokenizer.eos_token
    prompt_text = build_alpaca_prompt(prompt_instruction, prompt_input, "", eos)
    inputs = tokenizer([prompt_text], return_tensors="pt").to("cuda")
    outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, use_cache=True)
    decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    return decoded

def main():
    cuda_info = check_cuda()
    print("CUDA info:", cuda_info)

    # Параметры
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

    eos = tokenizer.eos_token
    
    # Подготовка датасета из healthvision_dataset.json
    dataset = prepare_dataset(
        tokenizer, 
        eos, 
        dataset_path="healthvision_dataset.json",  # Укажите правильный путь к файлу
        split="train"
    )

    # Собираем trainer
    trainer = build_trainer(model, tokenizer, dataset, max_seq_length=MAX_SEQ_LENGTH)

    # Тренируем
    run_training_and_save(model, tokenizer, trainer)

    # Примеры генерации после тренировки с медицинскими вопросами
    print("Example generation 1 (медицинский вопрос):")
    result1 = example_generation(
        model, 
        tokenizer, 
        "Какие жалобы характерны для заболевания: Фибрилляция и трепетание предсердий?", 
        "", 
        max_new_tokens=512
    )
    print(result1[0])

    print("\nExample generation 2 (медицинский вопрос):")
    result2 = example_generation(
        model, 
        tokenizer, 
        "Что такое артериальная гипертензия?", 
        "", 
        max_new_tokens=512
    )
    print(result2[0])

    print("\nExample generation 3 (streamed):")
    streamer = TextStreamer(tokenizer)
    prompt = build_alpaca_prompt(
        "Опишите основные симптомы сахарного диабета", 
        "", 
        "", 
        eos
    )
    inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
    _ = model.generate(**inputs, streamer=streamer, max_new_tokens=512)

if __name__ == "__main__":
    main()
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer

# Загружаем модель и токенизатор
tokenizer = AutoTokenizer.from_pretrained("google/gemma-3-270m-it")
model = AutoModelForCausalLM.from_pretrained("google/gemma-3-270m-it")

# Создаем стример для вывода текста по мере генерации
streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

# История сообщений
messages = []

print("Чат с Gemma-3-270m-it запущен! Для выхода введите 'exit'")
print("=" * 50)

while True:
    # Получаем ввод пользователя
    user_input = input("\nВы: ").strip()

    if user_input.lower() == 'exit':
        print("До свидания!")
        break

    if not user_input:
        continue

    # Добавляем сообщение пользователя в историю
    messages.append({"role": "user", "content": user_input})

    # Подготавливаем входные данные
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    print("\nGemma:", end=" ", flush=True)

    # Генерируем ответ с стримингом
    outputs = model.generate(
        **inputs,
        max_new_tokens=1024,
        streamer=streamer,
        do_sample=True,
        temperature=0.7,
        top_p=1.0,
        top_k=50,
        repetition_penalty=1.0,
        pad_token_id=tokenizer.eos_token_id
    )

    # Добавляем ответ модели в историю
    generated_text = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
    messages.append({"role": "assistant", "content": generated_text.strip()})
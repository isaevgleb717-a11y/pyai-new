# pyai-new

Нейросетевой движок на C++ с Python-интерфейсом. Полносвязные сети, обучение с батчами, оптимизаторы SGD / Momentum / Adam, функции потерь MSE и кросс-энтропия, softmax, dropout, L2-регуляризация, графики обучения, экспорт весов в `.npz`, сохранение с квантованием (F32, Q8, Q4, Q2), API-токен для каждой модели и HTTP-сервер.

Версия **1.0.0**. Импорт: `import pyai_new`.

## Установка

```bash
pip install pyai-new
```

matplotlib ставится автоматически (нужен для графиков). Пакет собран для Windows (64-бит), в нём есть `pyai.dll`.

GPU работает через OpenCL: нужен драйвер видеокарты с OpenCL (у NVIDIA, AMD и Intel он обычно уже есть). CUDA не нужна.

## Быстрый старт

```python
import pyai_new

xs = [[0, 0], [0, 1], [1, 0], [1, 1]]
ys = [[0], [1], [1], [0]]

with pyai_new.PyAI(device="auto") as ai:           # GPU, если доступен, иначе CPU
    ai.create([2, 8, 1], optimizer="adam", lr=0.01, seed=42)
    history = ai.fit(xs, ys, epochs=500, batch_size=4, shuffle=True, seed=1)
    print(ai.predict([0, 1]))
    ai.chart(path="loss.png")
    path = ai.save("model.pyai", quant_level=8)    # например model_0.0_Q8.houf
    print("API-токен:", pyai_new.apitoken(path))
```

Загрузка:

```python
with pyai_new.PyAI() as ai:
    ai.load("model_0.0_Q8.houf")                   # все настройки обучения берутся из файла
    print(ai.predict([0, 1]))
```

## Создание сети

`ai.create(layer_sizes, activations=None, lr=0.01, loss="mse", optimizer="sgd", dropout=0.0, l2=0.0, momentum=0.9, beta1=0.9, beta2=0.999, eps=1e-8, seed=None)`

| Параметр | Значения | Комментарий |
|---|---|---|
| `activations` | `linear`, `relu`, `sigmoid`, `tanh`, `softmax`, `leaky_relu`, `gelu` | `softmax` только на выходе. По умолчанию linear на входе и выходе, relu внутри |
| `loss` | `mse`, `cross_entropy` | `cross_entropy` требует `sigmoid` или `softmax` на выходе |
| `optimizer` | `sgd`, `momentum`, `adam` | |
| `dropout` | число или список по слоям | только на скрытых слоях, значение от 0 до 1 |
| `l2` | число ≥ 0 | L2-регуляризация весов (смещения не регуляризуются) |
| `seed` | целое число или `None` | инициализация весов и dropout; при `None` выбирается случайно |

Для mse градиент считается как для функции `0.5 * сумма((y - t)²)`.

Для `create_from_config(input_size, output_size, hidden_layers=(), lr=0.01, **kwargs)` есть короткая форма: relu на скрытых слоях, linear на входе и выходе.

## Обучение

```python
history = ai.fit(xs, ys, epochs=100, batch_size=32, shuffle=True, seed=7,
                 validation=(vx, vy), patience=5, restore_best=True)
```

- `batch_size` — размер батча. Градиенты усредняются по батчу. Больше 1 работает только на CPU.
- `shuffle`, `seed` — перемешивание примеров каждую эпоху. С одинаковым `seed` результат повторяется.
- `validation` — выборка для проверки после каждой эпохи. Лучшие веса сохраняются.
- `patience` — остановить обучение, если проверочная ошибка не улучшается столько эпох подряд.
- `restore_best` — вернуть лучшие веса после остановки.

Возвращается список средних train-loss по эпохам. История: `ai.history` и `ai.val_history`.

Другие методы: `train(x, t)` — один шаг, `evaluate(xs, ys)` — средний loss без обучения, `predict_batch(rows)`.

## Веса и экспорт

- `ai.get_weights()` / `ai.set_weights(values)` — все веса плоским списком (W0, b0, W1, b1, ...).
- `ai.export_npz("weights.npz")` — веса в `.npz`. Читается без pyai-new:
  ```python
  import numpy as np
  data = np.load("weights.npz")   # w0, b0, w1, b1, ...
  ```

## Сохранение

`ai.save(base_filename, quant_level=32)` сохраняет модель вместе с настройками обучения (формат v2): lr, оптимизатор, функцию потерь, dropout, L2 и seed. Итоговое имя формируется автоматически: число параметров, тип квантования, расширение.

| quant_level | Формат | Байт на вес |
|---|---|---|
| 32 | F32 | 4 |
| 8 | Q8 | 1 |
| 4 | Q4 | 0.5 |
| 2 | Q2 | 0.25 |

Расширение зависит от числа параметров: `.houf` (до 50M), `.qwer` (от 50M), `.hoer` (от 5B), `.qwuf` (от 250B).

Файлы версии 0.3 и 0.4 (формат v1) открываются. Для них настройки обучения берутся по умолчанию: sgd, lr 0.01.

Оптимизатор (моменты Adam, скорость Momentum) в файл не сохраняется. После загрузки обучение продолжается с нулевого состояния оптимизатора.

## Устройства: CPU, CUDA и OpenCL

Устройство задаётся двумя параметрами:

- `device`: `"cpu"`, `"gpu"` или `"auto"` (GPU, если доступен, иначе CPU);
- `backend`: `"cuda"`, `"opencl"` или `"auto"` (CUDA, если есть, иначе OpenCL).

```python
import pyai_new

print(pyai_new.available_backends())     # например ['cuda', 'opencl'] или []
print(pyai_new.gpu_name())

ai = pyai_new.PyAI(device="gpu", backend="auto")
print(ai.device, ai.backend)              # например gpu cuda
ai.to("gpu", backend="opencl")            # переключение: веса переносятся
ai.to("cpu")
```

- Явно выбранный недоступный бэкенд даёт ошибку с причиной. Тихой подмены нет.
- `ai.backend` и `info()["backend"]` всегда показывают, на чём реально идут вычисления.
- На GPU работает набор 0.4: `mse`, `sgd` без L2, без dropout, без softmax/leaky_relu/gelu, батч 1. Остальное считается на CPU.

**CUDA без установки компилятора.** Драйвер NVIDIA и NVRTC из CUDA Toolkit загружаются во время работы, `nvcc` не нужен. Для GT 730 (Kepler, compute capability 3.5) подходит CUDA Toolkit 11.x (например 11.8). Драйвер должен поддерживать Kepler: последняя такая ветка 470.x. Если Toolkit слишком новый, ядра не скомпилируются, и ошибка покажет текст компилятора.

## API-токен модели

Каждая сохранённая модель получает случайный токен (64 hex-символа) в конце файла. Формат весов от этого не меняется.

```python
token = pyai_new.apitoken("model_0.0_Q8.houf")   # строка, а не путь
```

Токен нужен для доступа к серверу. Кто имеет файл модели, тот может прочитать токен, поэтому это ключ для запросов, а не защита файла.

## HTTP-сервер

Сервер использует только стандартную библиотеку Python. Он загружает все модели из папки. Ключ модели — имя файла без расширения и без автоматического суффикса (`_13.0_F32`).

```bash
python -c "import pyai_new; pyai_new.main()" --models ./models --port 8000 --rate-limit 120
```

Из кода:

```python
pyai_new.serve("./models", host="127.0.0.1", port=8000, rate_limit_per_min=120)
```

Версии моделей: файлы `mymodel@v1.houf` и `mymodel@v2.houf` дают ключи `mymodel@v1` и `mymodel@v2`. Запрос по имени `mymodel` идёт к последней версии.

| Метод и путь | Доступ | Описание |
|---|---|---|
| `GET /health` | открыт | Статус, устройство, число моделей |
| `GET /models` | открыт | Список моделей, версии, размеры, функция потерь и оптимизатор (без токенов) |
| `POST /models/<ключ>/predict` | токен модели | Тело `{"inputs": [0.5, 0.5]}`, ответ `{"outputs": [...]}` |

Ограничение частоты: `--rate-limit` задаёт число запросов в минуту на один токен. При превышении сервер отвечает кодом `429` и заголовком `Retry-After`. `0` отключает ограничение.

```bash
curl -X POST http://127.0.0.1:8000/models/model_0.0_Q8/predict \
  -H "Authorization: Bearer ВАШ_ТОКЕН" \
  -H "Content-Type: application/json" \
  -d "{\"inputs\": [0, 1]}"
```

По умолчанию сервер слушает только этот компьютер. Запросы идут по HTTP без шифрования, поэтому для доступа из сети ставьте перед сервером HTTPS-прокси (nginx, Caddy).

## Графики

```python
ai.chart()                          # окно (нужен matplotlib)
ai.chart(path="loss.png")           # сохранить в файл

import pyai_new
pyai_new.chart({"обучение": train_hist, "проверка": val_hist}, path="curves.png")
```

## Справка по API

- `PyAI(device="auto", lib_path=None)` — движок.
- `create(...)`, `create_from_config(...)` — сеть (см. таблицу выше).
- `predict(inputs)`, `predict_batch(rows)` — прямой проход без dropout.
- `train(inputs, targets)` — один шаг.
- `fit(inputs, targets, epochs=1, batch_size=1, shuffle=False, seed=None, validation=None, patience=None, restore_best=True)`.
- `evaluate(inputs, targets)` — средний loss без обучения.
- `get_weights()`, `set_weights(values)`, `export_npz(path)`.
- `save(base_filename, quant_level=32)`, `load(filename, interactive=True)`.
- `to(device)`, `info()`, `chart(path=None, show=False)`, `close()`.
- `pyai_new.apitoken(path)`, `pyai_new.available_devices()`, `pyai_new.gpu_name()`, `pyai_new.chart(...)`, `pyai_new.serve(...)`, `pyai_new.create_server(...)`, `pyai_new.main()`.

## pyai-new и PyTorch

pyai-new не использует PyTorch и не является его обёрткой. Это самостоятельный движок на C++ без внешних зависимостей, кроме matplotlib для графиков.

| | pyai-new 0.5.0 | PyTorch |
|---|---|---|
| Архитектуры | полносвязные сети | свёрточные, рекуррентные, трансформеры и др. |
| Автоматическое дифференцирование | нет, формулы обратного распространения записаны в движке | есть (autograd) |
| Оптимизаторы | SGD, Momentum, Adam | большой набор |
| Функции потерь | MSE, кросс-энтропия | большой набор |
| Устройства | CPU, GPU (OpenCL, набор 0.4) | CPU, CUDA, ROCm, MPS и др. |
| Батчи | да | да, DataLoader |
| Сохранение | собственный формат, квантование Q8/Q4/Q2, экспорт в `.npz` | `state_dict`, `.pt`, ONNX |
| Экосистема | небольшая | очень большая |

pyai-new подходит для небольших полносвязных сетей без тяжёлых зависимостей. Для сложных задач и готовых архитектур используйте PyTorch.

## Если библиотека не загружается

pyai-new сначала берёт `pyai.dll` из пакета. Если она не открывается или не той версии, движок сам собирает библиотеку из `pyai.cpp`, который поставляется вместе с пакетом. Сборка выполняется один раз и кэшируется в `%LOCALAPPDATA%\pyai_new\build`. Сборка идёт под вашу систему и разрядность Python.

Для автоматической сборки нужен один из компиляторов: g++ (MinGW-w64), clang++ или cl (Visual Studio Build Tools с компонентом C++). Если компилятора нет, выводится сообщение с инструкцией.

Собрать вручную (из папки проекта):

MinGW-w64:
```bash
g++ -std=c++17 -O2 -shared -static -static-libgcc -static-libstdc++ -o pyai_new/pyai.dll pyai_new/pyai.cpp
```

MSVC (Developer Command Prompt):
```bat
cl /std:c++17 /O2 /EHsc /MT /LD pyai_new\pyai.cpp /Fe:pyai_new\pyai.dll
```

Если версия библиотеки не совпадает (`версия библиотеки N, нужна 5`), обычно хватает пересборки из `pyai.cpp` того же пакета.

## Тарифы и учёт

Тарифы задаёт пользователь, по умолчанию всё бесплатно:

```python
import pyai_new

pricing = pyai_new.Pricing(
    input_per_million=0.003,        # цена за миллион входных значений
    cache_hit_per_million=0.0003,   # цена, если результат взят из кэша
    output_per_million=0.6,         # цена за миллион выходных значений
    free_quota=0.0,                 # бесплатная квота в тех же единицах
    bill_training=False,            # тарифицировать ли обучение (fit)
    max_values_per_request=4096,    # лимит значений на один запрос (None - без лимита)
)
with pyai_new.PyAI(pricing=pricing, cache_size=1024) as ai:
    ai.create([2, 8, 1], seed=1)
    ai.predict([0.1, 0.2])
    print(ai.usage())
```

`usage()` возвращает счётчики (`input_values`, `cache_hit_values`, `output_values`, `requests`), `cost`, `billable` (к оплате после квоты), `free_left` и `last_context_percent` (заполненность лимита последнего запроса).

Кэш хранит результаты `predict`; он очищается при обучении, загрузке и переносе весов. `cache_size=0` выключает кэш.

На сервере статистика доступна по `GET /models/<ключ>/usage` с токеном модели.

## Матрицы и сравнение с NumPy

```python
import pyai_new
C = pyai_new.matmul(A, B)                 # A (m x k), B (k x n): списки списков
print(pyai_new.benchmark_matmul(n=512))   # время движка и NumPy, отношение
```

Блочное умножение движка на CPU пока заметно медленнее NumPy, который использует оптимизированную BLAS-библиотеку. На n=256 разница была около 35 раз. NumPy здесь эталон; оптимизация будет в следующих версиях.

## MoE: смесь экспертов

Несколько маленьких сетей-экспертов и маршрутизатор, который для каждого входа выбирает `top_k` экспертов.

```python
import pyai_new

moe = pyai_new.MoE(input_size=1, output_size=1, n_experts=4, expert_hidden=(16,),
                   router_hidden=(8,), top_k=2, seed=0)
history = moe.fit(xs, ys, epochs=50)      # MSE по эпохам
print(moe.predict([0.3]), moe.route([0.3]))
print(moe.usage_counts)                   # сколько примеров получил каждый эксперт
moe.save("my_moe")                        # папка: moe.json, router, expert_0..N
moe = pyai_new.MoE.load("my_moe")
```

Как учится: каждый пример относится к эксперту с наименьшей ошибкой, эксперт учится на своих примерах, маршрутизатор учится предсказывать этот выбор. Балансировки нагрузки нет: если один эксперт выигрывает почти всё, остальные почти не тренируются. Смотрите `usage_counts`.

## Агент с инструментами

Агент на каждом шаге либо вызывает инструмент, либо даёт ответ. Модель выбирает действие и отвечает JSON-объектом.

```python
import pyai_new

agent = pyai_new.Agent(policy=None, max_steps=8, tool_timeout=10.0)
agent.add_tool("calc", lambda expr: pyai_new.safe_calc(expr),
               "вычисляет арифметическое выражение", {"expr": "строка"})

@agent.tool(params={"city": "название города"})
def weather(city):
    """Возвращает погоду для города (пример)."""
    return "солнечно"

agent.policy = pyai_new.prompt_policy(generate)   # generate(prompt) -> строка, подключите свою модель
result = agent.run("Сколько будет 2+3*4?")
print(result.answer, result.finished, result.reason)
```

- Инструменты доступны только те, что зарегистрированы явно. Доступа к файлам и командам системы по умолчанию нет.
- Ошибка инструмента, неверный JSON, неизвестный инструмент и превышение времени возвращаются агенту как наблюдение, цикл продолжается.
- `max_steps` ограничивает число шагов; при превышении `result.reason == "max_steps"`.
- `safe_calc` считает арифметику без `eval`: имена, вызовы и степени больше 100 запрещены.

Качество агента зависит от модели, которую вы подключаете через `generate`. Сам pyai-new языковой модели в 0.7.0 не содержит.

## Размер моделей

```python
import pyai_new
pyai_new.size_report(10_000_000_000)     # ГБ весов: F32 40.0, Q8 10.0, Q4 5.0, Q2 2.5
```

Это только веса. Для обучения нужно ещё примерно в 2–3 раза больше памяти (градиенты и состояние оптимизатора), и движок держит всю модель в памяти. Модель на 10 млрд параметров в 0.7.0 не поддерживается: для этого нужна трансформерная архитектура и потоковая загрузка весов с диска. Это запланировано на следующие версии.

## Трансформерный блок (инференс)

Блок декодера с предварительной нормализацией: многоголовое внимание с маской и FFN с GELU.

```python
import pyai_new

blk = pyai_new.TransformerBlock(d_model=64, n_heads=8, causal=True, seed=0)
out = blk.forward(tokens)          # tokens: список токенов, каждый - вектор длины 64
blk.save("block.json")
blk = pyai_new.TransformerBlock.load("block.json")
```

- Проверено против эталонной реализации на NumPy (две маски внимания, несколько голов).
- Веса задаются случайно по `seed` или читаются из `params`. Обучения через внимание пока нет: градиенты через softmax и LayerNorm будут добавлены отдельно.
- Вычисления идут на CPU через блочное умножение движка. Для больших размеров это медленно; ускорение (SIMD, GPU) запланировано.

Сам по себе блок не делает языковую модель: нужны слои эмбеддингов, стек блоков и выходная проекция, а также токенизатор.

## Чтение GGUF

Читатель GGUF версии 3 для тензоров F32, F16, Q4_0 и Q8_0. Деквантование выполняется в C++.

```python
import pyai_new

with pyai_new.GGUFFile("model.gguf") as g:
    print(g.meta("general.architecture"))        # например 'llama'
    for t in g.tensors():                         # имя, тип, размеры, число элементов
        print(t["name"], t["type"], t["shape"])
    w = g.read_matrix("blk.0.attn_q.weight")     # строки по dims[0], всего dims[1] строк
    v = g.read("token_embd.weight")              # плоский список, ne[0] меняется быстрее всех
```

- Тензоры других типов (K-кванты, IQ-кванты, BF16 и т.д.) перечисляются, но не читаются: `read()` выдаёт `PyAIError`.
- Проверено против эталонной реализации из ggml: все 65536 значений F16, Q8_0 и Q4_0 на случайных блоках, смешанные файлы с выравниванием 32 и 64. Битые файлы (неверная сигнатура, версия 2, обрыв, неверное выравнивание, размер Q4_0 не кратен 32) отклоняются с понятной ошибкой.
- Данные читаются в порядке байт хоста (little-endian: x86 и ARM).
- Файлы GGUF только читаются. Запись GGUF пока не входит в версию.

Чтение GGUF не запускает модель: для языковой модели ещё нужны архитектура и токенизатор.

Спецификация формата и реализация квантования описаны в проекте ggml (лицензия MIT, The ggml authors). Код здесь написан заново по этим описаниям.

## LLaMA: инференс из GGUF (предрелиз)

Модель архитектуры `llama` из GGUF: инференс на CPU, вычисления в C++. Есть KV-кэш, RMSNorm, RoPE, внимание с группами (GQA), SwiGLU и связанные эмбеддинги.

```python
import pyai_new

with pyai_new.LlamaModel("llama-model.gguf") as m:
    print(m.vocab_size, m.dim, m.n_layer, m.context_length)
    logits = m.feed([1, 450, 4996])          # номера токенов; логиты следующего токена
    out = m.generate([1, 450, 4996], max_new_tokens=16)   # жадная генерация (argmax)
```

- Вход - номера токенов. Токенизатора в этой версии нет: его добавим в 1.0.0. Номера токенов можно получить другим инструментом.
- Генерация только жадная. Сэмплирование (температура, top-k, top-p) - в 1.0.0.
- Веса F32, F16, Q4_0, Q8_0 раскладываются в float32 в памяти: модель занимает примерно 4 байта на параметр плюс KV-кэш на `context_length`. Для больших моделей нужна соответствующая RAM.
- Проверено против эталона на NumPy: GQA, полное внимание, связанные эмбеддинги, веса Q8_0, сброс контекста, жадная генерация, переполнение контекста, битые модели.
- Из-за этого проверка выполнена только на синтетических моделях: настоящие файлы моделей в этой версии не тестировались.
- `reset()` очищает контекст перед новой последовательностью.

## Что стабильно в 1.0.0

Версия 1.0.0 фиксирует API для перечисленного ниже. Изменения в этих функциях теперь идут через номер версии.

- **Обучение MLP:** `PyAI.create`, `fit`, `train`, `predict`, `evaluate`, `save`, `load`, `to`. Слои линейные с активациями linear, relu, sigmoid, tanh, softmax, leaky_relu, gelu; dropout и L2.
- **Оптимизаторы как в `torch.optim`:** `sgd`, `momentum`, `nesterov`, `adam`, `adamw`, `amsgrad`. Параметр `weight_decay` - то же, что `l2`. Формулы проверены против PyTorch в тестах (см. NOTICE).
- **Функции потерь:** `mse`, `cross_entropy` (с sigmoid или softmax на выходе).
- **Данные MNIST:** `load_mnist(folder, split="train"|"test", normalize=True, limit=None)` читает файлы IDX, в том числе `.gz`.
- **Форматы моделей:** чтение v1 и v2 (версии 0.3 - 1.0), запись v2. Экспорт весов в `.npz`.
- **GGUF и LLaMA-инференс, MoE, агент, трансформерный блок** - работают, но API ещё может меняться в минорных версиях (см. ниже).

Поведение изменилось относительно 0.9: weight decay (`l2`) теперь применяется и к смещениям, как в PyTorch. Для моделей с `l2 > 0` результаты немного изменятся. Старые файлы загружаются без изменений.

## MNIST: пример

```python
import pyai_new

X, y = pyai_new.load_mnist("./mnist", "train", limit=10000)   # файлы train-images-idx3-ubyte(.gz) и др.
ai = pyai_new.PyAI()
ai.create([784, 500, 10], activations=["linear", "relu", "linear"],
          loss="cross_entropy", optimizer="adam", lr=1e-3, seed=0)
onehot = [[1.0 if j == label else 0.0 for j in range(10)] for label in y]
history = ai.fit(X, onehot, epochs=5, batch_size=100, shuffle=True, seed=0)
```

Файлы MNIST не входят в пакет: скачайте их с официального сайта и положите в папку. Точность и время зависят от вашей машины: на CPU обучение заметно медленнее PyTorch, потому что матричные операции ещё не оптимизированы.

## Ограничения 1.0.0

- Нет свёрточных слоёв, пулинга, BatchNorm, LSTM, Embedding. Они запланированы после 1.0.
- Нет автоматического дифференцирования: каждый слой и его градиент написаны вручную.
- Оптимизаторы RMSprop, Adagrad, LBFGS не реализованы.
- Для MNIST весь набор в памяти как списки Python - используйте `limit`.
- Классификатор Development Status остаётся Beta: проверка на реальных моделях и на GPU ещё не завершена.

## Ограничения

- Только полносвязные слои.
- GPU поддерживает только набор 0.4 (см. раздел «Устройства»).
- Оптимизатор не сохраняется в файл.
- Квантование Q4 и Q2 заметно снижает точность.
- Сервер обслуживает запросы по очереди для каждой модели. Для нагрузки ставьте несколько процессов за балансировщиком.
- Только Windows 64-bit

## Лицензия

MIT, см. файл [LICENSE](LICENSE).

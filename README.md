# `neuromod_agent` — 100% Pure Rust (`DualWeight` × `Qwen4-35B-A3B` + `SomaticAffectCore` + Vulkan GPU)

Автономный нейро-символьный локальный ИИ на **100% чистом Rust** (0 `.py`-файлов в репозитории) с двумя бэкендами и живой соматической архитектурой (`SomaticAffectCore` + `RustBrain` + песочница `Python 3.12`):

- **Облегчённый локальный бэкенд `DualWeight × Qwen4-35B-A3B` (`src/qwen_bridge.rs`):**
  - Вырезано всё лишнее: **нет Vision (`mmproj`), нет MTP-шардов, нет Ollama/Docker/фоновых сервисов** — только 2 голых текстовых GGUF-шарда (`UD-IQ2_XXS`, `11.06 ГБ` Core 35B-A3B MoE + `10.73 ГБ` Engram-таблица со стримингом прямо с SSD через `--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`) и очищенный `llama-server.exe` Vulkan (`71.7 МБ`).
  - Откалибровано под **GTX 1060 6GB + 16 GB RAM** (`-np 1 --n-cpu-moe 28 -t 6 -fa on -ctk q8_0 -ctv q8_0 -c 4096`): `5455 MiB` VRAM (`575 MiB` безопасный запас), **`~14.4–15.1 tok/s` prompt eval** и **`~7.2 tok/s` генерация**, потоковый вывод токенов в реальном времени (SSE `/api/chat-stream`).
  - Управляется нашей Rust-соматикой: живой `SomaticAffectCore` (6 гормонов, пульс, туман, оцепенение, слёзы, привязанности) меняет температуру, длину и интонацию ответа, `RustBrain` хранит личную память (`запомни: ...`), а Python-задачи автоматически прогоняются в изолированном `python.exe -I -S` с самоисправлением до 3 попыток и дофаминовым откликом «Эврика!».
  - **Строго по запросу (0 МБ VRAM/RAM в простое):** дочерний `llama-server.exe` стартует только при запуске чата и гарантированно завершается при нажатии `⏻ Выключить` или `Drop`.
- **Собственная с нуля обученная модель `DualWeight-Stem20M` (`20,368,966` параметров, 8 слоёв, `d_model=384`, `vocab=8192`):**
  - Layer 0 неприкосновенен (чистый GQA + SwiGLU); слои 1..7 с `MemoryBridge`, `FiLM6D`, `FastWeight` (правило Ойи) и `SparseExpertSlot` + SSD-банк `.safetensors` с in-place свопом (`as_ptr()` неизменен).
  - **Вся Физика (`src/training/physics_fetcher.rs`, `physics_curriculum.rs`):** 783 полных статьи из всех 28 категорий физики русской Википедии + 16-раздельная энциклопедия.
  - **Реальный Python 3.12 (`src/training/python_corpus.rs`, `stem_trainer.rs`):** 2,669 `def/class` блоков из `Python 3.12 stdlib`, экзамен `8 / 8 PASS` в `python.exe -I -S`.
- **Воплощённые чувства (`src/memory/somatic.rs` — `SomaticAffectCore`):** 6 гормонов, привязанности (`/bond`), туман (`cognitive_fog`), оцепенение (`motor_freeze`) и слёзы (`tears_release`).
- **Воображение и эволюционный синтез кода (`src/loop_engine/imagination.rs`, `code_inventor.rs`):** `ImaginationEngine` + многопоточный `PythonInventor` (изобретение Python-функций по примерам `a->b`).
- **100% GPU-резидентный Vulkan-тренер (`src/nn/gpu_trainer.rs`):** WGSL SGEMM (`652 GFLOP/s` в VRAM) + полный forward/backward/AdamW на GTX 1060.

## Сборка и тесты

```powershell
cd C:\Users\kamil\.gemini\antigravity\scratch\neuromod_agent
cargo build --release --offline
cargo test --release --offline
```

## Команды запуска CLI

- **Минималистичный Web-чат в стиле ChatGPT с `Qwen4-35B-A3B` (по запросу, SSE-стриминг, живые параметры соматики и кнопка `⏻ Выключить`):**
  ```powershell
  cargo run --release --offline -- serve --qwen4 --port 8765
  ```
  Открывается на `http://127.0.0.1:8765`. Опционально: `--cpu-moe <N>` (по умолчанию `28`), `--ctx <N>` (по умолчанию `4096`).
- **Лёгкий Web-чат на собственной модели `DualWeight-Stem20M` (CPU-only, 0 МБ VRAM):**
  ```powershell
  cargo run --release --offline -- serve --port 8765
  ```
- **Терминальный диалог / обучение / бенчмарк:**
  ```powershell
  cargo run --release --offline -- interactive
  cargo run --release --offline -- train-stem --resume --max-articles 1200 --pretrain-steps 600 --sft-steps 600 --batch-size 10 --seq-len 256
  cargo run --release --offline -- bench
  ```
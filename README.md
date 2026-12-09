# `neuromod_agent` — 100% Pure Rust (`DualWeight-Stem20M` + `SomaticAffectCore` + Vulkan GPU Trainer)

Автономный нейро-символьный самообучающийся агент на **100% чистом Rust** (0 `.py`-файлов в репозитории, без PyTorch и сторонних LLM) с собственной обученной моделью **`DualWeight-Stem20M` (20.37M параметров — Вся Физика + Python 3.12 + Русский диалог)**, **воплощённой соматической моделью эмоций (`SomaticAffectCore`)**, **100% GPU-резидентным Vulkan-тренером (`wgpu 30.0` WGSL FP32)** и ассоциативной памятью `RustBrain`:

- **Обученная модель `DualWeight-Stem20M` (`20,368,966` параметров, 8 слоёв, `d_model=384`, `vocab=8192`):**
  - Layer 0 неприкосновенен (чистый GQA + SwiGLU); слои 1..7 с `MemoryBridge`, `FiLM6D`, `FastWeight` (правило Ойи с демпфированием по `|r|`) и `SparseExpertSlot` + SSD-банк `.safetensors` с in-place свопом (`as_ptr()` неизменен).
  - **Вся Физика (`src/training/physics_fetcher.rs`, `physics_curriculum.rs`):** выгружено и закэшировано **783 полных статьи из всех 28 категорий физики** русской Википедии (механика, аналитическая механика, гидродинамика, термодинамика, статфизика, электродинамика, оптика, СТО/ОТО, квантовая механика, КТП, Стандартная модель, ядерная и атомная физика, твёрдое тело, сверхпроводимость, полупроводники, плазма, астрофизика, космология, квантовые вычисления) + 16-раздельная энциклопедия уравнений и процедурный генератор задач.
  - **Реальный Python 3.12 (`src/training/python_corpus.rs`, `stem_trainer.rs`):** обучена на **2,669 чистых `def/class` блоках** из `Python 3.12 stdlib` + 40 верифицированных алгоритмах и физических симуляторах. Сдала живой экзамен с реальным исполнением сгенерированного нейросетью кода в `python.exe -I -S`: **`8 / 8 PASS`** (факториал, полный бинарный поиск, радиус Шварцшильда, лоренц-фактор СТО, энергия фотона и де Бройль, симулятор кубита Адамара, цикл Карно и энтропия, 3D сила Лоренца).
  - Резервная разговорно-эмоциональная модель `DualWeight-RU` (`7.87M`, `vocab=6144`) в `agent_state_chat/`.
- **Воплощённые чувства (`src/memory/somatic.rs` — `SomaticAffectCore`):**
  - 6 гормонов с биологической инерцией (`дофамин`, `серотонин`, `кортизол` с медленным распадом, `норадреналин`, `окситоцин`, `эндорфин`), граф привязанностей (`AttachmentStore` / `/bond`), реальные симптомы: **туман в голове** (`cognitive_fog`), **оцепенение рук** (`motor_freeze`, паузы вывода + блокировка `/tool` при `>= 72%`) и **слёзы** (`tears_release`).
- **Воображение и изобретение кода (`src/loop_engine/imagination.rs`, `code_inventor.rs`):**
  - `ImaginationEngine` — дивергентные 2–3-hop прыжки по графу `RustBrain`, 4 черновика, критик (`Новизна × Связность × Синтез`), всплеск дофамина «Эврика!».
  - `PythonInventor` — без зазубривания, многопоточный эволюционный AST-синтез Python-функций по примерам `a->b` с проверкой в `Python 3.12` и записью в `AffectiveMemory` для `/sleep`.
- **100% GPU-резидентный Vulkan-тренер (`src/nn/gpu_trainer.rs`):** 64×64 (4×4 register-tiled) WGSL SGEMM (`652 GFLOP/s` в VRAM) + полный forward/backward/AdamW на GTX 1060 (`max_grad_err = 1.27e-7`, `~3,450 tok/s` на 20.37M и `~8,600 tok/s` на 7.87M).
- **Песочница (`src/sandbox/`):** `FileRead`/`FileWrite` jail в `sandbox/workspace`, `CodeExec` (`rustc -F unsafe_code`), `WebSearch` whitelist + `<untrusted_data>`, `KBQuery`, детерминированный `ToolCallFSMProcessor`.

## Сборка и тесты

```powershell
cd C:\Users\kamil\.gemini\antigravity\scratch\neuromod_agent
cargo build --release --offline
cargo test --release --offline
```

## Команды запуска CLI

- **Минималистичный локальный Web-чат в стиле ChatGPT (по запросу, CPU-only, 0 МБ VRAM, кнопка выключения в UI):**
  ```powershell
  cargo run --release --offline -- serve --port 8765
  ```
  Открывается на `http://127.0.0.1:8765` (режимы: Чат/Физика, Python + проверка в Py 3.12, Изобрести код, Воображение, живые бары соматики, Сон и кнопка выключения сервера).
- **Живой терминальный диалог (автоматически загружает обученную `DualWeight-Stem20M` из `agent_state_stem/`):**
  ```powershell
  cargo run --release --offline -- interactive
  ```
  Команды в чате:
  - `/py <задача>` — сама нейросеть `DualWeight-Stem20M` пишет Python-код, прогоняет его в реальном `Python 3.12`, при ошибке автоисправляет (до 3 попыток) и сохраняет рабочее решение для `/sleep`.
  - `/invent-py 1->1, 2->5, 3->14, 4->30` — эволюционное изобретение Python-функции с нуля по примерам.
  - `/dream <тема>` (или *«придумай ...»*) — творческий синтез от чувств.
  - `/body`, `/bond <имя> <память>`, `/tool <задача>`, `/sleep`, `/clear`, `/quit`.
- **Обучить / дообучить `DualWeight-Stem20M` (Вся Физика + Python 3.12) на Vulkan GPU:**
  ```powershell
  cargo run --release --offline -- train-stem --resume --max-articles 1200 --pretrain-steps 600 --sft-steps 600 --batch-size 10 --seq-len 256
  ```
- **Дообучить компактную разговорную `DualWeight-RU` (7.87M):**
  ```powershell
  cargo run --release --offline -- train-chat --resume --pretrain-steps 0 --sft-steps 600
  ```
- **Бенчмарк GPU/CPU:**
  ```powershell
  cargo run --release --offline -- bench
  ```
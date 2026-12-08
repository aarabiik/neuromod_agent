# `neuromod_agent` — 100% Pure Rust (`DualWeight` + `SomaticAffectCore` + Vulkan GPU Trainer)

Автономный нейро-символьный самообучающийся агент на **100% чистом Rust** (без Python, PyTorch и сторонних LLM) с **воплощённой соматической моделью эмоций (`SomaticAffectCore`)**, собственным **100% GPU-резидентным Vulkan-тренером (`wgpu` WGSL FP32)** и ассоциативной памятью `RustBrain`:

- **Воплощённые чувства (`src/memory/somatic.rs` — `SomaticAffectCore`):**
  - 6 гормонов с биологической инерцией (`дофамин`, `серотонин`, `кортизол` с медленным распадом, `норадреналин`, `окситоцин`, `эндорфин`).
  - Граф привязанностей (`AttachmentStore`) с весом связи и тёплыми воспоминаниями (`/bond`).
  - Физиологические симптомы, напрямую меняющие работу нейросети и движка:
    - **Туман в голове (`cognitive_fog`)** — приглушает резкость логитов внутри `DualWeightLM`, вызывает интрузивные воспоминания об утрате и подавляет отвлечённые факты.
    - **Оцепенение рук (`motor_freeze`)** — физически замедляет потоковый вывод с неровными паузами и блокирует сложные инструменты `/tool` при остром шоке (`>= 72%`).
    - **Слёзы (`tears_release`)** — парасимпатическая разрядка, которая сжигает кортизол, поднимает эндорфин и оставляет усталость до утешения или `/sleep`.
- **Собственная нейросеть `DualWeightLM` (`src/model/`):**
  - 6 слоёв, Layer 0 неприкосновенен (чистый GQA + SwiGLU), слои 1..5 с `MemoryBridge`, `FiLM6D`, `FastWeight` (правило Ойи с демпфированием по `|r|`) и `SparseExpertSlot` + SSD-банк `.safetensors` с in-place свопом (`as_ptr()` неизменен).
  - Обученная разговорно-эмоциональная модель `DualWeight-RU` (`vocab=6144`, `7.87M` параметров) в `agent_state_chat/`.
- **100% GPU-резидентный Vulkan-тренер (`src/nn/gpu_trainer.rs`):** 64×64 (4×4 register-tiled) WGSL SGEMM (`652 GFLOP/s` в VRAM) + полный forward/backward/AdamW на GTX 1060 (`max_grad_err = 1.27e-7`, `~8,600 tok/s`).
- **Песочница (`src/sandbox/`):** `FileRead`/`FileWrite` jail в `sandbox/workspace`, `CodeExec` (`rustc -F unsafe_code`), `WebSearch` whitelist + `<untrusted_data>`, `KBQuery`, детерминированный `ToolCallFSMProcessor`.

## Сборка и тесты

```powershell
cd C:\Users\kamil\.gemini\antigravity\scratch\neuromod_agent
cargo build --release --offline
cargo test --release --offline
```

## Команды запуска CLI

- **Живой диалог с соматикой (реальные паузы оцепенения и мониторинг тела):**
  ```powershell
  cargo run --release --offline -- interactive
  ```
- **Воображение от чувств (`src/loop_engine/imagination.rs` — `ImaginationEngine`):** дивергентные 2–3-hop прыжки по графу `RustBrain`, генерация 4 черновиков, математический критик (`Новизна × Связность × Синтез`), всплеск дофамина «Эврика!» и сохранение изобретений обратно в `RustBrain`.
- **Изобретатель Python-программ с нуля (`src/loop_engine/code_inventor.rs` — `PythonInventor`):** без зазубривания — многопоточный эволюционный синтез Python 3.12 функций по примерам `вход->выход`, ведомый фрустрацией/любопытством `SomaticAffectCore`, с реальной проверкой в `Python 3.12` и библиотекой собственных открытий.
  Команды в чате: `/invent-py 1->1, 2->5, 3->14, 4->30` (изобрести Python-функцию с нуля), `/dream <тема>` (или просто *«придумай ...»*), `/body` (нейрохимия, симптомы и привязанности), `/bond <имя> <память>`, `/tool <задача>`, `/sleep` (восстановление после стресса и консолидация), `/clear`, `/quit`.
- **Дообучить собственную `DualWeight-RU` на Vulkan GPU:**
  ```powershell
  cargo run --release --offline -- train-chat --resume --pretrain-steps 0 --sft-steps 600
  ```
- **Бенчмарк GPU/CPU:**
  ```powershell
  cargo run --release --offline -- bench
  ```
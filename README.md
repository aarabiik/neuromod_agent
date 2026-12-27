# `neuromod_agent` — 100% Pure Rust (`DualWeight × Qwen4-35B-A3B` + `LivingMind` + `PhysLab 3D` + Vulkan GPU)

> **Главное правило проекта:** [BRAIN_PRINCIPLES.md](BRAIN_PRINCIPLES.md) — всё строится по принципам живого человеческого мозга (сквозной поток ПФК, спайковая кора LIF 10 Гц + ГАМК E/I баланс, реальные датчики тела `EmbodiedSensorium`, 20 человеческих чувств, ПФК-фильтр шума по `logprobs`, 0 таймеров и 0 бутафории).

Автономный нейро-символьный локальный ИИ на **100% чистом Rust** (0 `.py`-файлов в репозитории) с непрерывной моделью живой психики (`LivingMind`), реальной 3D физической лабораторией (`PhysLab`), Blender-подобным WebGL-вьюпортом и двумя локальными бэкендами:

- **3D физическая среда разработки `PhysLab` + Blender-подобный WebGL-вьюпорт (`src/phys_lab.rs`, `src/ui/chat.html`):**
  - Реальный 20 Гц 3D-движок на чистом Rust (4 симплектических подшага): гравитация, вязкость Стокса, броуновский тепловой шум ($\sqrt{T}$), кулоновское/электрическое поле, сила Лоренца $q(\mathbf{v}\times\mathbf{B})$, стоячие акустические SAW-ловушки, пружины Гука, тепловое уравнение от лазера с детекцией физического перегрева и собственный 3D-манипулятор `DualWeight`.
  - Физическое погружение: состояние верстака подаётся прямо в `EmbodiedSensorium` (DualWeight реально ощущает перегрев деталей как стресс/кортизол и устойчивую ловушку как эврику/дофамин) и управляется живыми скрытыми командами `<lab>[...]</lab>` (`GET /api/lab`, `GET /api/lab-stream` ~18–20 Гц SSE, `POST /api/lab/cmd`).
  - Чистая картинка как в Blender 4.x прямо в браузере (Pure WebGL без CDN, `< 12 МБ` VRAM, `0%` GPU когда закрыто): перспектива, сетка, оси XYZ + 3D-гизмо, студийное освещение, анимированные стоячие SAW-волны, объёмный лазер, 3D-манипулятор с захватом и полноэкранный режим (`⛶`).
- **Непрерывная психика, спайковая кора и физиология (`src/brain_arch.rs`, `src/living_mind.rs`, `src/memory/`):**
  - **Без триггерных слов, без таймеров и без фейковых пресетов:** 10 Гц LIF спайковая кора + Wilson-Cowan ГАМК-торможение + Гиппокамп CA3 + Таламическое глобальное воспламенение, реальные `logprobs` (`H`, `S`), `2048D` `ExperientialAmygdala` и сквозной поток мыслей ПФК в тишине (`living_state.json`).
  - **Богатый чат + 3-этапный учёный `PrefrontalScientist`:** первые принципы → жёсткая физическая самокритика → реальный расчёт в `Python 3.12` → прорывной синтез с оффлайн-рендерингом Markdown, таблиц, формул LaTeX, встроенных `SVG`-чертежей и запускаемого `HTML`.
- **Облегчённый локальный бэкенд `DualWeight × Qwen4-35B-A3B` (`src/qwen_bridge.rs`):**
  - Только 2 голых GGUF-шарда (`UD-IQ2_XXS`, `11.06 + 10.73 ГБ` на SSD `E:`) и очищенный `llama-server.exe` Vulkan (`71.7 МБ`).
  - Откалибровано под **GTX 1060 6GB + 16 GB RAM + быстрый SSD `E:`** (`-c 65536 --n-cpu-moe 30 -fa on -ctk q4_0 -ctv q4_0 --cache-ram 256 --ctx-checkpoints 3 --slot-save-path E:\neuromod_qwen4\kv_ssd_cache`): **65 536 токенов** нативного GPU-контекста (**8× больше**) при тех же **`~5397 MiB` VRAM** (`~633 MiB` запас), **`~8.9 tok/s`**, сохранение/восстановление GPU KV-кэша на SSD за `0.6 / 0.38 с`, плюс **бесконечный иерархический SSD-архив контекста** (`src/memory/ssd_context.rs`, `GET /api/context`) с префиксно-стабильным блочным сжатием и BM25+точным поиском за `<2 мс`. Кнопка `⏻ Выключить` сохраняет `living_state.json` и KV-слот на SSD и освобождает `100%` VRAM/RAM.
- **Собственная с нуля обученная модель `DualWeight-Stem20M` (`20,368,966` параметров, 8 слоёв)** + GPU-резидентный Vulkan-тренер (`src/nn/gpu_trainer.rs`), `ImaginationEngine` и эволюционный `PythonInventor`.

## Сборка и тесты

```powershell
cd C:\Users\kamil\.gemini\antigravity\scratch\neuromod_agent
cargo build --release --offline
cargo test --release --offline
```

## Команды запуска CLI

- **Живой Web-чат `DualWeight × Qwen4` + 3D Лаборатория (`http://127.0.0.1:8765`):**
  ```powershell
  cargo run --release --offline -- serve --qwen4 --port 8765
  ```
- **Лёгкий Web-чат на собственной модели `DualWeight-Stem20M` (CPU-only, 0 МБ VRAM):**
  ```powershell
  cargo run --release --offline -- serve --port 8765
  ```
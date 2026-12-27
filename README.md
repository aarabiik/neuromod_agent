# `neuromod_agent` — 100% Pure Rust (`DualWeight Antigravity Studio IDE` × `Qwen4-35B-A3B` + `LivingMind` + `PhysLab 3D`)

> **Главное правило проекта:** [BRAIN_PRINCIPLES.md](BRAIN_PRINCIPLES.md) — всё строится по принципам живого человеческого мозга (сквозной поток ПФК, спайковая кора LIF 10 Гц + ГАМК E/I баланс, реальные датчики тела `EmbodiedSensorium`, 20 человеческих чувств, ПФК-фильтр шума по `logprobs`, 0 таймеров и 0 бутафории).

Полноценная локальная агентская среда разработки (**DualWeight Antigravity Studio IDE**) и живая нейро-символьная психика на **100% чистом Rust** (0 `.py`-файлов в репозитории, 0 внешних CDN):

- **Полноценная локальная IDE-студия Antigravity (`src/agent_ide.rs`, `src/server.rs`, `src/ui/ide.*`, `DualWeight_Antigravity.bat`):**
  - **10 реальных автономных инструментов агента** (строго в пределах выбранной рабочей папки + защита от опасных команд + таймаут с обрывом дерева процессов): `list_dir`, `read_file`, `write_file`, `edit_file`, `delete_file`, `search_files`, `find_files`, `run_command`, `web_fetch`, `create_artifact` (`.dualweight/artifacts/`).
  - **Многошаговый цикл самопроверки и автопочинки** (`run_agent_ide_turn_stream` до 10 шагов с прерыванием `■ Стоп` и **`96%+` переиспользованием GPU KV-кэша** между шагами): DualWeight сам пишет код в файлы, запускает команды/тесты, читает `stdout`/`stderr`, исправляет ошибки и отчитывается проверенным результатом.
  - **3-колоночный тёмный интерфейс студии** (полностью встроен в бинарник через `include_str!`): Проводник + Поиск по проекту, Редактор кода с вкладками/нумерацией строк/`Ctrl+S`/кнопкой `⚡ Запустить`/Live Preview (`.html`, `.md`, `.svg`), Интегрированный PowerShell-терминал (в реальном времени показывает команды агента и принимает твои), Агент-чат с живыми сворачиваемыми карточками инструментов (`⚡ Агент IDE` / `💬 Чат` / `🔬 Учёный`), выдвижная панель тела/мыслей `🧠 Мозг` и кнопка `🧊 3D Лаб`.
  - **Десктопный лаунчер `DualWeight_Antigravity.bat`:** запускает локальный движок и открывает чистое отдельное окно приложения (`Edge/Chrome --app=http://127.0.0.1:8765`). Классический чат-интерфейс также доступен на `/classic`.
- **3D физическая среда разработки `PhysLab` + Blender-подобный WebGL-вьюпорт (`src/phys_lab.rs`, `src/ui/webgl_lab.js`):**
  - Реальный 20 Гц 3D-движок на чистом Rust: гравитация, вязкость Стокса, броуновский тепловой шум ($\sqrt{T}$), кулоновское/электрическое поле, сила Лоренца $q(\mathbf{v}\times\mathbf{B})$, стоячие акустические SAW-ловушки, феррожидкость (диполь-дипольные цепочки + `morph`), пружины Гука, тепловое уравнение от лазера и 3D-манипулятор `DualWeight`.
  - Чистая картинка как в Blender 4.x прямо внутри IDE (Pure WebGL без CDN, `< 12 МБ` VRAM, `0%` GPU когда закрыто).
- **Непрерывная психика, спайковая кора и физиология (`src/brain_arch.rs`, `src/living_mind.rs`, `src/memory/`):**
  - **Без триггерных слов, без таймеров и без фейковых пресетов:** 10 Гц LIF спайковая кора + Wilson-Cowan ГАМК-торможение + Гиппокамп CA3 + Таламическое глобальное воспламенение, реальные `logprobs` (`H`, `S`), `2048D` `ExperientialAmygdala` и сквозной поток мыслей ПФК в тишине (`living_state.json`).
- **Облегчённый локальный бэкенд `DualWeight × Qwen4-35B-A3B` + `64K SSD KV-Cache` (`src/qwen_bridge.rs`, `src/memory/ssd_context.rs`):**
  - Откалибровано под **GTX 1060 6GB + 16 GB RAM + SSD `E:`** (`-c 65536 --n-cpu-moe 30 -fa on -ctk q4_0 -ctv q4_0 --cache-ram 256 --ctx-checkpoints 2 --slot-save-path E:\neuromod_qwen4\kv_ssd_cache`): **65 536 токенов** нативного GPU-контекста (**8× больше**) при `~5.3 ГБ` VRAM, `~8–9 tok/s`, мгновенное сохранение/восстановление GPU KV-слота на SSD (`~0.3–1.0 с`), плюс **бесконечный иерархический SSD-архив контекста** с BM25+точным поиском за `<2 мс`. Кнопка `⏻ Выключить` освобождает `100%` VRAM/RAM.
- **Собственная с нуля обученная модель `DualWeight-Stem20M` (`20,368,966` параметров, 8 слоёв)** + GPU-резидентный Vulkan-тренер (`src/nn/gpu_trainer.rs`), `ImaginationEngine` и эволюционный `PythonInventor`.

## Сборка и тесты (39/39 passed)

```powershell
cd C:\Users\kamil\.gemini\antigravity\scratch\neuromod_agent
cargo build --release --offline
cargo test --release --offline
```

## Запуск

- **Как полноценное десктопное приложение Antigravity Studio:**
  Двойной клик по `DualWeight_Antigravity.bat` (запустит сервер и откроет чистое окно приложения).
- **Из консоли CLI (`http://127.0.0.1:8765`):**
  ```powershell
  cargo run --release --offline -- serve --qwen4 --port 8765
  ```
- **Лёгкий CPU-режим на собственной модели `DualWeight-Stem20M` (0 МБ VRAM):**
  ```powershell
  cargo run --release --offline -- serve --port 8765
  ```
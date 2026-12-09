//! 100% Pure-Rust All-Physics Corpus Fetcher & Offline Cache (Russian Wikipedia MediaWiki API).
//! Covers all 16 major branches of physics: classical & analytical mechanics, hydrodynamics,
//! acoustics, thermodynamics & statistical physics, electrodynamics, optics, special & general
//! relativity, quantum mechanics, QFT & Standard Model, particle & nuclear physics, atomic &
//! molecular physics, condensed matter & superconductivity, plasma physics, astrophysics &
//! cosmology, quantum information & quantum computing, and mathematical physics.

use crate::training::corpus::{clean_ru_text, MinedQa};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhysicsArticle {
    pub title: String,
    pub domain: String,
    pub text: String,
}

/// 24 Russian Wikipedia categories spanning the entirety of modern & classical physics.
pub const PHYSICS_CATEGORIES: &[(&str, &str)] = &[
    ("Механика", "Категория:Классическая механика"),
    ("Аналитическая механика", "Категория:Аналитическая механика"),
    ("Гидродинамика", "Категория:Гидродинамика"),
    ("Акустика", "Категория:Акустика"),
    ("Термодинамика", "Категория:Термодинамика"),
    ("Статистическая физика", "Категория:Статистическая физика"),
    ("Электродинамика", "Категория:Электродинамика"),
    ("Электромагнетизм", "Категория:Электромагнетизм"),
    ("Оптика", "Категория:Оптика"),
    ("Лазерная физика", "Категория:Лазерная физика"),
    ("СТО", "Категория:Специальная теория относительности"),
    ("ОТО", "Категория:Общая теория относительности"),
    ("Гравитация", "Категория:Гравитация"),
    ("Квантовая механика", "Категория:Квантовая механика"),
    ("Квантовая теория поля", "Категория:Квантовая теория поля"),
    ("Физика частиц", "Категория:Физика элементарных частиц"),
    ("Ядерная физика", "Категория:Ядерная физика"),
    ("Атомная физика", "Категория:Атомная физика"),
    ("Конденсированное состояние", "Категория:Физика конденсированного состояния"),
    ("Сверхпроводимость", "Категория:Сверхпроводимость"),
    ("Полупроводники", "Категория:Физика полупроводников"),
    ("Физика плазмы", "Категория:Физика плазмы"),
    ("Астрофизика", "Категория:Астрофизика"),
    ("Космология", "Категория:Космология"),
    ("Квантовые вычисления", "Категория:Квантовые вычисления"),
    ("Математическая физика", "Категория:Математическая физика"),
    ("Законы сохранения", "Категория:Законы сохранения"),
    ("Фундаментальные константы", "Категория:Фундаментальные физические постоянные"),
];

/// Core foundational articles always prioritized first across all branches of physics.
pub const GOLDEN_PHYSICS_TITLES: &[(&str, &str)] = &[
    // Classical & Analytical Mechanics
    ("Механика", "Физика"),
    ("Механика", "Классическая механика"),
    ("Механика", "Законы Ньютона"),
    ("Механика", "Закон всемирного тяготения"),
    ("Механика", "Закон сохранения энергии"),
    ("Механика", "Закон сохранения импульса"),
    ("Механика", "Закон сохранения момента импульса"),
    ("Механика", "Механика Лагранжа"),
    ("Механика", "Гамильтонова механика"),
    ("Механика", "Принцип наименьшего действия"),
    ("Механика", "Теорема Нётер"),
    ("Механика", "Гармонический осциллятор"),
    ("Механика", "Волновое уравнение"),
    ("Механика", "Уравнения Навье — Стокса"),
    ("Механика", "Уравнение Бернулли"),
    ("Механика", "Турбулентность"),
    ("Механика", "Законы Кеплера"),
    ("Механика", "Сила Кориолиса"),
    ("Механика", "Момент инерции"),
    ("Механика", "Резонанс"),
    // Thermodynamics & Statistical Physics
    ("Термодинамика", "Термодинамика"),
    ("Термодинамика", "Первое начало термодинамики"),
    ("Термодинамика", "Второе начало термодинамики"),
    ("Термодинамика", "Третье начало термодинамики"),
    ("Термодинамика", "Энтропия"),
    ("Термодинамика", "Цикл Карно"),
    ("Термодинамика", "Уравнение состояния идеального газа"),
    ("Термодинамика", "Статистическая физика"),
    ("Термодинамика", "Распределение Больцмана"),
    ("Термодинамика", "Распределение Максвелла"),
    ("Термодинамика", "Распределение Ферми — Дирака"),
    ("Термодинамика", "Распределение Бозе — Эйнштейна"),
    ("Термодинамика", "Фазовый переход"),
    ("Термодинамика", "Броуновское движение"),
    ("Термодинамика", "Закон Стефана — Больцмана"),
    ("Термодинамика", "Закон излучения Планка"),
    ("Термодинамика", "Свободная энергия Гельмгольца"),
    ("Термодинамика", "Энергия Гиббса"),
    // Electrodynamics & Optics
    ("Электродинамика", "Электродинамика"),
    ("Электродинамика", "Уравнения Максвелла"),
    ("Электродинамика", "Закон Кулона"),
    ("Электродинамика", "Сила Лоренца"),
    ("Электродинамика", "Электромагнитная индукция"),
    ("Электродинамика", "Электромагнитное излучение"),
    ("Электродинамика", "Закон Ома"),
    ("Электродинамика", "Правила Кирхгофа"),
    ("Электродинамика", "Закон Био — Савара — Лапласа"),
    ("Электродинамика", "Теорема Гаусса"),
    ("Электродинамика", "Вектор Пойнтинга"),
    ("Оптика", "Оптика"),
    ("Оптика", "Интерференция волн"),
    ("Оптика", "Дифракция"),
    ("Оптика", "Поляризация волн"),
    ("Оптика", "Закон Снеллиуса"),
    ("Оптика", "Лазер"),
    ("Оптика", "Фотоэффект"),
    ("Оптика", "Эффект Комптона"),
    ("Оптика", "Эффект Доплера"),
    // Relativity (SR & GR)
    ("СТО", "Специальная теория относительности"),
    ("СТО", "Преобразования Лоренца"),
    ("СТО", "Эквивалентность массы и энергии"),
    ("СТО", "Пространство Минковского"),
    ("СТО", "Скорость света"),
    ("СТО", "Релятивистское замедление времени"),
    ("ОТО", "Общая теория относительности"),
    ("ОТО", "Уравнения Эйнштейна"),
    ("ОТО", "Гравитация"),
    ("ОТО", "Принцип эквивалентности сил гравитации и инерции"),
    ("ОТО", "Метрика Шварцшильда"),
    ("ОТО", "Чёрная дыра"),
    ("ОТО", "Излучение Хокинга"),
    ("ОТО", "Гравитационные волны"),
    ("ОТО", "Гравитационное линзирование"),
    // Quantum Mechanics
    ("Квантовая механика", "Квантовая механика"),
    ("Квантовая механика", "Уравнение Шрёдингера"),
    ("Квантовая механика", "Волновая функция"),
    ("Квантовая механика", "Принцип неопределённости"),
    ("Квантовая механика", "Корпускулярно-волновой дуализм"),
    ("Квантовая механика", "Волны де Бройля"),
    ("Квантовая механика", "Квантовая суперпозиция"),
    ("Квантовая механика", "Квантовая запутанность"),
    ("Квантовая механика", "Туннельный эффект"),
    ("Квантовая механика", "Квантовая декогеренция"),
    ("Квантовая механика", "Принцип запрета Паули"),
    ("Квантовая механика", "Спин"),
    ("Квантовая механика", "Уравнение Дирака"),
    ("Квантовая механика", "Интеграл по траекториям"),
    ("Квантовая механика", "Теорема Белла"),
    ("Квантовая механика", "Квантовый гармонический осциллятор"),
    ("Квантовая механика", "Эффект Ааронова — Бома"),
    ("Квантовая механика", "Эффект Казимира"),
    ("Квантовая механика", "Опыт Штерна — Герлаха"),
    ("Квантовая механика", "Двухщелевой опыт"),
    // QFT, Standard Model, Particle & Nuclear Physics
    ("Квантовая теория поля", "Квантовая теория поля"),
    ("Квантовая теория поля", "Стандартная модель"),
    ("Квантовая теория поля", "Квантовая электродинамика"),
    ("Квантовая теория поля", "Квантовая хромодинамика"),
    ("Квантовая теория поля", "Механизм Хиггса"),
    ("Квантовая теория поля", "Бозон Хиггса"),
    ("Квантовая теория поля", "Диаграммы Фейнмана"),
    ("Квантовая теория поля", "Перенормировка"),
    ("Квантовая теория поля", "Калибровочная инвариантность"),
    ("Квантовая теория поля", "Спонтанное нарушение симметрии"),
    ("Физика частиц", "Элементарная частица"),
    ("Физика частиц", "Кварк"),
    ("Физика частиц", "Лептоны"),
    ("Физика частиц", "Фотон"),
    ("Физика частиц", "Электрон"),
    ("Физика частиц", "Нейтрино"),
    ("Физика частиц", "Глюон"),
    ("Физика частиц", "Бозон"),
    ("Физика частиц", "Фермион"),
    ("Физика частиц", "Антиматерия"),
    ("Физика частиц", "Сильное взаимодействие"),
    ("Физика частиц", "Слабое взаимодействие"),
    ("Ядерная физика", "Ядерная физика"),
    ("Ядерная физика", "Атомное ядро"),
    ("Ядерная физика", "Радиоактивный распад"),
    ("Ядерная физика", "Деление ядра"),
    ("Ядерная физика", "Термоядерная реакция"),
    ("Ядерная физика", "Дефект массы"),
    // Atomic, Condensed Matter, Superconductivity, Plasma
    ("Атомная физика", "Атом"),
    ("Атомная физика", "Атом водорода"),
    ("Атомная физика", "Эффект Зеемана"),
    ("Атомная физика", "Конденсат Бозе — Эйнштейна"),
    ("Конденсированное состояние", "Физика конденсированного состояния"),
    ("Конденсированное состояние", "Физика твёрдого тела"),
    ("Конденсированное состояние", "Зонная теория"),
    ("Конденсированное состояние", "Полупроводник"),
    ("Конденсированное состояние", "Фонон"),
    ("Конденсированное состояние", "Ферромагнетизм"),
    ("Конденсированное состояние", "Квантовый эффект Холла"),
    ("Конденсированное состояние", "Топологический изолятор"),
    ("Конденсированное состояние", "Графен"),
    ("Сверхпроводимость", "Сверхпроводимость"),
    ("Сверхпроводимость", "Теория БКШ"),
    ("Сверхпроводимость", "Эффект Мейснера"),
    ("Сверхпроводимость", "Эффект Джозефсона"),
    ("Сверхпроводимость", "Сверхтекучесть"),
    ("Физика плазмы", "Плазма"),
    ("Физика плазмы", "Токамак"),
    ("Физика плазмы", "Управляемый термоядерный синтез"),
    // Astrophysics & Cosmology
    ("Астрофизика", "Астрофизика"),
    ("Астрофизика", "Космология"),
    ("Астрофизика", "Большой взрыв"),
    ("Астрофизика", "Реликтовое излучение"),
    ("Астрофизика", "Тёмная материя"),
    ("Астрофизика", "Тёмная энергия"),
    ("Астрофизика", "Нейтронная звезда"),
    ("Астрофизика", "Сверхновая звезда"),
    ("Астрофизика", "Закон Хаббла"),
    ("Астрофизика", "Инфляционная модель Вселенной"),
    // Quantum Computing & Information
    ("Квантовые вычисления", "Квантовый компьютер"),
    ("Квантовые вычисления", "Кубит"),
    ("Квантовые вычисления", "Квантовый вентиль"),
    ("Квантовые вычисления", "Квантовый алгоритм"),
    ("Квантовые вычисления", "Алгоритм Шора"),
    ("Квантовые вычисления", "Алгоритм Гровера"),
    ("Квантовые вычисления", "Квантовая коррекция ошибок"),
    ("Квантовые вычисления", "Квантовая телепортация"),
    ("Квантовые вычисления", "Квантовая криптография"),
    ("Квантовые вычисления", "Сфера Блоха"),
    ("Квантовые вычисления", "Трансмон"),
    ("Квантовые вычисления", "Топологический квантовый компьютер"),
    // Constants & Mathematical Physics
    ("Фундаментальные константы", "Постоянная Планка"),
    ("Фундаментальные константы", "Гравитационная постоянная"),
    ("Фундаментальные константы", "Постоянная Больцмана"),
    ("Фундаментальные константы", "Постоянная тонкой структуры"),
    ("Математическая физика", "Уравнения математической физики"),
    ("Математическая физика", "Теория хаоса"),
    ("Математическая физика", "Солитон"),
];

/// Strip Wikipedia trailing reference/navigation sections and tidy formatting.
pub fn clean_wiki_article_text(raw: &str) -> String {
    let mut kept_lines = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("==") && trimmed.ends_with("==") {
            let hdr = trimmed.trim_matches('=').trim().to_lowercase();
            if matches!(
                hdr.as_str(),
                "см. также"
                    | "примечания"
                    | "литература"
                    | "ссылки"
                    | "источники"
                    | "библиография"
                    | "внешние ссылки"
                    | "дополнительная литература"
                    | "галерея"
            ) {
                break;
            }
            continue;
        }
        if trimmed.len() < 35 {
            continue;
        }
        let cleaned = clean_ru_text(trimmed);
        if cleaned.chars().count() >= 45
            && !cleaned.contains("http://")
            && !cleaned.contains("https://")
            && !cleaned.contains("{{")
        {
            kept_lines.push(cleaned);
        }
    }
    kept_lines.join("\n")
}

/// Load already cached Physics articles from local JSONL file (100% offline).
pub fn load_cached_physics_articles(cache_path: &Path) -> Vec<PhysicsArticle> {
    let Ok(file) = fs::File::open(cache_path) else {
        return Vec::new();
    };
    let reader = BufReader::new(file);
    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for line in reader.lines().map_while(Result::ok) {
        if let Ok(art) = serde_json::from_str::<PhysicsArticle>(&line) {
            if !art.text.is_empty() && seen.insert(art.title.clone()) {
                out.push(art);
            }
        }
    }
    out
}

fn fetch_category_members(
    agent: &ureq::Agent,
    category: &str,
    limit: usize,
) -> Result<Vec<String>, String> {
    let resp = agent
        .get("https://ru.wikipedia.org/w/api.php")
        .set("User-Agent", "NeuromodAgentPhysics/0.3 (https://github.com/aarabiik/neuromod_agent)")
        .query("action", "query")
        .query("list", "categorymembers")
        .query("cmtitle", category)
        .query("cmtype", "page")
        .query("cmnamespace", "0")
        .query("cmlimit", &limit.min(500).to_string())
        .query("format", "json")
        .call()
        .map_err(|e| format!("Category fetch failed ({category}): {e}"))?;
    let body = resp.into_string().map_err(|e| e.to_string())?;
    let v: Value = serde_json::from_str(&body).map_err(|e| e.to_string())?;
    let mut titles = Vec::new();
    if let Some(arr) = v
        .get("query")
        .and_then(|q| q.get("categorymembers"))
        .and_then(|a| a.as_array())
    {
        for item in arr {
            if let Some(t) = item.get("title").and_then(|x| x.as_str()) {
                if !t.contains(':') && !t.starts_with("Список ") {
                    titles.push(t.to_string());
                }
            }
        }
    }
    Ok(titles)
}

fn fetch_extracts_batch(
    agent: &ureq::Agent,
    titles: &[String],
) -> Result<Vec<(String, String)>, String> {
    // MediaWiki full-text prop=extracts returns 1 page per response and paginates via `excontinue`.
    // Follow `excontinue` across the whole batch (plus intro fallback if full text is huge) to get EVERY article!
    let joined = titles.join("|");
    let mut out: Vec<(String, String)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut excontinue: Option<String> = None;

    for _hop in 0..(titles.len() + 2) {
        let mut req = agent
            .get("https://ru.wikipedia.org/w/api.php")
            .set("User-Agent", "NeuromodAgentPhysics/0.3 (https://github.com/aarabiik/neuromod_agent)")
            .query("action", "query")
            .query("prop", "extracts")
            .query("explaintext", "1")
            .query("redirects", "1")
            .query("exlimit", "max")
            .query("exchars", "9000")
            .query("titles", &joined)
            .query("format", "json");
        if let Some(ec) = &excontinue {
            req = req.query("excontinue", ec);
        }
        let resp = req.call().map_err(|e| format!("Batch extract failed: {e}"))?;
        let body = resp.into_string().map_err(|e| e.to_string())?;
        let v: Value = serde_json::from_str(&body).map_err(|e| e.to_string())?;
        if let Some(pages) = v
            .get("query")
            .and_then(|q| q.get("pages"))
            .and_then(|p| p.as_object())
        {
            for (_pid, page) in pages {
                let title = page.get("title").and_then(|x| x.as_str()).unwrap_or("").trim();
                let extract = page.get("extract").and_then(|x| x.as_str()).unwrap_or("");
                if !title.is_empty() && extract.len() >= 180 && !seen.contains(title) {
                    let cleaned = clean_wiki_article_text(extract);
                    if cleaned.len() >= 160 {
                        seen.insert(title.to_string());
                        out.push((title.to_string(), cleaned));
                    }
                }
            }
        }
        let next_ec = v
            .get("continue")
            .and_then(|c| c.get("excontinue"))
            .and_then(|x| {
                x.as_i64()
                    .map(|n| n.to_string())
                    .or_else(|| x.as_str().map(|s| s.to_string()))
            });
        match next_ec {
            Some(ec) => {
                excontinue = Some(ec);
                std::thread::sleep(Duration::from_millis(25));
            }
            None => break,
        }
    }
    Ok(out)
}

/// Fetch full Russian Wikipedia articles across all physics branches, appending incrementally to `cache_path`.
/// Resilient to flaky internet: preserves all downloaded articles even if the network drops mid-run.
pub fn fetch_all_physics_wikipedia(
    cache_path: &Path,
    target_articles: usize,
    per_category_limit: usize,
) -> Vec<PhysicsArticle> {
    if let Some(parent) = cache_path.parent() {
        let _ = fs::create_dir_all(parent);
    }

    let mut existing = load_cached_physics_articles(cache_path);
    let mut have_titles: HashSet<String> = existing.iter().map(|a| a.title.clone()).collect();
    if existing.len() >= target_articles {
        println!(
            "  [PhysicsWiki] Using offline cache: {} full physics articles ({})",
            existing.len(),
            cache_path.display()
        );
        return existing;
    }

    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(8))
        .timeout_read(Duration::from_secs(14))
        .timeout_write(Duration::from_secs(8))
        .build();

    // 1. Collect ordered candidate titles: golden core first, then all 28 physics categories
    let mut queued: Vec<(String, String)> = Vec::new();
    let mut queued_set: HashSet<String> = have_titles.clone();

    for &(domain, title) in GOLDEN_PHYSICS_TITLES {
        if queued_set.insert(title.to_string()) {
            queued.push((domain.to_string(), title.to_string()));
        }
    }

    let mut cat_errors = 0usize;
    for &(domain, cat) in PHYSICS_CATEGORIES {
        if queued.len() + existing.len() >= target_articles + 200 {
            break;
        }
        match fetch_category_members(&agent, cat, per_category_limit) {
            Ok(members) => {
                cat_errors = 0;
                for t in members {
                    if queued_set.insert(t.clone()) {
                        queued.push((domain.to_string(), t));
                    }
                }
            }
            Err(e) => {
                cat_errors += 1;
                eprintln!("  [PhysicsWiki] Warning: {e}");
                if cat_errors >= 4 {
                    eprintln!("  [PhysicsWiki] Network appears offline; proceeding with cached/queued titles.");
                    break;
                }
            }
        }
        std::thread::sleep(Duration::from_millis(40));
    }

    let need = target_articles.saturating_sub(existing.len());
    if queued.len() > need {
        queued.truncate(need);
    }
    if queued.is_empty() {
        return existing;
    }

    println!(
        "  [PhysicsWiki] Fetching {} missing full physics articles (cached={}) in batches of 15...",
        queued.len(),
        existing.len()
    );

    let Ok(mut file) = OpenOptions::new().create(true).append(true).open(cache_path) else {
        return existing;
    };

    let mut title_to_domain: HashMap<String, String> = HashMap::new();
    for (dom, t) in &queued {
        title_to_domain.insert(t.clone(), dom.clone());
    }

    let mut consecutive_fails = 0usize;
    let mut newly_added = 0usize;
    for (chunk_idx, chunk) in queued.chunks(15).enumerate() {
        let batch_titles: Vec<String> = chunk.iter().map(|(_, t)| t.clone()).collect();
        let fallback_domain = chunk[0].0.clone();
        match fetch_extracts_batch(&agent, &batch_titles) {
            Ok(items) => {
                consecutive_fails = 0;
                for (title, text) in items {
                    if !have_titles.insert(title.clone()) {
                        continue;
                    }
                    let domain = title_to_domain
                        .get(&title)
                        .cloned()
                        .unwrap_or_else(|| fallback_domain.clone());
                    let art = PhysicsArticle { title, domain, text };
                    if let Ok(line) = serde_json::to_string(&art) {
                        let _ = writeln!(file, "{line}");
                    }
                    existing.push(art);
                    newly_added += 1;
                }
                let _ = file.flush();
                if (chunk_idx + 1) % 10 == 0 || existing.len() >= target_articles {
                    println!(
                        "    [PhysicsWiki] progress: {} total articles (+{} new)",
                        existing.len(),
                        newly_added
                    );
                }
            }
            Err(e) => {
                consecutive_fails += 1;
                eprintln!("  [PhysicsWiki] Batch {} error: {e}", chunk_idx + 1);
                if consecutive_fails >= 4 {
                    eprintln!("  [PhysicsWiki] Stopping fetch after 4 consecutive errors; keeping {} cached articles.", existing.len());
                    break;
                }
                std::thread::sleep(Duration::from_millis(500));
            }
        }
        std::thread::sleep(Duration::from_millis(60));
    }

    let total_mb = existing.iter().map(|a| a.text.len()).sum::<usize>() as f64 / (1024.0 * 1024.0);
    println!(
        "  [PhysicsWiki] Ready: {} full physics articles ({:.2} MB clean Russian physics text)",
        existing.len(),
        total_mb
    );
    existing
}

/// Split full physics articles into training-ready paragraphs with explicit domain headers.
pub fn physics_articles_to_paragraphs(articles: &[PhysicsArticle]) -> Vec<String> {
    let mut out = Vec::with_capacity(articles.len() * 6);
    for art in articles {
        for (idx, para) in art.text.lines().enumerate() {
            let p = para.trim();
            let n = p.chars().count();
            if !(65..=1400).contains(&n) {
                continue;
            }
            if idx == 0 {
                out.push(format!("[Физика / {}: {}] {}", art.domain, art.title, p));
            } else {
                out.push(format!("[{}] {}", art.title, p));
            }
        }
    }
    out
}

/// Extract high-precision Physics Q&A pairs from article lead paragraphs for SFT and RustBrain KB.
pub fn physics_articles_to_qa(articles: &[PhysicsArticle]) -> Vec<MinedQa> {
    let mut out = Vec::with_capacity(articles.len());
    for art in articles {
        let Some(first_para) = art.text.lines().next() else {
            continue;
        };
        let p = first_para.trim();
        if p.chars().count() < 60 {
            continue;
        }
        // Take up to 2 crisp sentences (max ~320 chars) for clean SFT/RAG answers
        let mut cut = p.len();
        let mut sents = 0usize;
        for (i, ch) in p.char_indices() {
            let next = i + ch.len_utf8();
            if matches!(ch, '.' | '!' | '?') && next >= 55 {
                let at_end = next >= p.len() || p.as_bytes()[next] == b' ';
                if at_end {
                    cut = next;
                    sents += 1;
                    if sents >= 2 || next >= 300 {
                        break;
                    }
                }
            }
            if next >= 360 && sents >= 1 {
                break;
            }
        }
        let answer = p[..cut].trim().to_string();
        if answer.chars().count() >= 45 {
            out.push(MinedQa {
                term: art.title.clone(),
                answer,
                passage: p.chars().take(480).collect(),
            });
        }
    }
    out
}
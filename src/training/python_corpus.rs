//! 100% Pure-Rust Python 3.12 Stdlib Corpus Loader, Structured Python SFT Dataset,
//! and Real Isolated Python 3.12 Execution Verifier (`python -I -S`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct PythonSftPair {
    pub prompt: String,
    pub answer: String,
    pub verify_assert: Option<String>,
}

#[derive(Debug, Clone)]
pub struct PythonVerifyResult {
    pub ok: bool,
    pub stdout: String,
    pub stderr: String,
    pub elapsed_ms: f64,
    pub python_found: bool,
}

/// Discover local Python 3.12 `Lib/` directory without any external dependencies.
pub fn default_python_stdlib_dir() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(profile) = std::env::var("USERPROFILE") {
        for ver in ["Python312", "Python313", "Python311", "Python310"] {
            candidates.push(PathBuf::from(&profile).join("AppData\\Local\\Programs\\Python").join(ver).join("Lib"));
        }
    }
    candidates.push(PathBuf::from(r"C:\Python312\Lib"));
    candidates.push(PathBuf::from("/usr/lib/python3.12"));
    for c in candidates {
        if c.is_dir() {
            return Some(c);
        }
    }
    None
}

/// Discover local Python executable (`python` / Python312).
pub fn find_python_exe() -> Option<String> {
    let mut candidates = vec!["python".to_string(), "python3".to_string()];
    if let Ok(profile) = std::env::var("USERPROFILE") {
        for ver in ["Python312", "Python313", "Python311"] {
            candidates.push(
                PathBuf::from(&profile)
                    .join("AppData\\Local\\Programs\\Python")
                    .join(ver)
                    .join("python.exe")
                    .to_string_lossy()
                    .to_string(),
            );
        }
    }
    for cand in candidates {
        if let Ok(out) = Command::new(&cand)
            .args(["-I", "-S", "-c", "print(1)"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .output()
        {
            if out.status.success() {
                return Some(cand);
            }
        }
    }
    None
}

fn should_skip_py_path(path: &Path) -> bool {
    let s = path.to_string_lossy().to_lowercase();
    for bad in [
        "\\test\\", "/test/", "\\tests\\", "/tests/", "site-packages", "idlelib", "tkinter",
        "turtledemo", "encodings", "pydoc_data", "__pycache__", "lib2to3", "ensurepip",
        "venv", "distutils", "unittest",
    ] {
        if s.contains(bad) {
            return true;
        }
    }
    false
}

fn collect_py_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    for entry in rd.flatten() {
        let p = entry.path();
        if should_skip_py_path(&p) {
            continue;
        }
        if p.is_dir() {
            collect_py_files(&p, out);
        } else if p.extension().and_then(|e| e.to_str()) == Some("py") {
            if let Ok(meta) = entry.metadata() {
                let len = meta.len();
                if (300..=180_000).contains(&len) {
                    out.push(p);
                }
            }
        }
    }
}

/// Extract clean, well-indented Python `def` / `class` chunks from a real `.py` source file.
fn extract_clean_py_chunks(module_name: &str, src: &str, out: &mut Vec<String>, max_per_file: usize) {
    let lines: Vec<&str> = src.lines().collect();
    let mut i = 0usize;
    let mut emitted = 0usize;
    while i < lines.len() && emitted < max_per_file {
        let line = lines[i];
        let trimmed = line.trim_start();
        let is_top_def = (line.starts_with("def ") || line.starts_with("class "))
            && !trimmed.starts_with("def _test")
            && !trimmed.contains("copyright");
        if !is_top_def {
            i += 1;
            continue;
        }
        let mut block = String::with_capacity(640);
        block.push_str(&format!("# python stdlib: {module_name}\n"));
        block.push_str(line.trim_end());
        block.push('\n');
        let mut j = i + 1;
        let mut code_lines = 1usize;
        let mut in_docstring = false;
        while j < lines.len() && block.len() < 1100 && code_lines < 36 {
            let l = lines[j];
            // Stop when next top-level statement starts
            if !l.is_empty() && !l.starts_with(' ') && !l.starts_with('\t') && !l.starts_with('#') {
                break;
            }
            let lt = l.trim();
            // Skip oversized multiline docstrings to maximize actual Python logic density
            if lt.starts_with("\"\"\"") || lt.starts_with("'''") {
                let delim = if lt.starts_with("\"\"\"") { "\"\"\"" } else { "'''" };
                let rest = &lt[3..];
                if !rest.contains(delim) {
                    in_docstring = !in_docstring;
                }
                j += 1;
                continue;
            }
            if in_docstring {
                if lt.contains("\"\"\"") || lt.contains("'''") {
                    in_docstring = false;
                }
                j += 1;
                continue;
            }
            if lt.is_empty() || lt.starts_with('#') {
                j += 1;
                continue;
            }
            // Normalize tabs to 4 spaces
            let norm = l.replace('\t', "    ");
            block.push_str(norm.trim_end());
            block.push('\n');
            code_lines += 1;
            j += 1;
        }
        if code_lines >= 4 && block.len() >= 110 {
            out.push(block.trim_end().to_string());
            emitted += 1;
        }
        i = j.max(i + 1);
    }
}

/// Load real Python 3.12 stdlib functions & classes for pretraining `DualWeightLM` on genuine Python syntax.
pub fn load_python_stdlib_chunks(stdlib_dir: &Path, max_chunks: usize) -> Vec<String> {
    let mut files = Vec::new();
    collect_py_files(stdlib_dir, &mut files);
    files.sort();
    let mut chunks = Vec::with_capacity(max_chunks.min(8_000));
    for f in &files {
        if chunks.len() >= max_chunks {
            break;
        }
        let Ok(src) = fs::read_to_string(f) else { continue };
        let mod_name = f.file_stem().and_then(|s| s.to_str()).unwrap_or("stdlib");
        extract_clean_py_chunks(mod_name, &src, &mut chunks, 24);
    }
    chunks.truncate(max_chunks);
    chunks
}

/// Extract Python code from a model reply (supports ```python ... ``` fences or raw `def `/`import ` blocks).
pub fn extract_python_code(reply: &str) -> Option<String> {
    if let Some(start) = reply.find("```python") {
        let rest = &reply[start + "```python".len()..];
        let body = rest.split("```").next().unwrap_or(rest).trim();
        if !body.is_empty() {
            return Some(body.to_string());
        }
    }
    if let Some(start) = reply.find("```") {
        let rest = &reply[start + 3..];
        let rest = rest.trim_start_matches("py").trim_start_matches('\n');
        let body = rest.split("```").next().unwrap_or(rest).trim();
        if body.contains("def ") || body.contains("return ") || body.contains("print(") {
            return Some(body.to_string());
        }
    }
    // Fallback: collect lines starting from first `import ` / `def ` / `class `
    let lines: Vec<&str> = reply.lines().collect();
    if let Some(idx) = lines.iter().position(|l| {
        let t = l.trim_start();
        t.starts_with("def ") || t.starts_with("import ") || t.starts_with("from ") || t.starts_with("class ")
    }) {
        let mut out = Vec::new();
        for &l in &lines[idx..] {
            if l.trim().is_empty() && !out.is_empty() {
                out.push(l);
                continue;
            }
            // Stop at plain Russian prose after code
            let has_cyr = l.chars().any(|c| matches!(c, 'А'..='Я' | 'а'..='я' | 'Ё' | 'ё'));
            if has_cyr && !l.trim_start().starts_with('#') && !l.contains('"') && !l.contains('\'') {
                break;
            }
            out.push(l);
        }
        let joined = out.join("\n").trim().to_string();
        if !joined.is_empty() {
            return Some(joined);
        }
    }
    None
}

/// Execute and verify a Python snippet inside isolated `python -I -S` with strict timeout and safety checks.
pub fn verify_python_code(code: &str, test_harness: Option<&str>, timeout_ms: u64) -> PythonVerifyResult {
    let t0 = Instant::now();
    // Reject dangerous system/network/file operations during autonomous verification
    let lc = code.to_lowercase();
    for banned in [
        "import os", "import sys", "import subprocess", "import shutil", "import socket",
        "import urllib", "import http", "__import__", "open(", "eval(", "exec(", "ctypes",
    ] {
        if lc.contains(banned) {
            return PythonVerifyResult {
                ok: false,
                stdout: String::new(),
                stderr: format!("Safety block: disallowed construct `{banned}` in sandboxed verification"),
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                python_found: true,
            };
        }
    }

    let Some(py) = find_python_exe() else {
        return PythonVerifyResult {
            ok: false,
            stdout: String::new(),
            stderr: "Python executable not found".to_string(),
            elapsed_ms: 0.0,
            python_found: false,
        };
    };

    let full_script = match test_harness {
        Some(h) if !h.trim().is_empty() => format!("{code}\n\n{h}\nprint('PY_VERIFY_OK')\n"),
        _ => format!("{code}\nprint('PY_VERIFY_OK')\n"),
    };

    let mut child = match Command::new(&py)
        .args(["-I", "-S", "-c", &full_script])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            return PythonVerifyResult {
                ok: false,
                stdout: String::new(),
                stderr: format!("Spawn error: {e}"),
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                python_found: true,
            };
        }
    };

    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return PythonVerifyResult {
                        ok: false,
                        stdout: String::new(),
                        stderr: format!("TimeoutError: execution exceeded {timeout_ms} ms"),
                        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        python_found: true,
                    };
                }
                std::thread::sleep(Duration::from_millis(8));
            }
            Err(e) => {
                return PythonVerifyResult {
                    ok: false,
                    stdout: String::new(),
                    stderr: format!("Wait error: {e}"),
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    python_found: true,
                };
            }
        }
    }

    let out = match child.wait_with_output() {
        Ok(o) => o,
        Err(e) => {
            return PythonVerifyResult {
                ok: false,
                stdout: String::new(),
                stderr: format!("Output read error: {e}"),
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                python_found: true,
            };
        }
    };
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
    let ok = out.status.success() && stdout.contains("PY_VERIFY_OK");
    PythonVerifyResult {
        ok,
        stdout,
        stderr,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        python_found: true,
    }
}

/// Curated, verified Russian -> Python 3.12 instruction dataset covering algorithms,
/// data structures, OOP, Python idioms, numerical methods, and quantum simulation.
pub fn curated_python_sft() -> Vec<PythonSftPair> {
    vec![
        PythonSftPair {
            prompt: "Напиши на Python функцию факториала числа n".into(),
            answer: "```python\ndef factorial(n):\n    res = 1\n    for k in range(2, n + 1):\n        res *= k\n    return res\n```\nИтеративный факториал работает за O(n) и не переполняет стек вызовов.".into(),
            verify_assert: Some("assert factorial(0) == 1 and factorial(5) == 120".into()),
        },
        PythonSftPair {
            prompt: "Напиши на Python функцию для n-го числа Фибоначчи".into(),
            answer: "```python\ndef fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```\nЛинейный цикл за O(n) по времени и O(1) по памяти.".into(),
            verify_assert: Some("assert fib(0) == 0 and fib(1) == 1 and fib(10) == 55".into()),
        },
        PythonSftPair {
            prompt: "Напиши на Python проверку простого числа is_prime(n)".into(),
            answer: "```python\ndef is_prime(n):\n    if n < 2:\n        return False\n    d = 2\n    while d * d <= n:\n        if n % d == 0:\n            return False\n        d += 1\n    return True\n```\nПроверяем делители только до квадратного корня из n, сложность O(sqrt(n)).".into(),
            verify_assert: Some("assert not is_prime(1) and is_prime(2) and is_prime(97) and not is_prime(91)".into()),
        },
        PythonSftPair {
            prompt: "Напиши на Python решето Эратосфена до числа n".into(),
            answer: "```python\ndef sieve(n):\n    if n < 2:\n        return []\n    is_p = [True] * (n + 1)\n    is_p[0] = is_p[1] = False\n    p = 2\n    while p * p <= n:\n        if is_p[p]:\n            for m in range(p * p, n + 1, p):\n                is_p[m] = False\n        p += 1\n    return [i for i, ok in enumerate(is_p) if ok]\n```\nВычеркивает кратные начиная с p*p за O(n log log n).".into(),
            verify_assert: Some("assert sieve(20) == [2, 3, 5, 7, 11, 13, 17, 19]".into()),
        },
        PythonSftPair {
            prompt: "Напиши на Python бинарный поиск в отсортированном списке".into(),
            answer: "```python\ndef binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```\nНа каждом шаге отбрасываем половину диапазона, сложность O(log n).".into(),
            verify_assert: Some("assert binary_search([1, 3, 5, 7, 9], 7) == 3 and binary_search([1, 3, 5], 4) == -1".into()),
        },
        PythonSftPair {
            prompt: "Напиши на Python быструю сортировку quicksort".into(),
            answer: "```python\ndef quicksort(arr):\n    if len(arr) <= 1:\n        return list(arr)\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    mid = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + mid + quicksort(right)\n```\nРазделение на три части обрабатывает дубликаты, среднее время O(n log n).".into(),
            verify_assert: Some("assert quicksort([5, 2, 9, 1, 5, 6]) == [1, 2, 5, 5, 6, 9]".into()),
        },
        PythonSftPair {
            prompt: "Напиши на Python сортировку слиянием mergesort".into(),
            answer: "```python\ndef mergesort(arr):\n    if len(arr) <= 1:\n        return list(arr)\n    m = len(arr) // 2\n    a = mergesort(arr[:m])\n    b = mergesort(arr[m:])\n    out = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n            out.append(b[j]); j += 1\n    return out + a[i:] + b[j:]\n```\nУстойчивая сортировка с гарантированной сложностью O(n log n).".into(),
            verify_assert: Some("assert mergesort([4, 1, 3, 2, 0]) == [0, 1, 2, 3, 4]".into()),
        },
        PythonSftPair {
            prompt: "Напиши на Python алгоритм Евклида для НОД и НОК".into(),
            answer: "```python\ndef gcd(a, b):\n    a, b = abs(a), abs(b)\n    while b:\n        a, b = b, a % b\n    return a\n\ndef lcm(a, b):\n    return 0 if a == 0 or b == 0 else abs(a * b) // gcd(a, b)\n```\nАлгоритм Евклида находит наибольший общий делитель за O(log min(a, b)).".into(),
            verify_assert: Some("assert gcd(48, 18) == 6 and lcm(12, 18) == 36".into()),
        },
        PythonSftPair {
            prompt: "Напиши на Python проверку палиндрома".into(),
            answer: "```python\ndef is_palindrome(s):\n    clean = [ch.lower() for ch in s if ch.isalnum()]\n    return clean == clean[::-1]\n```\nИгнорирует пробелы, регистр и знаки препинания.".into(),
            verify_assert: Some("assert is_palindrome('A man, a plan, a canal: Panama') and not is_palindrome('python')".into()),
        },
        PythonSftPair {
            prompt: "Напиши на Python проверку правильной скобочной последовательности".into(),
            answer: "```python\ndef valid_brackets(s):\n    pairs = {')': '(', ']': '[', '}': '{'}\n    stack = []\n    for ch in s:\n        if ch in '([{':\n            stack.append(ch)\n        elif ch in pairs:\n            if not stack or stack.pop() != pairs[ch]:\n                return False\n    return not stack\n```\nКлассическое применение стека за O(n).".into(),
            verify_assert: Some("assert valid_brackets('({[]})') and not valid_brackets('([)]')".into()),
        },
        PythonSftPair {
            prompt: "Напиши на Python обход графа в ширину BFS".into(),
            answer: "```python\ndef bfs(graph, start):\n    visited = {start}\n    queue = [start]\n    order = []\n    head = 0\n    while head < len(queue):\n        node = queue[head]\n        head += 1\n        order.append(node)\n        for nxt in graph.get(node, []):\n            if nxt not in visited:\n                visited.add(nxt)\n                queue.append(nxt)\n    return order\n```\nBFS находит кратчайшие пути в невзвешенном графе за O(V + E).".into(),
            verify_assert: Some("assert bfs({1: [2, 3], 2: [4], 3: [], 4: []}, 1) == [1, 2, 3, 4]".into()),
        },
        PythonSftPair {
            prompt: "Напиши на Python алгоритм Дейкстры для кратчайшего пути в графе".into(),
            answer: "```python\ndef dijkstra(graph, start):\n    dist = {start: 0}\n    unvisited = set(graph.keys()) | {start}\n    while unvisited:\n        u = min(unvisited, key=lambda n: dist.get(n, float('inf')))\n        if dist.get(u, float('inf')) == float('inf'):\n            break\n        unvisited.remove(u)\n        for v, w in graph.get(u, []):\n            cand = dist[u] + w\n            if cand < dist.get(v, float('inf')):\n                dist[v] = cand\n                unvisited.add(v)\n    return dist\n```\nНаходит минимальные расстояния от вершины start при неотрицательных весах рёбер.".into(),
            verify_assert: Some("d = dijkstra({'A': [('B', 1), ('C', 5)], 'B': [('C', 2)], 'C': []}, 'A'); assert d['C'] == 3".into()),
        },
        PythonSftPair {
            prompt: "Напиши на Python умножение двух матриц".into(),
            answer: "```python\ndef matmul(A, B):\n    rows, cols, inner = len(A), len(B[0]), len(B)\n    C = [[0] * cols for _ in range(rows)]\n    for i in range(rows):\n        for k in range(inner):\n            aik = A[i][k]\n            for j in range(cols):\n                C[i][j] += aik * B[k][j]\n    return C\n```\nПорядок циклов i-k-j дружелюбен к кэшу, сложность O(n*m*p).".into(),
            verify_assert: Some("assert matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]]) == [[19, 22], [43, 50]]".into()),
        },
        PythonSftPair {
            prompt: "Напиши на Python подсчёт частоты слов в тексте".into(),
            answer: "```python\ndef word_freq(text):\n    counts = {}\n    for w in text.lower().split():\n        w = w.strip('.,!?;:()')\n        if w:\n            counts[w] = counts.get(w, 0) + 1\n    return counts\n```\nИспользует словарь для подсчёта частот за один проход O(n).".into(),
            verify_assert: Some("assert word_freq('Hi hi, world!') == {'hi': 2, 'world': 1}".into()),
        },
        PythonSftPair {
            prompt: "Напиши на Python класс 3D-вектора с сложением и скалярным произведением".into(),
            answer: "```python\nimport math\n\nclass Vec3:\n    def __init__(self, x, y, z):\n        self.x, self.y, self.z = x, y, z\n    def __add__(self, o):\n        return Vec3(self.x + o.x, self.y + o.y, self.z + o.z)\n    def dot(self, o):\n        return self.x * o.x + self.y * o.y + self.z * o.z\n    def norm(self):\n        return math.sqrt(self.dot(self))\n```\nУдобный класс для механики и электродинамики с перегрузкой оператора +.".into(),
            verify_assert: Some("v = Vec3(3, 4, 0); assert abs(v.norm() - 5.0) < 1e-9 and v.dot(Vec3(1, 2, 3)) == 11".into()),
        },
        PythonSftPair {
            prompt: "Напиши на Python декоратор кэширования memoize".into(),
            answer: "```python\ndef memoize(fn):\n    cache = {}\n    def wrapper(*args):\n        if args not in cache:\n            cache[args] = fn(*args)\n        return cache[args]\n    return wrapper\n```\nДекоратор хранит словарь аргументы -> результат и ускоряет рекурсивные функции.".into(),
            verify_assert: Some("@memoize\ndef f(n): return n if n < 2 else f(n-1) + f(n-2)\nassert f(30) == 832040".into()),
        },
        PythonSftPair {
            prompt: "Напиши на Python численное интегрирование методом Симпсона".into(),
            answer: "```python\ndef simpson(f, a, b, n=100):\n    if n % 2 == 1:\n        n += 1\n    h = (b - a) / n\n    s = f(a) + f(b)\n    for i in range(1, n):\n        w = 4 if i % 2 == 1 else 2\n        s += w * f(a + i * h)\n    return s * h / 3.0\n```\nМетод Симпсона аппроксимирует функцию параболами и даёт точность порядка O(h^4).".into(),
            verify_assert: Some("assert abs(simpson(lambda x: x * x, 0.0, 3.0, 20) - 9.0) < 1e-9".into()),
        },
        PythonSftPair {
            prompt: "Напиши на Python метод Ньютона для поиска корня уравнения".into(),
            answer: "```python\ndef newton_root(f, df, x0, tol=1e-10, steps=50):\n    x = float(x0)\n    for _ in range(steps):\n        fx = f(x)\n        if abs(fx) < tol:\n            return x\n        x -= fx / df(x)\n    return x\n```\nМетод Ньютона имеет квадратичную сходимость вблизи простого корня.".into(),
            verify_assert: Some("r = newton_root(lambda x: x*x - 2, lambda x: 2*x, 1.5); assert abs(r - 2**0.5) < 1e-9".into()),
        },
        PythonSftPair {
            prompt: "Напиши на Python метод Рунге-Кутты 4-го порядка RK4 для ОДУ".into(),
            answer: "```python\ndef rk4_step(f, t, y, dt):\n    k1 = f(t, y)\n    k2 = f(t + 0.5 * dt, y + 0.5 * dt * k1)\n    k3 = f(t + 0.5 * dt, y + 0.5 * dt * k2)\n    k4 = f(t + dt, y + dt * k3)\n    return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)\n```\nRK4 — золотой стандарт численного интегрирования уравнений движения в физике с погрешностью O(dt^4).".into(),
            verify_assert: Some("import math\ny = 1.0\nfor i in range(100): y = rk4_step(lambda t, v: v, i*0.01, y, 0.01)\nassert abs(y - math.e) < 1e-7".into()),
        },
        PythonSftPair {
            prompt: "Напиши на Python дискретное преобразование Фурье DFT".into(),
            answer: "```python\nimport cmath, math\n\ndef dft(x):\n    n = len(x)\n    out = []\n    for k in range(n):\n        s = 0j\n        for t, val in enumerate(x):\n            s += val * cmath.exp(-2j * math.pi * k * t / n)\n        out.append(s)\n    return out\n```\nПереводит сигнал из временной области в частотный спектр.".into(),
            verify_assert: Some("spec = dft([1, 1, 1, 1]); assert abs(spec[0] - 4) < 1e-9 and abs(spec[1]) < 1e-9".into()),
        },
        PythonSftPair {
            prompt: "Напиши на Python симулятор одного кубита с вентилем Адамара и вероятностями измерения".into(),
            answer: "```python\nimport math\n\ndef hadamard(state):\n    a, b = state\n    inv = 1.0 / math.sqrt(2.0)\n    return ((a + b) * inv, (a - b) * inv)\n\ndef measure_probs(state):\n    return (abs(state[0]) ** 2, abs(state[1]) ** 2)\n```\nВентиль Адамара переводит |0> = (1, 0) в суперпозицию (|0> + |1>)/sqrt(2) с вероятностями 50/50.".into(),
            verify_assert: Some("p0, p1 = measure_probs(hadamard((1+0j, 0j))); assert abs(p0 - 0.5) < 1e-9 and abs(p1 - 0.5) < 1e-9".into()),
        },
        PythonSftPair {
            prompt: "Напиши на Python создание запутанного состояния Белла для двух кубитов".into(),
            answer: "```python\nimport math\n\ndef bell_state():\n    inv = 1.0 / math.sqrt(2.0)\n    # |00> -> H on q0 -> (|00> + |10>)/sqrt(2) -> CNOT -> (|00> + |11>)/sqrt(2)\n    psi = [1.0 + 0j, 0j, 0j, 0j]\n    psi = [psi[0] * inv, 0j, psi[0] * inv, 0j]\n    psi[2], psi[3] = psi[3], psi[2]\n    return psi\n```\nВ состоянии Белла (|00> + |11>)/sqrt(2) измерения двух кубитов всегда совпадают на любом расстоянии.".into(),
            verify_assert: Some("b = bell_state(); assert abs(abs(b[0])**2 - 0.5) < 1e-9 and abs(abs(b[3])**2 - 0.5) < 1e-9 and abs(b[1]) < 1e-9".into()),
        },
        PythonSftPair {
            prompt: "Напиши на Python линейную регрессию методом наименьших квадратов".into(),
            answer: "```python\ndef linear_fit(xs, ys):\n    n = len(xs)\n    mx = sum(xs) / n\n    my = sum(ys) / n\n    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))\n    den = sum((x - mx) ** 2 for x in xs)\n    k = num / den\n    b = my - k * mx\n    return k, b\n```\nВозвращает наклон k и смещение b прямой y = k*x + b по экспериментальным точкам.".into(),
            verify_assert: Some("k, b = linear_fit([0, 1, 2, 3], [1, 3, 5, 7]); assert abs(k - 2.0) < 1e-9 and abs(b - 1.0) < 1e-9".into()),
        },
        PythonSftPair {
            prompt: "Объясни чем отличаются list, tuple, set и dict в Python".into(),
            answer: "list — изменяемый упорядоченный список [1, 2]; tuple — неизменяемый кортеж (1, 2), быстрее и может быть ключом dict; set — неупорядоченное множество уникальных элементов с проверкой x in s за O(1); dict — хеш-таблица ключ -> значение с доступом за O(1).".into(),
            verify_assert: None,
        },
        PythonSftPair {
            prompt: "Объясни как работают генераторы и yield в Python".into(),
            answer: "Функция с yield возвращает генератор — ленивый итератор, который вычисляет элементы по одному при вызове next(), сохраняя локальное состояние между шагами. Это позволяет обрабатывать гигантские потоки данных с расходом памяти O(1).\n```python\ndef squares(n):\n    for k in range(1, n + 1):\n        yield k * k\n```".into(),
            verify_assert: Some("assert list(squares(4)) == [1, 4, 9, 16]".into()),
        },
        PythonSftPair {
            prompt: "Напиши на Python задачу о рюкзаке 0/1 динамическим программированием".into(),
            answer: "```python\ndef knapsack(weights, values, cap):\n    dp = [0] * (cap + 1)\n    for w, v in zip(weights, values):\n        for c in range(cap, w - 1, -1):\n            cand = dp[c - w] + v\n            if cand > dp[c]:\n                dp[c] = cand\n    return dp[cap]\n```\nОдномерный массив dp с обратным проходом по весу экономит память до O(cap).".into(),
            verify_assert: Some("assert knapsack([2, 3, 4], [3, 4, 5], 5) == 7".into()),
        },
        PythonSftPair {
            prompt: "Напиши на Python быстрое возведение в степень по модулю".into(),
            answer: "```python\ndef mod_pow(base, exp, mod):\n    res = 1 % mod\n    base %= mod\n    while exp > 0:\n        if exp & 1:\n            res = (res * base) % mod\n        base = (base * base) % mod\n        exp >>= 1\n    return res\n```\nБинарное возведение работает за O(log exp) — основа криптографии и модульной арифметики.".into(),
            verify_assert: Some("assert mod_pow(2, 10, 1000) == 24 and mod_pow(3, 13, 17) == pow(3, 13, 17)".into()),
        },
        PythonSftPair {
            prompt: "Напиши на Python транспонирование матрицы".into(),
            answer: "```python\ndef transpose(mat):\n    return [list(row) for row in zip(*mat)]\n```\nРаспаковка *mat с zip собирает столбцы исходной матрицы в новые строки.".into(),
            verify_assert: Some("assert transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]".into()),
        },
    ]
}
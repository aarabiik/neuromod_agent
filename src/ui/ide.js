/* ==================== DualWeight Antigravity Studio IDE Frontend (100% Offline, Zero CDN) ==================== */
const $ = (id) => document.getElementById(id);

let serverAlive = true;
let busy = false;
let currentMode = 'auto';
let workspaceRoot = '';
let openTabs = []; // { path, content, savedContent, dirty }
let activeTabPath = null;
let modifiedByAgent = new Set();
let expandedDirs = new Set(['.dualweight', '.dualweight/artifacts', 'src']);
let vitalsSource = null;
let previewOpen = false;
let chatExpanded = false;

const labViewport = window.initLabViewport ? window.initLabViewport(() => serverAlive) : { open: false, openPane() {}, closePane() {}, pulse() {}, resize() {} };

function escapeHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

/* ==================== Offline Markdown + LaTeX + Tables + SVG + HTML Runner ==================== */
function renderLatexToHtml(expr) {
  let s = escapeHtml(expr.trim());
  const syms = [
    [/\\%/g, '%'], [/\\log\b/g, 'log'], [/\\ln\b/g, 'ln'], [/\\sin\b/g, 'sin'], [/\\cos\b/g, 'cos'], [/\\tan\b/g, 'tan'], [/\\exp\b/g, 'exp'],
    [/\\approx\b/g, '≈'], [/\\sim\b/g, '~'], [/\\simeq\b/g, '≃'], [/\\neq\b/g, '≠'], [/\\leq\b|\\le\b/g, '≤'], [/\\geq\b|\\ge\b/g, '≥'],
    [/\\pm\b/g, '±'], [/\\cdot\b/g, '·'], [/\\times\b/g, '×'], [/\\infty\b/g, '∞'], [/\\partial\b/g, '∂'], [/\\nabla\b/g, '∇'],
    [/\\rightarrow\b|\\to\b/g, '→'], [/\\leftarrow\b/g, '←'], [/\\leftrightarrow\b/g, '↔'], [/\\Rightarrow\b/g, '⇒'], [/\\propto\b/g, '∝'],
    [/\\hbar\b/g, 'ℏ'], [/\\degree\b/g, '°'], [/\\sum\b/g, '∑'], [/\\int\b/g, '∫'],
    [/\\alpha\b/g, 'α'], [/\\beta\b/g, 'β'], [/\\gamma\b/g, 'γ'], [/\\delta\b/g, 'δ'], [/\\epsilon\b|\\varepsilon\b/g, 'ε'],
    [/\\zeta\b/g, 'ζ'], [/\\eta\b/g, 'η'], [/\\theta\b/g, 'θ'], [/\\lambda\b/g, 'λ'], [/\\mu\b/g, 'μ'], [/\\nu\b/g, 'ν'],
    [/\\xi\b/g, 'ξ'], [/\\pi\b/g, 'π'], [/\\rho\b/g, 'ρ'], [/\\sigma\b/g, 'σ'], [/\\tau\b/g, 'τ'], [/\\phi\b|\\varphi\b/g, 'φ'],
    [/\\chi\b/g, 'χ'], [/\\psi\b/g, 'ψ'], [/\\omega\b/g, 'ω'], [/\\Gamma\b/g, 'Γ'], [/\\Delta\b/g, 'Δ'], [/\\Theta\b/g, 'Θ'],
    [/\\Lambda\b/g, 'Λ'], [/\\Pi\b/g, 'Π'], [/\\Sigma\b/g, 'Σ'], [/\\Phi\b/g, 'Φ'], [/\\Psi\b/g, 'Ψ'], [/\\Omega\b/g, 'Ω'],
    [/\\left\b|\\right\b/g, ''], [/\\,|\\;|\\:|\\!/g, ' '], [/\\ /g, ' ']
  ];
  for (const [re, rep] of syms) s = s.replace(re, rep);
  s = s.replace(/\\(?:text|mathrm|operatorname)\{([^}]*)\}/g, '<span style="font-style:normal">$1</span>');
  s = s.replace(/\\(?:mathbf|boldsymbol)\{([^}]*)\}/g, '<strong>$1</strong>');
  s = s.replace(/\\vec\{([^}]*)\}/g, '$1&#8407;');
  s = s.replace(/\\hat\{([^}]*)\}/g, '$1&#770;');
  s = s.replace(/\\(?:bar|overline)\{([^}]*)\}/g, '<span style="text-decoration:overline">$1</span>');
  s = s.replace(/\{,\}/g, ',');
  for (let i = 0; i < 3; i++) s = s.replace(/\\frac\{([^{}]+)\}\{([^{}]+)\}/g, '<span class="mfrac"><span class="mnum">$1</span><span class="mden">$2</span></span>');
  s = s.replace(/\\sqrt\{([^{}]+)\}/g, '√($1)');
  s = s.replace(/\^\{([^{}]+)\}/g, '<sup>$1</sup>');
  s = s.replace(/_\{([^{}]+)\}/g, '<sub>$1</sub>');
  s = s.replace(/\^([A-Za-z0-9+\-])/g, '<sup>$1</sup>');
  s = s.replace(/_([A-Za-z0-9])/g, '<sub>$1</sub>');
  return s;
}

function renderInline(raw) {
  const placeholders = [];
  const hold = (html) => { const idx = placeholders.length; placeholders.push(html); return `\u0001H${idx}\u0002`; };
  let s = raw.replace(/\\\$/g, () => hold('$'));
  s = s.replace(/`([^`]+)`/g, (_, c) => hold(`<code class="inline">${escapeHtml(c)}</code>`));
  s = s.replace(/\$\$([\s\S]+?)\$\$/g, (_, m) => hold(`<span class="math-block">${renderLatexToHtml(m)}</span>`));
  s = s.replace(/\$([^\n$]+?)\$/g, (full, m) => {
    const t = m.trim();
    if (!t || /^\d[\d\s.,–\-]*$/.test(t)) return full;
    return hold(`<span class="math-inline">${renderLatexToHtml(t)}</span>`);
  });
  s = escapeHtml(s);
  s = s.replace(/\*\*([^*\n]+?)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(^|[\s(\[«])\*([^*\n]+?)\*(?=[\s).,;:!?\]»]|$)/g, '$1<em>$2</em>');
  s = s.replace(/\u0001H(\d+)\u0002/g, (_, i) => placeholders[Number(i)]);
  return s;
}

function sanitizeSvg(rawSvg) {
  return rawSvg.replace(/<script[\s\S]*?<\/script>/gi, '').replace(/\son[a-z]+\s*=\s*("[^"]*"|'[^']*'|[^\s>]+)/gi, '').replace(/javascript:/gi, '');
}

function renderProseBlock(text) {
  const frag = document.createDocumentFragment();
  const lines = text.split('\n');
  let i = 0, paraBuf = [];
  const flushPara = () => {
    if (!paraBuf.length) return;
    const joined = paraBuf.join('\n').trim();
    paraBuf = [];
    if (!joined) return;
    const p = document.createElement('p');
    p.innerHTML = renderInline(joined).replace(/\n/g, '<br>');
    frag.appendChild(p);
  };
  while (i < lines.length) {
    const line = lines[i], trimmed = line.trim();
    if (!trimmed) { flushPara(); i++; continue; }
    if (trimmed.startsWith('$$') && trimmed.endsWith('$$') && trimmed.length > 4) {
      flushPara(); const d = document.createElement('div'); d.className = 'math-block'; d.innerHTML = renderLatexToHtml(trimmed.slice(2, -2)); frag.appendChild(d); i++; continue;
    }
    if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) { flushPara(); frag.appendChild(document.createElement('hr')); i++; continue; }
    const hMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (hMatch) { flushPara(); const h = document.createElement('h' + hMatch[1].length); h.innerHTML = renderInline(hMatch[2]); frag.appendChild(h); i++; continue; }
    if (trimmed.includes('|') && i + 1 < lines.length && /^\s*\|?[\s:\-]+\|[\s:\-|]+\s*$/.test(lines[i + 1])) {
      flushPara();
      const parseRow = (r) => r.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map(c => c.trim());
      const headers = parseRow(lines[i]); i += 2;
      const rows = [];
      while (i < lines.length && lines[i].trim().includes('|')) { rows.push(parseRow(lines[i])); i++; }
      const wrap = document.createElement('div'); wrap.className = 'table-wrap';
      const tbl = document.createElement('table');
      const thead = document.createElement('thead'), trH = document.createElement('tr');
      for (const hc of headers) { const th = document.createElement('th'); th.innerHTML = renderInline(hc); trH.appendChild(th); }
      thead.appendChild(trH); tbl.appendChild(thead);
      const tbody = document.createElement('tbody');
      for (const r of rows) {
        const tr = document.createElement('tr');
        for (let c = 0; c < headers.length; c++) { const td = document.createElement('td'); td.innerHTML = renderInline(r[c] || ''); tr.appendChild(td); }
        tbody.appendChild(tr);
      }
      tbl.appendChild(tbody); wrap.appendChild(tbl); frag.appendChild(wrap); continue;
    }
    if (trimmed.startsWith('> ')) {
      flushPara(); const qLines = [];
      while (i < lines.length && lines[i].trim().startsWith('> ')) { qLines.push(lines[i].trim().slice(2)); i++; }
      const bq = document.createElement('blockquote'); bq.innerHTML = renderInline(qLines.join('\n')).replace(/\n/g, '<br>'); frag.appendChild(bq); continue;
    }
    if (/^[-*•]\s+/.test(trimmed)) {
      flushPara(); const ul = document.createElement('ul');
      while (i < lines.length && /^[-*•]\s+/.test(lines[i].trim())) { const li = document.createElement('li'); li.innerHTML = renderInline(lines[i].trim().replace(/^[-*•]\s+/, '')); ul.appendChild(li); i++; }
      frag.appendChild(ul); continue;
    }
    if (/^\d+[.)]\s+/.test(trimmed)) {
      flushPara(); const ol = document.createElement('ol');
      while (i < lines.length && /^\d+[.)]\s+/.test(lines[i].trim())) { const li = document.createElement('li'); li.innerHTML = renderInline(lines[i].trim().replace(/^\d+[.)]\s+/, '')); ol.appendChild(li); i++; }
      frag.appendChild(ol); continue;
    }
    paraBuf.push(line); i++;
  }
  flushPara();
  return frag;
}

function renderMarkdown(text, pyVerified) {
  const parts = String(text || '').split(/(```[\s\S]*?```)/g);
  const frag = document.createDocumentFragment();
  for (const part of parts) {
    if (!part) continue;
    if (part.startsWith('```') && part.endsWith('```')) {
      const inner = part.slice(3, -3), nl = inner.indexOf('\n');
      const lang = (nl >= 0 ? inner.slice(0, nl).trim() : '').toLowerCase() || 'code';
      const code = nl >= 0 ? inner.slice(nl + 1) : inner;
      const label = (lang === 'python' && pyVerified === true) ? 'python ✓' : lang;
      const box = document.createElement('div'); box.className = 'code-block';
      if (lang === 'svg' && code.includes('<svg')) {
        box.innerHTML = `<div class="code-head"><span>схема (svg)</span><div class="code-actions"><button class="run-btn toggle-svg">Код</button><button class="copy-btn">Копировать</button></div></div><div class="svg-stage">${sanitizeSvg(code)}</div><pre style="display:none"><code>${escapeHtml(code)}</code></pre>`;
        const stage = box.querySelector('.svg-stage'), pre = box.querySelector('pre');
        box.querySelector('.toggle-svg').addEventListener('click', (e) => {
          const showingCode = pre.style.display !== 'none';
          pre.style.display = showingCode ? 'none' : 'block';
          stage.style.display = showingCode ? 'flex' : 'none';
          e.target.textContent = showingCode ? 'Код' : 'Чертёж';
        });
      } else if (lang === 'html') {
        box.innerHTML = `<div class="code-head"><span>html</span><div class="code-actions"><button class="run-btn run-html">▶ Запустить</button><button class="copy-btn">Копировать</button></div></div><pre><code>${escapeHtml(code)}</code></pre>`;
        let iframe = null;
        box.querySelector('.run-html').addEventListener('click', (e) => {
          if (iframe) { iframe.remove(); iframe = null; e.target.textContent = '▶ Запустить'; }
          else { iframe = document.createElement('iframe'); iframe.className = 'html-preview'; iframe.setAttribute('sandbox', 'allow-scripts'); iframe.srcdoc = code; box.appendChild(iframe); e.target.textContent = '■ Скрыть'; }
        });
      } else {
        box.innerHTML = `<div class="code-head"><span>${escapeHtml(label)}</span><div class="code-actions"><button class="copy-btn">Копировать</button></div></div><pre><code>${escapeHtml(code)}</code></pre>`;
      }
      box.querySelector('.copy-btn').addEventListener('click', (e) => {
        navigator.clipboard?.writeText(code);
        e.target.textContent = 'Скопировано';
        setTimeout(() => e.target.textContent = 'Копировать', 1200);
      });
      frag.appendChild(box);
    } else {
      const trimmed = part.trim();
      if (trimmed) frag.appendChild(renderProseBlock(trimmed));
    }
  }
  return frag;
}

/* ==================== File Explorer & Code Editor ==================== */
function fileIcon(name, isDir) {
  if (isDir) return '📁';
  const ext = name.split('.').pop().toLowerCase();
  const map = { rs: '🦀', py: '🐍', html: '🌐', htm: '🌐', css: '🎨', js: '🟨', ts: '🔷', json: '📋', md: '📝', toml: '⚙', txt: '📄', svg: '🖼', sh: '⌨', ps1: '⌨', bat: '⌨', c: '⚡', cpp: '⚡' };
  return map[ext] || '📄';
}

function renderTreeNodes(nodes, container, depth = 0) {
  for (const n of nodes) {
    const row = document.createElement('div');
    row.className = 'tree-row' + (activeTabPath === n.path ? ' active' : '') + (modifiedByAgent.has(n.path) ? ' modified' : '');
    row.style.paddingLeft = (8 + depth * 14) + 'px';
    const isExp = expandedDirs.has(n.path);
    const arrow = n.is_dir ? (isExp ? '▾ ' : '▸ ') : '';
    row.innerHTML = `<span class="tree-icon">${n.is_dir ? (isExp ? '📂' : '📁') : fileIcon(n.name, false)}</span><span class="tree-name" title="${escapeHtml(n.path)}">${arrow}${escapeHtml(n.name)}</span>`;
    row.addEventListener('click', () => {
      if (n.is_dir) {
        if (expandedDirs.has(n.path)) expandedDirs.delete(n.path); else expandedDirs.add(n.path);
        refreshTree();
      } else {
        openFile(n.path);
      }
    });
    container.appendChild(row);
    if (n.is_dir && isExp && n.children && n.children.length) {
      renderTreeNodes(n.children, container, depth + 1);
    }
  }
}

async function refreshWorkspace() {
  try {
    const r = await fetch('/api/workspace');
    const d = await r.json();
    workspaceRoot = d.root || '';
    $('wsName').textContent = d.name || 'workspace';
    $('wsShortPath').textContent = d.name || 'Проект';
    $('wsShortPath').title = workspaceRoot;
    $('emptyWsPath').textContent = workspaceRoot;
    $('termCwd').textContent = d.name || '';
    $('wsPathInput').value = workspaceRoot;
    renderTree(d.tree || []);
  } catch {}
}

async function refreshTree() {
  try {
    const r = await fetch('/api/fs/tree');
    const d = await r.json();
    renderTree(d.tree || []);
  } catch {}
}

function renderTree(tree) {
  const el = $('fileTree');
  el.innerHTML = '';
  if (!tree.length) {
    el.innerHTML = '<div style="padding:12px 10px;color:var(--dim);font-size:12px;line-height:1.5;">Папка пока пустая.<br>Попроси DualWeight создать проект или нажми <b>+Ф</b>.</div>';
    return;
  }
  renderTreeNodes(tree, el, 0);
}

function updateGutter() {
  const ta = $('codeArea'), g = $('codeGutter');
  const lines = (ta.value || '').split('\n').length;
  let s = '';
  for (let i = 1; i <= lines; i++) s += i + '\n';
  g.textContent = s;
  g.scrollTop = ta.scrollTop;
}

function renderTabs() {
  const bar = $('editorTabs');
  bar.innerHTML = '';
  for (const t of openTabs) {
    const tab = document.createElement('div');
    tab.className = 'file-tab' + (t.path === activeTabPath ? ' active' : '') + (t.dirty ? ' dirty' : '');
    const shortName = t.path.split('/').pop();
    tab.innerHTML = `<span>${fileIcon(shortName, false)}</span><span title="${escapeHtml(t.path)}">${escapeHtml(shortName)}</span><span class="tab-dot"></span><span class="tab-close" title="Закрыть">×</span>`;
    tab.addEventListener('click', (e) => {
      if (e.target.classList.contains('tab-close')) { closeTab(t.path); return; }
      activateTab(t.path);
    });
    bar.appendChild(tab);
  }
  const cur = openTabs.find(t => t.path === activeTabPath);
  const showEd = !!cur;
  $('editorEmpty').style.display = showEd ? 'none' : 'block';
  $('codeGutter').style.display = showEd ? 'block' : 'none';
  $('codeArea').style.display = showEd ? 'block' : 'none';
  $('saveFileBtn').style.display = showEd ? 'inline-block' : 'none';
  const ext = cur ? cur.path.split('.').pop().toLowerCase() : '';
  $('togglePreviewBtn').style.display = (ext === 'html' || ext === 'htm' || ext === 'md' || ext === 'svg') ? 'inline-block' : 'none';
  $('runCurrentBtn').style.display = (ext === 'py' || ext === 'js' || ext === 'ps1' || ext === 'bat' || ext === 'rs') ? 'inline-block' : 'none';
  if (!showEd && previewOpen) togglePreview(false);
}

function activateTab(path) {
  const cur = openTabs.find(t => t.path === activeTabPath);
  if (cur) cur.content = $('codeArea').value;
  activeTabPath = path;
  const next = openTabs.find(t => t.path === path);
  if (next) {
    $('codeArea').value = next.content;
    updateGutter();
    if (previewOpen) updatePreview();
  }
  renderTabs();
  refreshTree();
}

function closeTab(path) {
  const idx = openTabs.findIndex(t => t.path === path);
  if (idx < 0) return;
  openTabs.splice(idx, 1);
  if (activeTabPath === path) {
    activeTabPath = openTabs.length ? openTabs[Math.max(0, idx - 1)].path : null;
    if (activeTabPath) {
      const n = openTabs.find(t => t.path === activeTabPath);
      $('codeArea').value = n ? n.content : '';
      updateGutter();
    }
  }
  renderTabs();
}

async function openFile(relPath, gotoLine = null, flash = false) {
  try {
    // Ensure center editor is visible
    if ($('centerPane').classList.contains('hidden')) {
      $('centerPane').classList.remove('hidden');
      $('toggleEditorBtn').classList.add('active');
      if (chatExpanded) toggleExpandChat(false);
    }
    const r = await fetch('/api/fs/read', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path: relPath })
    });
    const d = await r.json();
    if (!d.ok) return;
    let existing = openTabs.find(t => t.path === d.path);
    if (existing) {
      existing.content = d.content;
      existing.savedContent = d.content;
      existing.dirty = false;
    } else {
      openTabs.push({ path: d.path, content: d.content, savedContent: d.content, dirty: false });
    }
    activeTabPath = d.path;
    $('codeArea').value = d.content;
    updateGutter();
    renderTabs();
    refreshTree();
    if (flash) {
      const cw = $('codeWrap');
      cw.classList.remove('agent-flash');
      void cw.offsetWidth;
      cw.classList.add('agent-flash');
    }
    if (gotoLine && gotoLine > 1) {
      const lines = d.content.split('\n');
      let pos = 0;
      for (let k = 0; k < Math.min(gotoLine - 1, lines.length); k++) pos += lines[k].length + 1;
      $('codeArea').focus();
      $('codeArea').setSelectionRange(pos, pos);
      $('codeArea').scrollTop = Math.max(0, (gotoLine - 5) * 20);
      updateGutter();
    }
    if (previewOpen) updatePreview();
  } catch {}
}

async function saveActiveFile() {
  const cur = openTabs.find(t => t.path === activeTabPath);
  if (!cur) return;
  cur.content = $('codeArea').value;
  try {
    const r = await fetch('/api/fs/write', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path: cur.path, content: cur.content })
    });
    const d = await r.json();
    if (d.ok) {
      cur.savedContent = cur.content;
      cur.dirty = false;
      renderTabs();
      const btn = $('saveFileBtn');
      btn.textContent = '✓ Сохранено';
      setTimeout(() => btn.textContent = '💾 Сохранить', 1100);
      if (previewOpen) updatePreview();
    }
  } catch {}
}

function togglePreview(force) {
  previewOpen = typeof force === 'boolean' ? force : !previewOpen;
  $('previewPane').classList.toggle('open', previewOpen);
  $('togglePreviewBtn').classList.toggle('active', previewOpen);
  if (previewOpen) updatePreview();
}

function updatePreview() {
  const cur = openTabs.find(t => t.path === activeTabPath);
  if (!cur) return;
  const ext = cur.path.split('.').pop().toLowerCase();
  $('previewTitle').textContent = 'Превью: ' + cur.path;
  if (ext === 'html' || ext === 'htm' || ext === 'svg') {
    $('previewMd').style.display = 'none';
    $('previewIframe').style.display = 'block';
    const enc = cur.path.split('/').map(encodeURIComponent).join('/');
    $('previewIframe').src = '/api/preview/' + enc + '?t=' + Date.now();
  } else {
    $('previewIframe').style.display = 'none';
    const md = $('previewMd');
    md.style.display = 'block';
    md.innerHTML = '';
    md.appendChild(renderMarkdown($('codeArea').value));
  }
}
/* ==================== Integrated Terminal ==================== */
function appendTerminalEntry(cmdText, output, exitCode, elapsedMs, fromAgent = false) {
  const log = $('termLog');
  if (log.children.length === 1 && log.children[0].tagName === 'DIV' && !log.children[0].className) log.innerHTML = '';
  const ok = exitCode === 0;
  const el = document.createElement('div');
  el.className = 'term-entry ' + (ok ? 'ok' : 'err');
  el.innerHTML = `
    <div class="term-cmd-line">
      ${fromAgent ? '<span class="term-badge agent">DualWeight</span>' : ''}
      <span>PS&gt; ${escapeHtml(cmdText)}</span>
      <span class="term-badge ${ok ? 'ok' : 'err'}">exit ${exitCode ?? '?'}</span>
      <span style="color:var(--dim);font-size:10.5px;margin-left:auto;">${elapsedMs ?? 0} ms</span>
    </div>
    <div class="term-out">${escapeHtml(output || '(нет вывода)')}</div>
  `;
  log.appendChild(el);
  log.scrollTop = log.scrollHeight;
  if ($('terminalPane').classList.contains('hidden')) {
    $('terminalPane').classList.remove('hidden');
    $('toggleTermBtn').classList.add('active');
  }
}

async function runUserTerminalCommand(cmd) {
  const trimmed = cmd.trim();
  if (!trimmed) return;
  $('termInput').value = '';
  try {
    const r = await fetch('/api/terminal/run', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ cmd: trimmed })
    });
    const d = await r.json();
    appendTerminalEntry(trimmed, d.output || '', d.exit_code ?? (d.ok ? 0 : 1), d.elapsed_ms || 0, false);
    if (d.fs_changed) refreshTree();
  } catch (e) {
    appendTerminalEntry(trimmed, 'Ошибка связи с сервером: ' + e, -1, 0, false);
  }
}

/* ==================== Workspace Search ==================== */
async function runSearch() {
  const q = $('searchInput').value.trim();
  const box = $('searchResults');
  if (!q) { box.innerHTML = '<div style="padding:10px;color:var(--dim);font-size:12px;">Введи строку для поиска.</div>'; return; }
  box.innerHTML = '<div style="padding:10px;color:var(--muted);font-size:12px;">Ищу…</div>';
  try {
    const r = await fetch('/api/fs/search', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: q })
    });
    const d = await r.json();
    const hits = d.hits || [];
    if (!hits.length) { box.innerHTML = `<div style="padding:10px;color:var(--dim);font-size:12px;">Ничего не найдено по «${escapeHtml(q)}».</div>`; return; }
    box.innerHTML = '';
    for (const h of hits) {
      const div = document.createElement('div');
      div.className = 'search-hit';
      div.innerHTML = `<div class="search-hit-file">${escapeHtml(h.file)}:${h.line}</div><div class="search-hit-line">${escapeHtml(h.text)}</div>`;
      div.addEventListener('click', () => openFile(h.file, h.line));
      box.appendChild(div);
    }
  } catch { box.innerHTML = '<div style="padding:10px;color:#fca5a5;font-size:12px;">Ошибка поиска.</div>'; }
}

/* ==================== Antigravity Agent Chat & Live Tool Cards ==================== */
const TOOL_ICONS = {
  list_dir: '📂', read_file: '📖', write_file: '✍', edit_file: '✏', delete_file: '🗑',
  search_files: '🔎', grep: '🔎', find_files: '🗂', run_command: '⚡', web_fetch: '🌐', create_artifact: '📑'
};

function addUserBubble(text) {
  const es = $('emptyState'); if (es) es.style.display = 'none';
  const el = document.createElement('div');
  el.className = 'msg user';
  el.innerHTML = `<div class="bubble">${escapeHtml(text)}</div>`;
  $('chatInner').appendChild(el);
  $('chatScroll').scrollTop = $('chatScroll').scrollHeight;
}

function addAiTurnShell() {
  const es = $('emptyState'); if (es) es.style.display = 'none';
  const el = document.createElement('div');
  el.className = 'msg ai';
  el.innerHTML = `<div class="tool-cards"></div><div class="ai-body"><div style="display:flex;align-items:center;gap:8px;color:var(--muted);font-size:12.5px;"><div class="thinking-dots"><span></span><span></span><span></span></div><span>Думаю…</span></div></div>`;
  $('chatInner').appendChild(el);
  $('chatScroll').scrollTop = $('chatScroll').scrollHeight;
  return { root: el, toolsBox: el.querySelector('.tool-cards'), body: el.querySelector('.ai-body') };
}

function createRunningToolCard(toolsBox, step, toolName, rawJson) {
  let label = toolName;
  try {
    const p = JSON.parse(rawJson);
    if (p.path) label = `${toolName} ${p.path}`;
    else if (p.cmd || p.command) label = `${toolName}: ${(p.cmd || p.command).slice(0, 48)}`;
    else if (p.query) label = `${toolName} "${p.query}"`;
    else if (p.url) label = `${toolName} ${p.url.slice(0, 45)}`;
    else if (p.name) label = `${toolName} ${p.name}`;
  } catch {}
  const card = document.createElement('div');
  card.className = 'tool-card running';
  const icon = TOOL_ICONS[toolName] || '🔧';
  card.innerHTML = `
    <div class="tool-card-head">
      <span class="tool-status">◌</span>
      <span>${icon}</span>
      <span class="tool-summary">Шаг ${step} · ${escapeHtml(label)}</span>
      <span class="tool-time">…</span>
    </div>
    <div class="tool-card-body">Выполняется…</div>
  `;
  card.querySelector('.tool-card-head').addEventListener('click', (e) => {
    if (e.target.classList.contains('tool-open-btn')) return;
    card.classList.toggle('expanded');
  });
  toolsBox.appendChild(card);
  $('chatScroll').scrollTop = $('chatScroll').scrollHeight;
  return card;
}

function finalizeToolCard(card, res) {
  if (!card) return;
  card.classList.remove('running');
  card.classList.add(res.ok ? 'ok' : 'err');
  card.querySelector('.tool-status').textContent = res.ok ? '✓' : '✗';
  card.querySelector('.tool-summary').textContent = res.summary || res.tool;
  card.querySelector('.tool-time').textContent = (res.elapsed_ms ?? 0) + ' ms';
  card.querySelector('.tool-card-body').textContent = res.output || '(пусто)';
  if (res.changed_path && res.tool !== 'delete_file') {
    const head = card.querySelector('.tool-card-head');
    if (!head.querySelector('.tool-open-btn')) {
      const btn = document.createElement('button');
      btn.className = 'tool-open-btn';
      btn.textContent = 'Открыть';
      btn.addEventListener('click', (e) => { e.stopPropagation(); openFile(res.changed_path); });
      head.insertBefore(btn, head.querySelector('.tool-time'));
    }
  }
  if (!res.ok) card.classList.add('expanded');
}

function setBusyUi(isBusy) {
  busy = isBusy;
  const btn = $('sendBtn');
  if (isBusy) {
    btn.classList.add('stop');
    btn.textContent = '■';
    btn.title = 'Остановить агента';
  } else {
    btn.classList.remove('stop');
    btn.textContent = '↑';
    btn.title = 'Отправить (Enter)';
  }
}

async function sendMessage(overrideText = null) {
  if (!serverAlive) return;
  if (busy && overrideText === null) {
    fetch('/api/agent/stop', { method: 'POST' }).catch(() => {});
    return;
  }
  const ta = $('input');
  const msg = (overrideText !== null ? overrideText : ta.value).trim();
  if (!msg || busy) return;
  if (overrideText === null) { ta.value = ''; ta.style.height = 'auto'; }

  addUserBubble(msg);
  const turn = addAiTurnShell();
  setBusyUi(true);

  let streamedText = '';
  let activeCard = null;
  let lastRenderAt = 0;

  const paintStream = (force = false) => {
    const now = performance.now();
    if (!force && now - lastRenderAt < 55) return;
    lastRenderAt = now;
    turn.body.innerHTML = '';
    turn.body.appendChild(renderMarkdown(streamedText));
    $('chatScroll').scrollTop = $('chatScroll').scrollHeight;
  };

  try {
    const resp = await fetch('/api/chat-stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: msg, mode: currentMode })
    });
    const reader = resp.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buf = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf('\n\n')) !== -1) {
        const rawBlock = buf.slice(0, idx);
        buf = buf.slice(idx + 2);
        let evName = 'message', dataStr = '';
        for (const line of rawBlock.split('\n')) {
          if (line.startsWith('event:')) evName = line.slice(6).trim();
          else if (line.startsWith('data:')) dataStr += line.slice(5).trim();
        }
        if (!dataStr) continue;
        let payload;
        try { payload = JSON.parse(dataStr); } catch { continue; }

        if (evName === 'delta') {
          streamedText += payload.t || '';
          paintStream(false);
        } else if (evName === 'tool_start') {
          activeCard = createRunningToolCard(turn.toolsBox, payload.step || 1, payload.tool || 'tool', payload.raw || '');
        } else if (evName === 'tool_done') {
          finalizeToolCard(activeCard, payload);
          activeCard = null;
        } else if (evName === 'fs_changed') {
          if (payload.path) {
            modifiedByAgent.add(payload.path);
            if (payload.path === activeTabPath) {
              openFile(payload.path, null, true);
            } else if (!activeTabPath && payload.tool !== 'delete_file') {
              openFile(payload.path, null, true);
            }
          }
          refreshTree();
        } else if (evName === 'terminal') {
          appendTerminalEntry(payload.cmd || 'command', payload.output || '', payload.exit_code ?? 0, payload.elapsed_ms || 0, true);
        } else if (evName === 'lab_updated') {
          labViewport.pulse();
        } else if (evName === 'done') {
          const finalReply = payload.reply || streamedText || 'Готово.';
          turn.body.innerHTML = '';
          turn.body.appendChild(renderMarkdown(finalReply, payload.verified));
          if (payload.status) updateVitals(payload.status);
          if (payload.lab_updated) labViewport.pulse();
          $('chatScroll').scrollTop = $('chatScroll').scrollHeight;
        }
      }
    }
  } catch (e) {
    turn.body.innerHTML = `<p style="color:#fca5a5;">Ошибка соединения: ${escapeHtml(e.message || e)}</p>`;
  } finally {
    setBusyUi(false);
    $('input').focus();
  }
}

/* ==================== Vitals, 64K SSD Context & History ==================== */
function updateVitals(s) {
  if (!s) return;
  const som = s.somatic || s;
  const emo = som.emotion || 'спокойствие';
  const hr = Math.round(som.heart_rate ?? som.heart_rate_bpm ?? 72);
  const cort = Number(som.cortisol ?? 0.08);
  const dopa = Number(som.dopamine ?? 0.50);
  const fog = Math.round((som.fog ?? som.cognitive_fog ?? 0) * 100);
  const frz = Math.round((som.freeze ?? 0) * 100);
  const tear = Math.round((som.tears ?? 0) * 100);
  const thought = som.thought || som.current_thought || 'Тихое присутствие…';

  $('topEmo').textContent = emo;
  $('topHr').textContent = hr;
  $('lsEmo').textContent = emo;
  $('lsHr').textContent = hr + ' уд/м';
  $('lsThought').textContent = thought;

  $('bdEmo').textContent = emo;
  $('bdHr').textContent = hr + ' уд/м';
  $('bdCortV').textContent = cort.toFixed(2);
  $('bdCortF').style.width = Math.min(100, Math.round(cort * 100)) + '%';
  $('bdDopaV').textContent = dopa.toFixed(2);
  $('bdDopaF').style.width = Math.min(100, Math.round(dopa * 100)) + '%';
  $('bdFogV').textContent = fog + '%';
  $('bdFogF').style.width = fog + '%';
  $('bdFrzV').textContent = frz + '%';
  $('bdFrzF').style.width = frz + '%';
  $('bdTearV').textContent = tear + '%';
  $('bdTearF').style.width = tear + '%';
  $('bdThought').textContent = thought;

  const ctx = s.context || {};
  const ssd = ctx.ssd || s.ssd_context;
  if (ssd) {
    const hotTok = ssd.hot_tokens_in_gpu ?? ssd.hot_tokens ?? 0;
    const totTurns = ssd.total_turns_on_ssd ?? ssd.total_turns ?? 0;
    const archTurns = ssd.archived_turns_on_ssd ?? ssd.archived_turns ?? 0;
    const kvMb = ((ssd.kv_slot_file_bytes || 0) / (1024 * 1024)).toFixed(0);
    const ctxWin = Math.round(((ctx.slot && ctx.slot.ctx_size) || 65536) / 1024);
    $('ctxHot').textContent = hotTok;
    $('bdSsd').textContent = `Окно KV: ${ctxWin}K (Q4) · Горячих: ${hotTok} tok · Ходов на SSD: ${totTurns} (архив: ${archTurns}) · Слот: ${kvMb} МБ`;
  }
}

function connectVitals() {
  if (vitalsSource) { try { vitalsSource.close(); } catch {} }
  vitalsSource = new EventSource('/api/vitals-stream');
  vitalsSource.addEventListener('vitals', (ev) => {
    try { updateVitals(JSON.parse(ev.data)); } catch {}
  });
}

async function loadHistory() {
  try {
    const r = await fetch('/api/history');
    const d = await r.json();
    const turns = d.chat_log || d.turns || [];
    if (turns.length) {
      const es = $('emptyState'); if (es) es.style.display = 'none';
      for (const t of turns) {
        addUserBubble(t.user);
        const shell = addAiTurnShell();
        shell.body.innerHTML = '';
        shell.body.appendChild(renderMarkdown(t.assistant));
      }
      $('chatScroll').scrollTop = $('chatScroll').scrollHeight;
    }
  } catch {}
}

/* ==================== UI Wiring & Shortcuts ==================== */
function toggleExpandChat(force) {
  chatExpanded = typeof force === 'boolean' ? force : !chatExpanded;
  $('chatPane').classList.toggle('expanded', chatExpanded);
  $('explorerPane').classList.toggle('hidden', chatExpanded);
  $('centerPane').classList.toggle('hidden', chatExpanded);
  $('toggleExplorerBtn').classList.toggle('active', !chatExpanded);
  $('toggleEditorBtn').classList.toggle('active', !chatExpanded);
}

$('toggleExplorerBtn').addEventListener('click', () => {
  if (chatExpanded) toggleExpandChat(false);
  const h = $('explorerPane').classList.toggle('hidden');
  $('toggleExplorerBtn').classList.toggle('active', !h);
  setTimeout(() => labViewport.resize(), 180);
});
$('toggleEditorBtn').addEventListener('click', () => {
  if (chatExpanded) toggleExpandChat(false);
  const h = $('centerPane').classList.toggle('hidden');
  $('toggleEditorBtn').classList.toggle('active', !h);
  setTimeout(() => labViewport.resize(), 180);
});
$('toggleTermBtn').addEventListener('click', () => {
  const h = $('terminalPane').classList.toggle('hidden');
  $('toggleTermBtn').classList.toggle('active', !h);
  setTimeout(() => labViewport.resize(), 80);
});
$('hideTermBtn').addEventListener('click', () => {
  $('terminalPane').classList.add('hidden');
  $('toggleTermBtn').classList.remove('active');
});
$('clearTermBtn').addEventListener('click', () => { $('termLog').innerHTML = ''; });
$('toggleLabBtn').addEventListener('click', () => {
  if ($('centerPane').classList.contains('hidden')) { $('centerPane').classList.remove('hidden'); $('toggleEditorBtn').classList.add('active'); if (chatExpanded) toggleExpandChat(false); }
  if (labViewport.open) labViewport.closePane(); else labViewport.openPane();
});
$('toggleBrainBtn').addEventListener('click', () => $('brainDrawer').classList.toggle('open'));
$('livingStrip').addEventListener('click', () => $('brainDrawer').classList.toggle('open'));
$('closeBrainBtn').addEventListener('click', () => $('brainDrawer').classList.remove('open'));
$('expandChatBtn').addEventListener('click', () => toggleExpandChat());

$('tabFilesBtn').addEventListener('click', () => {
  $('tabFilesBtn').classList.add('active'); $('tabSearchBtn').classList.remove('active');
  $('filesView').style.display = 'flex'; $('searchView').style.display = 'none';
});
$('tabSearchBtn').addEventListener('click', () => {
  $('tabSearchBtn').classList.add('active'); $('tabFilesBtn').classList.remove('active');
  $('filesView').style.display = 'none'; $('searchView').style.display = 'flex';
  $('searchInput').focus();
});

$('refreshTreeBtn').addEventListener('click', refreshTree);
$('newFileBtn').addEventListener('click', async () => {
  const name = prompt('Имя нового файла (например app.py или index.html):');
  if (!name || !name.trim()) return;
  await fetch('/api/fs/write', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ path: name.trim(), content: '' }) });
  await refreshTree();
  openFile(name.trim());
});
$('newFolderBtn').addEventListener('click', async () => {
  const name = prompt('Имя новой папки (например src или assets):');
  if (!name || !name.trim()) return;
  await fetch('/api/fs/mkdir', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ path: name.trim() }) });
  expandedDirs.add(name.trim());
  refreshTree();
});

$('codeArea').addEventListener('input', () => {
  const cur = openTabs.find(t => t.path === activeTabPath);
  if (cur) { cur.content = $('codeArea').value; cur.dirty = cur.content !== cur.savedContent; renderTabs(); }
  updateGutter();
});
$('codeArea').addEventListener('scroll', () => { $('codeGutter').scrollTop = $('codeArea').scrollTop; });
$('codeArea').addEventListener('keydown', (e) => {
  if (e.key === 'Tab') {
    e.preventDefault();
    const ta = $('codeArea'), s = ta.selectionStart, end = ta.selectionEnd;
    ta.value = ta.value.slice(0, s) + '  ' + ta.value.slice(end);
    ta.selectionStart = ta.selectionEnd = s + 2;
    ta.dispatchEvent(new Event('input'));
  } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') {
    e.preventDefault(); saveActiveFile();
  }
});
$('saveFileBtn').addEventListener('click', saveActiveFile);
$('togglePreviewBtn').addEventListener('click', () => togglePreview());
$('reloadPreviewBtn').addEventListener('click', updatePreview);
$('closePreviewBtn').addEventListener('click', () => togglePreview(false));
$('runCurrentBtn').addEventListener('click', async () => {
  const cur = openTabs.find(t => t.path === activeTabPath);
  if (!cur) return;
  if (cur.dirty) await saveActiveFile();
  const ext = cur.path.split('.').pop().toLowerCase();
  const p = cur.path.replace(/"/g, '\\"');
  if (ext === 'py') runUserTerminalCommand(`python "${p}"`);
  else if (ext === 'js') runUserTerminalCommand(`node "${p}"`);
  else if (ext === 'ps1') runUserTerminalCommand(`powershell -File "${p}"`);
  else if (ext === 'bat') runUserTerminalCommand(`cmd /c "${p}"`);
  else if (ext === 'rs') runUserTerminalCommand(`cargo run`);
});

$('termInput').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') { e.preventDefault(); runUserTerminalCommand($('termInput').value); }
});
$('searchInput').addEventListener('keydown', (e) => { if (e.key === 'Enter') runSearch(); });
$('searchGoBtn').addEventListener('click', runSearch);

// Mode switching
const MODE_HINTS = {
  agent: '⚡ Агент IDE: файлы + терминал + автопочинка до 10 шагов',
  chat: '💬 Живой чат: естественный диалог + 64K SSD память + 3D Лаб',
  dream: '🔬 Учёный: 3 этапа физики, самокритика и расчёты Python 3.12'
};
document.querySelectorAll('.mode-pill').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.mode-pill').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    currentMode = btn.dataset.mode;
    $('modeHint').textContent = MODE_HINTS[currentMode] || '';
  });
});

document.querySelectorAll('.q-chip').forEach(btn => {
  btn.addEventListener('click', () => sendMessage(btn.dataset.prompt));
});

$('sendBtn').addEventListener('click', () => sendMessage());
$('input').addEventListener('input', () => {
  const ta = $('input'); ta.style.height = 'auto'; ta.style.height = Math.min(140, ta.scrollHeight) + 'px';
});
$('input').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
});

$('newChatBtn').addEventListener('click', async () => {
  if (busy) return;
  await fetch('/api/clear', { method: 'POST' }).catch(() => {});
  $('chatInner').innerHTML = '';
  const es = document.createElement('div');
  es.className = 'empty-state'; es.id = 'emptyState';
  es.innerHTML = '<h2>Новый диалог начат</h2><p>Рабочая папка и файлы на месте — пиши новую задачу!</p>';
  $('chatInner').appendChild(es);
});

// Workspace modal
$('workspacePill').addEventListener('click', () => {
  $('wsModalErr').textContent = '';
  $('wsPathInput').value = workspaceRoot;
  $('wsNewProjInput').value = '';
  $('wsModal').classList.add('open');
});
$('wsCancelBtn').addEventListener('click', () => $('wsModal').classList.remove('open'));
$('wsOpenBtn').addEventListener('click', async () => {
  const p = $('wsPathInput').value.trim();
  if (!p) return;
  const r = await fetch('/api/workspace', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ path: p }) });
  const d = await r.json();
  if (!d.ok) { $('wsModalErr').textContent = d.error || 'Не удалось открыть папку'; return; }
  openTabs = []; activeTabPath = null; modifiedByAgent.clear(); renderTabs();
  $('wsModal').classList.remove('open');
  refreshWorkspace();
});
$('wsCreateBtn').addEventListener('click', async () => {
  const name = $('wsNewProjInput').value.trim();
  if (!name) return;
  const r = await fetch('/api/workspace', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ new_project: name }) });
  const d = await r.json();
  if (!d.ok) { $('wsModalErr').textContent = d.error || 'Не удалось создать проект'; return; }
  openTabs = []; activeTabPath = null; modifiedByAgent.clear(); renderTabs();
  $('wsModal').classList.remove('open');
  refreshWorkspace();
});

$('shutdownBtn').addEventListener('click', async () => {
  if (!confirm('Выключить DualWeight и полностью освободить видеокарту (0 MB VRAM)?')) return;
  serverAlive = false;
  labViewport.closePane();
  if (vitalsSource) { try { vitalsSource.close(); } catch {} }
  await fetch('/api/shutdown', { method: 'POST' }).catch(() => {});
  document.body.innerHTML = '<div style="display:flex;height:100vh;align-items:center;justify-content:center;flex-direction:column;gap:10px;color:#cbd5e1;font-family:Segoe UI,sans-serif;"><h2>DualWeight остановлен</h2><p style="color:#8b93a8;">Видеокарта полностью освобождена (0 MB VRAM). Окно можно закрыть.</p></div>';
});

// Tactile typing rhythm sensor (only rhythm/presence, NEVER unsent text!)
let keyCount = 0, bsCount = 0, lastSenseMs = 0, senseTimer = null;
function sendSense(present, typing) {
  if (!serverAlive) return;
  const now = Date.now(), dt = Math.max(0.4, (now - (lastSenseMs || now - 1000)) / 1000);
  const cps = typing ? Math.min(20, keyCount / dt) : 0, bs = bsCount;
  keyCount = 0; bsCount = 0; lastSenseMs = now;
  fetch('/api/sense', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ present, typing, cps, backspaces: bs }) }).catch(() => {});
}
$('input').addEventListener('keydown', (e) => {
  if (e.key === 'Backspace' || e.key === 'Delete') bsCount++; else if (e.key.length === 1) keyCount++;
  const now = Date.now();
  if (now - lastSenseMs > 1100) sendSense(!document.hidden, true);
  clearTimeout(senseTimer);
  senseTimer = setTimeout(() => sendSense(!document.hidden, false), 2600);
});
document.addEventListener('visibilitychange', () => sendSense(!document.hidden, false));

// Boot IDE
refreshWorkspace();
loadHistory();
connectVitals();
fetch('/api/status').then(r => r.json()).then(updateVitals).catch(() => {});
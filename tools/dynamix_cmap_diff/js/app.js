/**
 * Dynamix CMap 谱面多版本可视化对比工具 —— 主交互控制器
 */
(function () {
  'use strict';

  const MAX_CHARTS = 4;
  const MAX_SEGMENTS = 4;

  const state = {
    charts: [],
    refId: null,
    alignMode: 'bar', // 'bar' | 'sec'
    showSides: true,
    highlightDiff: true,
    diffTolerance: 'strict', // 'strict' | 'loose'
    segments: [{ id: 'seg_1', startBar: 16, endBar: 24, label: '对比段 1' }],
    activeTab: 'overview',
    selectedWindowCandId: null,
    analysis: null,
    hovered: null, // { segId, chartId, uid }
    panelHits: new Map(), // segId -> { canvas, width, height, hitBoxes, seg }
  };

  let segSeq = 2;
  let toastTimer = null;

  const dom = {
    dropZone: document.getElementById('dropZone'),
    fileInput: document.getElementById('fileInput'),
    emptyUploadBtn: document.getElementById('emptyUploadBtn'),
    chartCountBadge: document.getElementById('chartCountBadge'),
    versionList: document.getElementById('versionList'),
    warningBox: document.getElementById('warningBox'),
    highlightDiffToggle: document.getElementById('highlightDiffToggle'),
    toleranceGroup: document.getElementById('toleranceGroup'),
    segmentCountBadge: document.getElementById('segmentCountBadge'),
    segmentControlsList: document.getElementById('segmentControlsList'),
    findHotspotsBtn: document.getElementById('findHotspotsBtn'),
    addSegmentBtn: document.getElementById('addSegmentBtn'),
    emptyState: document.getElementById('emptyState'),
    panelsContainer: document.getElementById('panelsContainer'),
    diagnosticsSection: document.getElementById('diagnosticsSection'),
    tabOverview: document.getElementById('tabOverview'),
    tabAlignment: document.getElementById('tabAlignment'),
    tabWindows: document.getElementById('tabWindows'),
    exportTitleInput: document.getElementById('exportTitleInput'),
    exportScaleSelect: document.getElementById('exportScaleSelect'),
    exportPngBtn: document.getElementById('exportPngBtn'),
    toastBar: document.getElementById('toastBar'),
    noteTooltip: document.getElementById('noteTooltip'),
  };

  function showToast(msg, type = 'info') {
    dom.toastBar.textContent = msg;
    dom.toastBar.className = `toast-bar ${type}`;
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      dom.toastBar.classList.add('hidden');
    }, 4200);
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function fmtPct(v) {
    return `${(v * 100).toFixed(1)}%`;
  }

  function scoreClass(f1) {
    if (f1 >= 0.9) return 'score-good';
    if (f1 >= 0.75) return 'score-mid';
    return 'score-bad';
  }

  function formatNumber(n) {
    return n.toLocaleString('zh-CN');
  }

  function getGlobalMaxBar() {
    if (state.charts.length === 0) return 64;
    return Math.max(8, ...state.charts.map((c) => c.stats.maxBar));
  }

  function clampSegmentRange(start, end) {
    const maxB = getGlobalMaxBar();
    let s = Number.isFinite(start) ? Math.max(0, Math.round(start * 4) / 4) : 0;
    let e = Number.isFinite(end) ? Math.round(end * 4) / 4 : s + 8;
    if (e <= s + 0.5) e = s + 1;
    if (e > maxB + 8) {
      e = maxB + 8;
      if (s >= e) s = Math.max(0, e - 8);
    }
    return { startBar: s, endBar: e };
  }

  function recomputeAnalysis() {
    state.analysis = CMapMetrics.analyzeAll(state.charts, state.refId, {
      includeSides: state.showSides,
    });
    const candIds = state.charts
      .filter((c) => c.id !== state.refId)
      .map((c) => c.id);
    if (!candIds.includes(state.selectedWindowCandId)) {
      state.selectedWindowCandId = candIds[0] || null;
    }
  }

  function syncToolbarButtons() {
    dom.chartCountBadge.textContent = `${state.charts.length} / ${MAX_CHARTS}`;
    dom.segmentCountBadge.textContent = `${state.segments.length} / ${MAX_SEGMENTS}`;
    dom.addSegmentBtn.disabled = state.segments.length >= MAX_SEGMENTS;
    dom.exportPngBtn.disabled = state.charts.length < 1;
    dom.findHotspotsBtn.disabled =
      state.charts.length < 2 || !state.analysis || !state.analysis.hasRef || state.analysis.hotspots.length === 0;
    dom.toleranceGroup.style.opacity = state.highlightDiff ? '1' : '0.45';
  }

  async function handleFiles(fileList) {
    const files = Array.from(fileList || []).filter((f) =>
      f.name.toLowerCase().endsWith('.xml') || f.type.includes('xml')
    );
    if (files.length === 0) {
      showToast('请选择 Dynamix `.xml` 格式的谱面文件', 'warn');
      return;
    }

    const remain = MAX_CHARTS - state.charts.length;
    if (remain <= 0) {
      showToast(`最多同时对比 ${MAX_CHARTS} 份谱面，请先删除不需要的版本`, 'warn');
      return;
    }

    const targets = files.slice(0, remain);
    if (files.length > remain) {
      showToast(`最多支持 ${MAX_CHARTS} 份谱面，本次仅导入前 ${remain} 份`, 'warn');
    }

    let imported = 0;
    const errors = [];
    for (const file of targets) {
      try {
        const text = await file.text();
        const chart = CMapParser.parseCMapXML(text, file.name);
        state.charts.push(chart);
        imported++;
      } catch (err) {
        errors.push(`${file.name}：${err.message}`);
      }
    }

    if (imported > 0) {
      // 如果未设置基准谱且当前已有 2 份及以上，自动默认最后一份为基准参考谱（符合“旧版/新版/精修版”习惯）
      if (!state.refId && state.charts.length >= 2) {
        state.refId = state.charts[state.charts.length - 1].id;
      } else if (!state.refId && state.charts.length === 1) {
        state.refId = state.charts[0].id;
      }

      // 如果当前首个段超出新谱面长度，自动调整到有音符的前 8 小节
      const maxB = getGlobalMaxBar();
      const firstChart = state.charts[0];
      if (state.segments.length === 1 && state.segments[0].startBar >= maxB) {
        const s = Math.max(0, Math.floor(firstChart.stats.minBar));
        state.segments[0].startBar = s;
        state.segments[0].endBar = s + 8;
      }

      // 自动以曲名更新默认导出标题
      if (dom.exportTitleInput.value === 'Dynamix CMap 谱面多版本对比图' && firstChart.mapPath) {
        dom.exportTitleInput.value = `${firstChart.mapPath} — CMap 多版本对比图`;
      }

      renderAll();
      if (errors.length === 0) {
        showToast(`成功导入 ${imported} 份谱面文件`, 'success');
      } else {
        showToast(`已导入 ${imported} 份；失败 ${errors.length} 份：${errors.join('；')}`, 'warn');
      }
    } else if (errors.length > 0) {
      showToast(`导入失败：${errors.join('；')}`, 'error');
    }
  }

  function renderVersionList() {
    if (state.charts.length === 0) {
      dom.versionList.innerHTML = '';
      dom.warningBox.classList.add('hidden');
      return;
    }

    const html = state.charts
      .map((c, idx) => {
        const isRef = c.id === state.refId;
        return `
          <div class="version-item ${isRef ? 'is-ref' : ''}" data-chart-id="${c.id}">
            <div class="version-top">
              <span class="lane-index">${idx + 1}</span>
              <input class="version-name-input" type="text" value="${escapeHtml(c.displayName)}" data-action="rename" placeholder="请输入版本名称" />
              <button class="icon-btn" data-action="up" title="上移泳道" ${idx === 0 ? 'disabled' : ''}>↑</button>
              <button class="icon-btn" data-action="down" title="下移泳道" ${idx === state.charts.length - 1 ? 'disabled' : ''}>↓</button>
              <button class="icon-btn danger" data-action="remove" title="移除此版本">×</button>
            </div>
            <div class="version-meta">
              <label class="ref-radio" title="将此版本设为基准参考谱，用于计算 F1 与漏采/误采">
                <input type="radio" name="refChart" value="${c.id}" ${isRef ? 'checked' : ''} data-action="setRef" />
                <span>${isRef ? '基准参考谱' : '设为基准'}</span>
              </label>
              <span>BPM ${c.bpm.toFixed(1)} · 物量 ${c.stats.totalNotes}</span>
            </div>
          </div>
        `;
      })
      .join('');

    dom.versionList.innerHTML = html;

    // 绑定事件
    dom.versionList.querySelectorAll('.version-item').forEach((el) => {
      const chartId = el.dataset.chartId;
      const idx = state.charts.findIndex((c) => c.id === chartId);
      if (idx === -1) return;

      el.querySelector('[data-action="rename"]').addEventListener('change', (e) => {
        const val = e.target.value.trim();
        if (val) {
          state.charts[idx].displayName = val;
        } else {
          e.target.value = state.charts[idx].displayName;
        }
        recomputeAnalysis();
        renderPanels();
        renderDiagnostics();
      });

      el.querySelector('[data-action="up"]').addEventListener('click', () => {
        if (idx <= 0) return;
        const tmp = state.charts[idx - 1];
        state.charts[idx - 1] = state.charts[idx];
        state.charts[idx] = tmp;
        renderAll();
      });

      el.querySelector('[data-action="down"]').addEventListener('click', () => {
        if (idx >= state.charts.length - 1) return;
        const tmp = state.charts[idx + 1];
        state.charts[idx + 1] = state.charts[idx];
        state.charts[idx] = tmp;
        renderAll();
      });

      el.querySelector('[data-action="remove"]').addEventListener('click', () => {
        state.charts.splice(idx, 1);
        if (state.refId === chartId) {
          state.refId = state.charts.length > 0 ? state.charts[state.charts.length - 1].id : null;
        }
        renderAll();
      });

      el.querySelector('[data-action="setRef"]').addEventListener('change', () => {
        state.refId = chartId;
        renderAll();
      });
    });

    // 解析告警
    const warnings = [];
    for (const c of state.charts) {
      for (const w of c.warnings) {
        warnings.push(`【${c.displayName}】${w}`);
      }
    }
    if (warnings.length > 0) {
      dom.warningBox.innerHTML = warnings.map((w) => `<div>⚠ ${escapeHtml(w)}</div>`).join('');
      dom.warningBox.classList.remove('hidden');
    } else {
      dom.warningBox.classList.add('hidden');
    }
  }

  function renderSegmentControls() {
    const html = state.segments
      .map(
        (seg, idx) => `
          <div class="seg-control-card" data-seg-id="${seg.id}">
            <div class="seg-control-top">
              <input class="seg-label-input" type="text" value="${escapeHtml(seg.label)}" data-action="label" placeholder="对比段名称" />
              <button class="icon-btn danger" data-action="removeSeg" title="删除该对比段" ${
                state.segments.length <= 1 ? 'disabled' : ''
              }>×</button>
            </div>
            <div class="seg-range-row">
              <span>Bar</span>
              <input class="seg-num-input" type="number" step="1" min="0" value="${seg.startBar}" data-action="start" aria-label="起始小节" />
              <span>–</span>
              <input class="seg-num-input" type="number" step="1" min="1" value="${seg.endBar}" data-action="end" aria-label="结束小节" />
              <div class="seg-mini-tools">
                <button class="icon-btn" data-action="prev" title="向左平移 4 小节">←</button>
                <button class="icon-btn" data-action="next" title="向右平移 4 小节">→</button>
              </div>
            </div>
          </div>
        `
      )
      .join('');

    dom.segmentControlsList.innerHTML = html;

    dom.segmentControlsList.querySelectorAll('.seg-control-card').forEach((el) => {
      const segId = el.dataset.segId;
      const seg = state.segments.find((s) => s.id === segId);
      if (!seg) return;

      el.querySelector('[data-action="label"]').addEventListener('change', (e) => {
        seg.label = e.target.value.trim() || `对比段 ${state.segments.indexOf(seg) + 1}`;
        renderPanels();
      });

      el.querySelector('[data-action="start"]').addEventListener('change', (e) => {
        const nextStart = Number.parseFloat(e.target.value);
        const span = Math.max(1, seg.endBar - seg.startBar);
        const r = clampSegmentRange(nextStart, nextStart + span);
        seg.startBar = r.startBar;
        seg.endBar = Math.max(seg.startBar + 1, seg.endBar <= seg.startBar ? r.endBar : seg.endBar);
        renderSegmentControls();
        renderPanels();
      });

      el.querySelector('[data-action="end"]').addEventListener('change', (e) => {
        const nextEnd = Number.parseFloat(e.target.value);
        const r = clampSegmentRange(seg.startBar, nextEnd);
        seg.startBar = r.startBar;
        seg.endBar = r.endBar;
        renderSegmentControls();
        renderPanels();
      });

      el.querySelector('[data-action="prev"]').addEventListener('click', () => shiftSegment(segId, -4));
      el.querySelector('[data-action="next"]').addEventListener('click', () => shiftSegment(segId, 4));
      el.querySelector('[data-action="removeSeg"]').addEventListener('click', () => {
        if (state.segments.length <= 1) return;
        state.segments = state.segments.filter((s) => s.id !== segId);
        renderSegmentControls();
        renderPanels();
        syncToolbarButtons();
      });
    });
  }

  function shiftSegment(segId, delta) {
    const seg = state.segments.find((s) => s.id === segId);
    if (!seg) return;
    const span = seg.endBar - seg.startBar;
    let newStart = seg.startBar + delta;
    if (newStart < 0) newStart = 0;
    const r = clampSegmentRange(newStart, newStart + span);
    seg.startBar = r.startBar;
    seg.endBar = r.startBar + span;
    renderSegmentControls();
    renderPanels();
  }

  function zoomSegment(segId, factor) {
    const seg = state.segments.find((s) => s.id === segId);
    if (!seg) return;
    const center = (seg.startBar + seg.endBar) / 2;
    const span = Math.max(2, Math.min(32, Math.round((seg.endBar - seg.startBar) * factor)));
    let newStart = Math.max(0, Math.round(center - span / 2));
    seg.startBar = newStart;
    seg.endBar = newStart + span;
    renderSegmentControls();
    renderPanels();
  }

  function buildPanelSummaryChip(seg) {
    if (!state.analysis || !state.analysis.hasRef || state.charts.length < 2) {
      return '';
    }
    const candidates = state.charts.filter((c) => c.id !== state.refId);
    const parts = [];
    for (const c of candidates) {
      const pair = state.analysis.pairs.get(c.id);
      if (!pair) continue;
      // 查找该小节段内候选音符与基准音符的匹配情况
      const startBar = seg.startBar;
      const endBar = seg.endBar;
      const refChart = state.analysis.refChart;
      const s0 = CMapParser.barToSec(refChart, startBar);
      const s1 = CMapParser.barToSec(refChart, endBar);
      const lanes = state.showSides ? ['front', 'left', 'right'] : ['front'];
      const rMatch =
        state.diffTolerance === 'strict' ? pair.refStrictMatch : pair.refLooseMatch;
      const cMatch =
        state.diffTolerance === 'strict' ? pair.candStrictMatch : pair.candLooseMatch;

      let rTotal = 0;
      let rTp = 0;
      let cTotal = 0;
      let cTp = 0;
      for (const lane of lanes) {
        for (const rn of refChart.lanes[lane]) {
          if (rn.bar >= startBar && rn.bar < endBar) {
            rTotal++;
            if (rMatch.has(rn.uid)) rTp++;
          }
        }
        for (const cn of c.lanes[lane]) {
          if (cn.sec >= s0 && cn.sec < s1) {
            cTotal++;
            if (cMatch.has(cn.uid)) cTp++;
          }
        }
      }
      const p = cTotal > 0 ? cTp / cTotal : rTotal === 0 ? 1 : 0;
      const r = rTotal > 0 ? rTp / rTotal : cTotal === 0 ? 1 : 0;
      const f1 = p + r > 0 ? (2 * p * r) / (p + r) : 0;
      const fp = Math.max(0, cTotal - cTp);
      const fn = Math.max(0, rTotal - rTp);
      parts.push(`${c.displayName}：F1 ${(f1 * 100).toFixed(1)}%（误${fp}/漏${fn}）`);
    }
    if (parts.length === 0) return '';
    return `<span class="panel-f1-chip">${escapeHtml(parts.join('  ·  '))}</span>`;
  }

  function redrawSinglePanel(segId) {
    const info = state.panelHits.get(segId);
    if (!info) return;
    const { canvas, width, seg } = info;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const laneHeight = state.charts.length >= 4 ? 104 : 114;
    const panelH = CMapRenderer.computePanelHeight(state.charts.length, laneHeight);

    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(panelH * dpr);
    canvas.style.width = `${width}px`;
    canvas.style.height = `${panelH}px`;

    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const res = CMapRenderer.drawSegmentPanel(ctx, {
      x: 0,
      y: 0,
      width,
      startBar: seg.startBar,
      endBar: seg.endBar,
      charts: state.charts,
      refId: state.refId,
      analysis: state.analysis,
      alignMode: state.alignMode,
      showSides: state.showSides,
      highlightDiff: state.highlightDiff,
      diffTolerance: state.diffTolerance,
      laneHeight,
      segmentTitle: `${seg.label}（Bar ${seg.startBar}–${seg.endBar}）`,
      collectHits: true,
      hoveredUid: state.hovered && state.hovered.segId === segId ? state.hovered.uid : null,
      hoveredChartId: state.hovered && state.hovered.segId === segId ? state.hovered.chartId : null,
    });

    info.hitBoxes = res.hitBoxes;
    info.height = panelH;
  }

  function renderPanels() {
    state.panelHits.clear();
    if (state.charts.length === 0) {
      dom.emptyState.classList.remove('hidden');
      dom.panelsContainer.classList.add('hidden');
      dom.panelsContainer.innerHTML = '';
      return;
    }

    dom.emptyState.classList.add('hidden');
    dom.panelsContainer.classList.remove('hidden');

    const html = state.segments
      .map(
        (seg, idx) => `
          <div class="panel-wrapper" data-panel-seg="${seg.id}">
            <div class="panel-toolbar">
              <div class="panel-toolbar-left">
                <span class="panel-tag">面板 ${idx + 1}</span>
                <strong>${escapeHtml(seg.label)}</strong>
                <span>Bar ${seg.startBar}–${seg.endBar}（跨 ${seg.endBar - seg.startBar} 小节）</span>
                ${buildPanelSummaryChip(seg)}
              </div>
              <div class="panel-toolbar-right">
                <button class="btn btn-secondary btn-sm" data-paction="prev" title="向左平移 4 小节">← 前移</button>
                <button class="btn btn-secondary btn-sm" data-paction="next" title="向右平移 4 小节">后移 →</button>
                <button class="btn btn-secondary btn-sm" data-paction="zoomIn" title="缩小跨度（放大细节）">放大 +</button>
                <button class="btn btn-secondary btn-sm" data-paction="zoomOut" title="扩大跨度（总览更多）">缩小 −</button>
                ${
                  state.segments.length > 1
                    ? '<button class="btn btn-secondary btn-sm" data-paction="del" title="移除此面板">删除</button>'
                    : ''
                }
              </div>
            </div>
            <div class="panel-canvas-wrap">
              <canvas class="panel-canvas" data-canvas-seg="${seg.id}"></canvas>
            </div>
          </div>
        `
      )
      .join('');

    dom.panelsContainer.innerHTML = html;

    dom.panelsContainer.querySelectorAll('.panel-wrapper').forEach((wrap) => {
      const segId = wrap.dataset.panelSeg;
      const seg = state.segments.find((s) => s.id === segId);
      if (!seg) return;

      wrap.querySelector('[data-paction="prev"]').addEventListener('click', () => shiftSegment(segId, -4));
      wrap.querySelector('[data-paction="next"]').addEventListener('click', () => shiftSegment(segId, 4));
      wrap.querySelector('[data-paction="zoomIn"]').addEventListener('click', () => zoomSegment(segId, 0.5));
      wrap.querySelector('[data-paction="zoomOut"]').addEventListener('click', () => zoomSegment(segId, 2));
      const delBtn = wrap.querySelector('[data-paction="del"]');
      if (delBtn) {
        delBtn.addEventListener('click', () => {
          state.segments = state.segments.filter((s) => s.id !== segId);
          renderSegmentControls();
          renderPanels();
          syncToolbarButtons();
        });
      }

      const canvas = wrap.querySelector('canvas');
      const canvasWrap = wrap.querySelector('.panel-canvas-wrap');
      const w = Math.max(560, canvasWrap.clientWidth || 920);
      state.panelHits.set(segId, { canvas, width: w, height: 300, hitBoxes: [], seg });
      redrawSinglePanel(segId);

      canvas.addEventListener('mousemove', (e) => handleCanvasHover(e, segId));
      canvas.addEventListener('mouseleave', () => {
        if (state.hovered && state.hovered.segId === segId) {
          state.hovered = null;
          redrawSinglePanel(segId);
        }
        dom.noteTooltip.classList.add('hidden');
      });
    });
  }

  function handleCanvasHover(event, segId) {
    const info = state.panelHits.get(segId);
    if (!info) return;
    const rect = info.canvas.getBoundingClientRect();
    const mx = event.clientX - rect.left;
    const my = event.clientY - rect.top;

    const hit = CMapRenderer.findHitNote(info.hitBoxes, mx, my);
    if (!hit) {
      if (state.hovered && state.hovered.segId === segId) {
        state.hovered = null;
        redrawSinglePanel(segId);
      }
      dom.noteTooltip.classList.add('hidden');
      return;
    }

    const needRedraw =
      !state.hovered ||
      state.hovered.segId !== segId ||
      state.hovered.uid !== hit.note.uid ||
      state.hovered.chartId !== hit.chart.id;
    if (needRedraw) {
      state.hovered = { segId, uid: hit.note.uid, chartId: hit.chart.id };
      redrawSinglePanel(segId);
    }

    const { note, chart, isRef, diffStatus, diffInfo } = hit;
    const laneLabel = CMapParser.LANE_LABELS[note.lane] || note.lane;
    const typeLabel = CMapParser.TYPE_LABELS[note.type] || note.type;
    const holdRow =
      note.type === 'HOLD'
        ? `<div class="tt-row"><span class="tt-key">长条长度</span><span class="tt-val">${note.holdBars.toFixed(
            4
          )} 小节（${(note.holdSec * 1000).toFixed(0)} ms）</span></div>`
        : '';

    let diffHtml = '';
    if (state.highlightDiff && state.analysis && state.analysis.hasRef) {
      const tolText = state.diffTolerance === 'strict' ? '±30ms' : '±80ms';
      if (diffStatus === 'fp') {
        diffHtml = `<div class="tt-diff fp">● 差异判定：误采（${tolText} 内基准谱无对应音符）</div>`;
      } else if (diffStatus === 'fn') {
        const who = diffInfo && diffInfo.missedBy ? diffInfo.missedBy.join('、') : '候选谱';
        diffHtml = `<div class="tt-diff fn">○ 差异判定：漏采（以下版本缺失：${escapeHtml(who)}）</div>`;
      } else if (diffStatus === 'matched') {
        const msStr =
          !isRef && diffInfo && Number.isFinite(diffInfo.diffMs)
            ? `，时差 ${diffInfo.diffMs >= 0 ? '+' : ''}${diffInfo.diffMs.toFixed(1)} ms`
            : '';
        diffHtml = `<div class="tt-diff matched">✓ 差异判定：已对齐（${tolText}${msStr}）</div>`;
      }
    }

    dom.noteTooltip.innerHTML = `
      <div class="tt-header">
        <span class="tt-version">${escapeHtml(chart.displayName)}${isRef ? '（基准）' : ''}</span>
        <span class="tt-lane">${laneLabel}轨</span>
      </div>
      <div class="tt-row"><span class="tt-key">键型</span><span class="tt-val">${typeLabel}</span></div>
      <div class="tt-row"><span class="tt-key">精确小节</span><span class="tt-val">Bar ${note.bar.toFixed(5)}</span></div>
      <div class="tt-row"><span class="tt-key">绝对时间</span><span class="tt-val">${note.sec.toFixed(3)} 秒</span></div>
      <div class="tt-row"><span class="tt-key">拍子细分</span><span class="tt-val">${escapeHtml(note.subdiv.label)}</span></div>
      <div class="tt-row"><span class="tt-key">中心坐标 / 键宽</span><span class="tt-val">${note.centerPos.toFixed(
        2
      )} / ${note.width.toFixed(2)}（左缘 ${note.position.toFixed(2)}）</span></div>
      ${holdRow}
      <div class="tt-row"><span class="tt-key">音符 ID</span><span class="tt-val">#${note.id}</span></div>
      ${diffHtml}
    `;
    dom.noteTooltip.classList.remove('hidden');

    // 智能定位，防止溢出视口
    const pad = 14;
    const tw = dom.noteTooltip.offsetWidth || 250;
    const th = dom.noteTooltip.offsetHeight || 190;
    let left = event.clientX + pad;
    let top = event.clientY + pad;
    if (left + tw > window.innerWidth - 10) left = event.clientX - tw - pad;
    if (top + th > window.innerHeight - 10) top = event.clientY - th - pad;
    dom.noteTooltip.style.left = `${Math.max(8, left)}px`;
    dom.noteTooltip.style.top = `${Math.max(8, top)}px`;
  }

  function renderOverviewTab() {
    const refChart = state.charts.find((c) => c.id === state.refId) || null;
    const rows = state.charts
      .map((c) => {
        const st = c.stats;
        const isRef = refChart && c.id === refChart.id;
        const offsetDiffMs = refChart ? (c.offsetSec - refChart.offsetSec) * 1000 : 0;
        const offsetText = isRef
          ? `${st.offsetMs.toFixed(1)} ms（基准）`
          : `${st.offsetMs.toFixed(1)} ms（${offsetDiffMs >= 0 ? '+' : ''}${offsetDiffMs.toFixed(1)} ms）`;
        const leftLabel = CMapParser.REGION_LABELS[c.leftRegion] || c.leftRegion;
        const rightLabel = CMapParser.REGION_LABELS[c.rightRegion] || c.rightRegion;
        const nestTooltip = `同面交叠 Hold 对数：${st.holdOverlapPairs}；涉及嵌套的 Hold 数：${st.holdNestedCount}；内部夹杂其他音符的 Hold 数：${st.holdsWithInnerNotes}`;
        return `
          <tr>
            <td><strong>${escapeHtml(c.displayName)}</strong>${
              isRef ? '<span class="ref-pill">基准</span>' : ''
            }</td>
            <td class="num">${c.bpm.toFixed(2)}</td>
            <td class="num">${offsetText}</td>
            <td>${leftLabel} / ${rightLabel}</td>
            <td class="num">${formatNumber(st.totalNotes)}</td>
            <td class="num">${st.byLane.front} / ${st.byLane.left} / ${st.byLane.right}</td>
            <td class="num">${st.byType.NORMAL} / ${st.byType.CHAIN} / ${st.byType.HOLD}</td>
            <td class="num">${st.avgHoldBars.toFixed(3)} 小节（${st.avgHoldMs.toFixed(0)} ms）</td>
            <td class="num" title="${nestTooltip}">${st.holdOverlapPairs} 对（${st.holdsWithInnerNotes} 夹键）</td>
          </tr>
        `;
      })
      .join('');

    dom.tabOverview.innerHTML = `
      <div class="table-scroll">
        <table class="data-table">
          <thead>
            <tr>
              <th>版本名称</th>
              <th class="num">BPM</th>
              <th class="num">Offset（相对基准差值）</th>
              <th>左 / 右侧板</th>
              <th class="num">总物量</th>
              <th class="num">正 / 左 / 右物量</th>
              <th class="num">蓝 / 红 / 长条</th>
              <th class="num">Hold 平均长度</th>
              <th class="num">交错嵌套（黄条塞黄条）</th>
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
      <p class="helper-text">说明：总物量已自动剔除与 HOLD 配对成功的 SUB 尾音符；「Offset」由 &lt;m_timeOffset&gt; × (60 / m_barPerMin) 折算为毫秒；「交错嵌套」统计同落键面内时间区间交叠的长条对数及内部夹杂其他音符的长条数。</p>
    `;
  }

  function renderAlignmentTab() {
    if (!state.analysis || !state.analysis.hasRef || state.charts.length < 2) {
      dom.tabAlignment.innerHTML =
        '<div class="note-hint">请至少导入 2 份谱面并指定其中 1 份为「基准参考谱」，即可查看严格（±30ms）与宽松（±80ms）对齐 P/R/F1 以及 1/12、1/32 细分对比。</div>';
      return;
    }

    const refChart = state.analysis.refChart;
    const rows = state.charts
      .map((c) => {
        const st = c.stats;
        if (c.id === refChart.id) {
          return `
            <tr>
              <td><strong>${escapeHtml(c.displayName)}</strong><span class="ref-pill">基准</span></td>
              <td class="num">—</td>
              <td class="num">—</td>
              <td class="num">—</td>
              <td class="num">—</td>
              <td class="num">—</td>
              <td class="num">—</td>
              <td class="num">—</td>
              <td class="num">${st.count12}</td>
              <td class="num">${st.count32}</td>
            </tr>
          `;
        }
        const pair = state.analysis.pairs.get(c.id);
        const s = pair.overall.strict;
        const l = pair.overall.loose;
        return `
          <tr>
            <td><strong>${escapeHtml(c.displayName)}</strong></td>
            <td class="num">${fmtPct(s.precision)}</td>
            <td class="num">${fmtPct(s.recall)}</td>
            <td class="num ${scoreClass(s.f1)}">${fmtPct(s.f1)}</td>
            <td class="num">${s.fp} / ${s.fn}</td>
            <td class="num">${fmtPct(l.precision)}</td>
            <td class="num">${fmtPct(l.recall)}</td>
            <td class="num ${scoreClass(l.f1)}">${fmtPct(l.f1)}</td>
            <td class="num">${st.count12}（${st.count12 - refChart.stats.count12 >= 0 ? '+' : ''}${
              st.count12 - refChart.stats.count12
            }）</td>
            <td class="num">${st.count32}（${st.count32 - refChart.stats.count32 >= 0 ? '+' : ''}${
              st.count32 - refChart.stats.count32
            }）</td>
          </tr>
        `;
      })
      .join('');

    dom.tabAlignment.innerHTML = `
      <div class="table-scroll">
        <table class="data-table">
          <thead>
            <tr>
              <th>版本名称</th>
              <th class="num">严格 P（±30ms）</th>
              <th class="num">严格 R（±30ms）</th>
              <th class="num">严格 F1</th>
              <th class="num">严格 误 / 漏</th>
              <th class="num">宽松 P（±80ms）</th>
              <th class="num">宽松 R（±80ms）</th>
              <th class="num">宽松 F1</th>
              <th class="num">1/12 三连音数</th>
              <th class="num">1/32 音符数</th>
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
      <p class="helper-text">当前对齐评估范围：${
        state.showSides ? '正面 + 左侧 + 右侧（按同落键面一对一最近邻匹配）' : '仅正面（按同落键面一对一最近邻匹配）'
      }；时间差按绝对音频秒数计算，括号内为相对基准谱的数量差。</p>
    `;
  }

  function renderWindowsTab() {
    if (!state.analysis || !state.analysis.hasRef || state.charts.length < 2) {
      dom.tabWindows.innerHTML =
        '<div class="note-hint">请至少导入 2 份谱面并指定「基准参考谱」，以查看每 8 小节分段差异明细。</div>';
      return;
    }

    const candidates = state.charts.filter((c) => c.id !== state.refId);
    const activeCandId = state.selectedWindowCandId || candidates[0].id;
    const pair = state.analysis.pairs.get(activeCandId);
    if (!pair) return;

    const hotspotSet = new Set(state.analysis.hotspots.map((h) => h.startBar));

    const optionsHtml = candidates
      .map(
        (c) =>
          `<option value="${c.id}" ${c.id === activeCandId ? 'selected' : ''}>${escapeHtml(
            c.displayName
          )}</option>`
      )
      .join('');

    const rowsHtml = pair.windows
      .filter((w) => w.refCount > 0 || w.candCount > 0)
      .map((w) => {
        const isHot = hotspotSet.has(w.startBar);
        return `
          <tr class="clickable-row ${isHot ? 'hotspot-row' : ''}" data-jump-start="${w.startBar}" data-jump-end="${w.endBar}" title="点击定位到此 8 小节对比段">
            <td>Bar ${w.startBar}–${w.endBar}${isHot ? '<span class="hotspot-pill">热点</span>' : ''}</td>
            <td class="num">${w.refCount} / ${w.candCount}</td>
            <td class="num">${fmtPct(w.strict.precision)} / ${fmtPct(w.strict.recall)}</td>
            <td class="num ${scoreClass(w.strict.f1)}">${fmtPct(w.strict.f1)}</td>
            <td class="num">${w.strict.fp} / ${w.strict.fn}</td>
            <td class="num">${fmtPct(w.loose.precision)} / ${fmtPct(w.loose.recall)}</td>
            <td class="num ${scoreClass(w.loose.f1)}">${fmtPct(w.loose.f1)}</td>
            <td class="num">${w.ref12} / ${w.cand12}</td>
            <td class="num">${w.ref32} / ${w.cand32}</td>
          </tr>
        `;
      })
      .join('');

    dom.tabWindows.innerHTML = `
      <div class="sub-bar-controls">
        <div class="inline-field">
          <span>当前查看候选谱：</span>
          <select id="windowCandSelect">${optionsHtml}</select>
        </div>
        <span class="helper-text" style="margin:0">提示：点击表格任意一行，可快速将「面板 1」跳转到该 8 小节区间。</span>
      </div>
      <div class="table-scroll">
        <table class="data-table">
          <thead>
            <tr>
              <th>小节区间</th>
              <th class="num">基准 / 候选物量</th>
              <th class="num">严格 P / R</th>
              <th class="num">严格 F1</th>
              <th class="num">严格 误 / 漏</th>
              <th class="num">宽松 P / R</th>
              <th class="num">宽松 F1</th>
              <th class="num">1/12（基准/候选）</th>
              <th class="num">1/32（基准/候选）</th>
            </tr>
          </thead>
          <tbody>${rowsHtml || '<tr><td colspan="9" class="note-hint">暂无数据</td></tr>'}</tbody>
        </table>
      </div>
    `;

    const sel = document.getElementById('windowCandSelect');
    if (sel) {
      sel.addEventListener('change', (e) => {
        state.selectedWindowCandId = e.target.value;
        renderWindowsTab();
      });
    }

    dom.tabWindows.querySelectorAll('tr[data-jump-start]').forEach((tr) => {
      tr.addEventListener('click', () => {
        const s = Number.parseFloat(tr.dataset.jumpStart);
        const e = Number.parseFloat(tr.dataset.jumpEnd);
        state.segments[0].startBar = s;
        state.segments[0].endBar = e;
        state.segments[0].label = `定位段 Bar ${s}–${e}`;
        renderSegmentControls();
        renderPanels();
        dom.panelsContainer.scrollIntoView({ behavior: 'smooth', block: 'start' });
        showToast(`已定位到 Bar ${s}–${e}`, 'info');
      });
    });
  }

  function renderDiagnostics() {
    if (state.charts.length === 0) {
      dom.diagnosticsSection.classList.add('hidden');
      return;
    }
    dom.diagnosticsSection.classList.remove('hidden');
    renderOverviewTab();
    renderAlignmentTab();
    renderWindowsTab();
  }

  function renderAll() {
    recomputeAnalysis();
    syncToolbarButtons();
    renderVersionList();
    renderSegmentControls();
    renderPanels();
    renderDiagnostics();
  }

  function applyTop4Hotspots() {
    if (!state.analysis || !state.analysis.hasRef || state.analysis.hotspots.length === 0) {
      showToast('请先导入至少 2 份谱面并指定基准参考谱', 'warn');
      return;
    }
    state.segments = state.analysis.hotspots.map((h, i) => ({
      id: `seg_hot_${segSeq++}`,
      startBar: h.startBar,
      endBar: h.endBar,
      label: `热点段 ${i + 1}（差异 ${h.totalDiff} · F1 ${(h.avgStrictF1 * 100).toFixed(0)}%）`,
    }));
    renderSegmentControls();
    renderPanels();
    syncToolbarButtons();
    showToast(`已自动定位差异最大的 ${state.segments.length} 个 8 小节热点段`, 'success');
  }

  function exportHighResPng() {
    if (state.charts.length === 0) return;
    const scale = Number.parseInt(dom.exportScaleSelect.value, 10) || 2;
    const title = dom.exportTitleInput.value.trim() || 'Dynamix CMap 谱面多版本对比图';

    try {
      const canvas = CMapRenderer.renderExportCanvas({
        charts: state.charts,
        segments: state.segments,
        refId: state.refId,
        analysis: state.analysis,
        alignMode: state.alignMode,
        showSides: state.showSides,
        highlightDiff: state.highlightDiff,
        diffTolerance: state.diffTolerance,
        scale,
        title,
        logicalWidth: 1480,
      });

      const safeFile = title.replace(/[\\/:*?"<>|]+/g, '_').slice(0, 60);
      const fileName = `${safeFile}_${scale}x.png`;

      canvas.toBlob((blob) => {
        if (!blob) {
          showToast('导出失败：无法生成 PNG 图像数据', 'error');
          return;
        }
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = fileName;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 5000);
        showToast(
          `导出成功：${fileName}（${canvas.width} × ${canvas.height} 像素）`,
          'success'
        );
      }, 'image/png');
    } catch (err) {
      showToast(`导出失败：${err.message}`, 'error');
    }
  }

  function bindGlobalEvents() {
    // 上传与拖拽
    dom.dropZone.addEventListener('click', () => dom.fileInput.click());
    dom.dropZone.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        dom.fileInput.click();
      }
    });
    dom.emptyUploadBtn.addEventListener('click', () => dom.fileInput.click());
    dom.fileInput.addEventListener('change', (e) => {
      handleFiles(e.target.files);
      e.target.value = '';
    });

    ['dragenter', 'dragover'].forEach((evt) => {
      dom.dropZone.addEventListener(evt, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dom.dropZone.classList.add('dragover');
      });
    });
    ['dragleave', 'drop'].forEach((evt) => {
      dom.dropZone.addEventListener(evt, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dom.dropZone.classList.remove('dragover');
      });
    });
    dom.dropZone.addEventListener('drop', (e) => {
      if (e.dataTransfer && e.dataTransfer.files) {
        handleFiles(e.dataTransfer.files);
      }
    });

    // 全局拖拽防误跳转
    window.addEventListener('dragover', (e) => e.preventDefault());
    window.addEventListener('drop', (e) => e.preventDefault());

    // 对齐方式
    document.querySelectorAll('[data-align]').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('[data-align]').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        state.alignMode = btn.dataset.align;
        renderPanels();
      });
    });

    // 侧面显示
    document.querySelectorAll('[data-sides]').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('[data-sides]').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        state.showSides = btn.dataset.sides === 'all';
        renderAll();
      });
    });

    // 差异高亮开关
    dom.highlightDiffToggle.addEventListener('change', (e) => {
      state.highlightDiff = e.target.checked;
      syncToolbarButtons();
      renderPanels();
    });

    // 差异容差
    document.querySelectorAll('[data-tol]').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('[data-tol]').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        state.diffTolerance = btn.dataset.tol;
        renderPanels();
      });
    });

    // 对比段操作
    dom.addSegmentBtn.addEventListener('click', () => {
      if (state.segments.length >= MAX_SEGMENTS) return;
      const last = state.segments[state.segments.length - 1];
      const nextStart = last ? last.endBar : 0;
      const r = clampSegmentRange(nextStart, nextStart + 8);
      state.segments.push({
        id: `seg_${segSeq++}`,
        startBar: r.startBar,
        endBar: r.endBar,
        label: `对比段 ${state.segments.length + 1}`,
      });
      renderSegmentControls();
      renderPanels();
      syncToolbarButtons();
    });

    dom.findHotspotsBtn.addEventListener('click', applyTop4Hotspots);
    dom.exportPngBtn.addEventListener('click', exportHighResPng);

    // 体检面板标签页
    document.querySelectorAll('.tab-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.tab-btn').forEach((b) => {
          b.classList.remove('active');
          b.setAttribute('aria-selected', 'false');
        });
        btn.classList.add('active');
        btn.setAttribute('aria-selected', 'true');
        const tab = btn.dataset.tab;
        state.activeTab = tab;
        dom.tabOverview.classList.toggle('active', tab === 'overview');
        dom.tabAlignment.classList.toggle('active', tab === 'alignment');
        dom.tabWindows.classList.toggle('active', tab === 'windows');
      });
    });

    // 窗口缩放时重绘自适应宽度
    let resizeTimer = null;
    window.addEventListener('resize', () => {
      if (state.charts.length === 0) return;
      if (resizeTimer) clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => {
        state.panelHits.forEach((info, segId) => {
          const wrap = info.canvas.parentElement;
          if (!wrap) return;
          info.width = Math.max(560, wrap.clientWidth || 920);
          redrawSinglePanel(segId);
        });
      }, 120);
    });
  }

  // 初始化
  bindGlobalEvents();
  renderSegmentControls();
  syncToolbarButtons();
})();

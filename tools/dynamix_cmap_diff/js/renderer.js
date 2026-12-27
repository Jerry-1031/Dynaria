/**
 * 深色多轨横向卷帘对比图 高清 Canvas 渲染器
 * 同时支持交互预览（含鼠标悬停命中检测）与 2x/3x 高分辨率多段 PNG 导出
 */
(function (global) {
  'use strict';

  const FONT_STACK =
    '"PingFang SC", "Microsoft YaHei", "Noto Sans SC", system-ui, -apple-system, sans-serif';

  const COLORS = {
    canvasBg: '#0f172a',
    panelHeaderBg: '#111827',
    laneEven: '#1e293b',
    laneOdd: '#172033',
    laneBorder: '#334155',
    barLine: '#475569',
    beatLine: '#334155',
    textMain: '#f8fafc',
    textSub: '#cbd5e1',
    textMuted: '#94a3b8',
    frontNormal: '#22d3ee',
    frontChain: '#f43f5e',
    frontHold: '#facc15',
    leftChain: '#fb7185',
    leftPad: '#38bdf8',
    rightPad: '#a78bfa',
    rightHold: '#fbbf24',
    rightChain: '#fb7185',
    diffFP: '#ef4444',
    diffFN: '#f59e0b',
    refBadgeBg: '#0369a1',
    refBadgeText: '#e0f2fe',
    accent: '#38bdf8',
  };

  function getNoteColor(note, chart) {
    if (note.lane === 'front') {
      if (note.type === 'NORMAL') return COLORS.frontNormal;
      if (note.type === 'CHAIN') return COLORS.frontChain;
      if (note.type === 'HOLD') return COLORS.frontHold;
      return COLORS.frontNormal;
    }
    if (note.lane === 'left') {
      if (note.type === 'HOLD') return COLORS.rightHold;
      if (note.type === 'CHAIN' || chart.leftRegion === 'MIXER') return COLORS.leftChain;
      return COLORS.leftPad;
    }
    // right
    if (note.type === 'HOLD') return COLORS.rightHold;
    if (note.type === 'CHAIN' || chart.rightRegion === 'MIXER') return COLORS.rightChain;
    return COLORS.rightPad;
  }

  /**
   * 计算给定音符在当前对齐模式下映射到绘图坐标系的小节值（start, end）
   * - alignMode === 'bar': 直接使用音符自身小节坐标
   * - alignMode === 'sec': 使用基准谱（或首份谱面）的小节时间尺，将其他谱面的绝对秒数换算回该时间尺
   */
  function getAlignedRange(note, chart, anchorChart, alignMode) {
    if (alignMode !== 'sec' || !anchorChart || chart.id === anchorChart.id) {
      return { start: note.bar, end: note.endBar };
    }
    return {
      start: global.CMapParser.secToBar(anchorChart, note.sec),
      end: global.CMapParser.secToBar(anchorChart, note.endSec),
    };
  }

  function drawRoundedRect(ctx, x, y, w, h, r) {
    const radius = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + radius, y);
    ctx.arcTo(x + w, y, x + w, y + h, radius);
    ctx.arcTo(x + w, y + h, x, y + h, radius);
    ctx.arcTo(x, y + h, x, y, radius);
    ctx.arcTo(x, y, x + w, y, radius);
    ctx.closePath();
  }

  function drawDiamond(ctx, cx, cy, r) {
    ctx.beginPath();
    ctx.moveTo(cx, cy - r);
    ctx.lineTo(cx + r, cy);
    ctx.lineTo(cx, cy + r);
    ctx.lineTo(cx - r, cy);
    ctx.closePath();
  }

  function drawUpTriangle(ctx, cx, cy, size) {
    ctx.beginPath();
    ctx.moveTo(cx, cy - size * 0.72);
    ctx.lineTo(cx - size * 0.72, cy + size * 0.56);
    ctx.lineTo(cx + size * 0.72, cy + size * 0.56);
    ctx.closePath();
  }

  function drawDownTriangle(ctx, cx, cy, size) {
    ctx.beginPath();
    ctx.moveTo(cx, cy + size * 0.72);
    ctx.lineTo(cx - size * 0.72, cy - size * 0.56);
    ctx.lineTo(cx + size * 0.72, cy - size * 0.56);
    ctx.closePath();
  }

  function truncateText(ctx, text, maxWidth) {
    if (ctx.measureText(text).width <= maxWidth) return text;
    let s = text;
    while (s.length > 1 && ctx.measureText(s + '…').width > maxWidth) {
      s = s.slice(0, -1);
    }
    return s + '…';
  }

  function computePanelHeight(chartCount, laneHeight = 112, headerHeight = 36, axisHeight = 28) {
    return headerHeight + Math.max(1, chartCount) * laneHeight + axisHeight + 8;
  }

  /**
   * 渲染单个小节区间对比面板
   * 返回 hitBoxes 数组供鼠标悬浮提示使用
   */
  function drawSegmentPanel(ctx, params) {
    const {
      x = 0,
      y = 0,
      width,
      startBar,
      endBar,
      charts,
      refId,
      analysis,
      alignMode = 'bar',
      showSides = true,
      highlightDiff = true,
      diffTolerance = 'strict', // 'strict' | 'loose'
      laneHeight = 112,
      headerHeight = 36,
      axisHeight = 28,
      labelWidth = 176,
      rightPad = 24,
      segmentTitle = '',
      collectHits = false,
      hoveredUid = null,
      hoveredChartId = null,
    } = params;

    const hitBoxes = [];
    const anchorChart =
      charts.find((c) => c.id === refId) || charts[0] || null;
    const totalBars = Math.max(0.5, endBar - startBar);
    const plotX = x + labelWidth;
    const plotW = Math.max(200, width - labelWidth - rightPad);
    const barToX = (barVal) => plotX + ((barVal - startBar) / totalBars) * plotW;

    const panelH = computePanelHeight(charts.length, laneHeight, headerHeight, axisHeight);

    // 面板外框背景
    drawRoundedRect(ctx, x, y, width, panelH, 10);
    ctx.fillStyle = COLORS.canvasBg;
    ctx.fill();
    ctx.strokeStyle = '#334155';
    ctx.lineWidth = 1;
    ctx.stroke();

    // 面板标题条
    ctx.save();
    drawRoundedRect(ctx, x, y, width, headerHeight, 10);
    ctx.clip();
    ctx.fillStyle = COLORS.panelHeaderBg;
    ctx.fillRect(x, y, width, headerHeight);
    ctx.restore();

    ctx.beginPath();
    ctx.moveTo(x, y + headerHeight);
    ctx.lineTo(x + width, y + headerHeight);
    ctx.strokeStyle = '#293548';
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.font = `600 13px ${FONT_STACK}`;
    ctx.fillStyle = COLORS.textMain;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    const titleText =
      segmentTitle || `Bar ${startBar}–${endBar}`;
    ctx.fillText(titleText, x + 14, y + headerHeight / 2);

    // 右侧显示本段与基准谱的快速 F1 摘要或对齐信息
    if (anchorChart) {
      const s0 = global.CMapParser.barToSec(anchorChart, startBar);
      const s1 = global.CMapParser.barToSec(anchorChart, endBar);
      const alignLabel = alignMode === 'sec' ? '绝对秒数对齐' : '小节坐标对齐';
      const tolText = diffTolerance === 'strict' ? '±30ms' : '±80ms';
      let summaryText = `${s0.toFixed(2)}s – ${s1.toFixed(2)}s  |  ${alignLabel}`;
      if (highlightDiff && analysis && analysis.hasRef) {
        summaryText += `  |  差异判定 ${tolText}`;
      }
      ctx.font = `400 11.5px ${FONT_STACK}`;
      ctx.fillStyle = COLORS.textMuted;
      ctx.textAlign = 'right';
      ctx.fillText(summaryText, x + width - 14, y + headerHeight / 2);
    }

    const lanesTop = y + headerHeight;

    // 1. 绘制各版本泳道底色与左侧标签
    charts.forEach((chart, idx) => {
      const ly = lanesTop + idx * laneHeight;
      const isRef = chart.id === refId;

      // 泳道背景
      ctx.fillStyle = idx % 2 === 0 ? COLORS.laneEven : COLORS.laneOdd;
      ctx.fillRect(x + 1, ly, width - 2, laneHeight);

      // 左侧版本信息分隔线
      ctx.beginPath();
      ctx.moveTo(plotX, ly);
      ctx.lineTo(plotX, ly + laneHeight);
      ctx.strokeStyle = '#334155';
      ctx.lineWidth = 1;
      ctx.stroke();

      // 泳道底分隔线
      ctx.beginPath();
      ctx.moveTo(x + 1, ly + laneHeight);
      ctx.lineTo(x + width - 1, ly + laneHeight);
      ctx.strokeStyle = COLORS.laneBorder;
      ctx.lineWidth = 1;
      ctx.stroke();

      // 泳道中部 60% 轨道辅助微弱边界
      const midTop = ly + laneHeight * 0.2;
      const midBottom = ly + laneHeight * 0.8;
      ctx.fillStyle = 'rgba(15, 23, 42, 0.26)';
      ctx.fillRect(plotX, midTop, plotW, midBottom - midTop);

      // 正面 5 轨微弱参考线（0~5）
      ctx.save();
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.10)';
      ctx.lineWidth = 1;
      for (let p = 0; p <= 5; p++) {
        const py = midBottom - (p / 5) * (midBottom - midTop);
        ctx.beginPath();
        ctx.moveTo(plotX, py);
        ctx.lineTo(plotX + plotW, py);
        ctx.stroke();
      }
      ctx.restore();

      // 左侧版本标签文字
      ctx.textAlign = 'left';
      ctx.textBaseline = 'top';
      ctx.font = `600 13px ${FONT_STACK}`;
      ctx.fillStyle = COLORS.textMain;
      const maxNameW = labelWidth - 26;
      const laneName = truncateText(ctx, chart.displayName, maxNameW);
      ctx.fillText(laneName, x + 12, ly + 18);

      ctx.font = `400 11px ${FONT_STACK}`;
      ctx.fillStyle = COLORS.textMuted;
      ctx.fillText(
        `BPM ${chart.bpm.toFixed(2)}  |  偏移 ${(chart.offsetSec * 1000).toFixed(0)}ms`,
        x + 12,
        ly + 40
      );

      const regionShort = `${chart.leftRegion}/${chart.rightRegion}`;
      ctx.fillText(`物量 ${chart.stats.totalNotes}  |  侧板 ${regionShort}`, x + 12, ly + 58);

      if (isRef) {
        drawRoundedRect(ctx, x + 12, ly + 79, 58, 19, 4);
        ctx.fillStyle = COLORS.refBadgeBg;
        ctx.fill();
        ctx.font = `600 10.5px ${FONT_STACK}`;
        ctx.fillStyle = COLORS.refBadgeText;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('基准参考', x + 41, ly + 88.5);
      } else if (analysis && analysis.hasRef && analysis.pairs.has(chart.id)) {
        const pair = analysis.pairs.get(chart.id);
        const stat = diffTolerance === 'strict' ? pair.overall.strict : pair.overall.loose;
        ctx.font = `500 10.5px ${FONT_STACK}`;
        ctx.fillStyle = stat.f1 >= 0.9 ? '#4ade80' : stat.f1 >= 0.75 ? '#fbbf24' : '#f87171';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillText(
          `全曲 F1 ${(stat.f1 * 100).toFixed(1)}%  (误${stat.fp}/漏${stat.fn})`,
          x + 12,
          ly + 88
        );
      }
    });

    // 2. 绘制纵向网格（整数小节实线 #475569，四分拍虚线 #334155）
    const lanesHeight = charts.length * laneHeight;
    const firstIntBar = Math.floor(startBar);
    const lastIntBar = Math.ceil(endBar);

    // 根据像素密度决定四分拍是否过密
    const pxPerBar = plotW / totalBars;
    const drawBeats = pxPerBar >= 36;

    for (let b = firstIntBar; b <= lastIntBar; b++) {
      // 四分拍虚线
      if (drawBeats) {
        ctx.save();
        ctx.strokeStyle = COLORS.beatLine;
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        for (const sub of [0.25, 0.5, 0.75]) {
          const bv = b + sub;
          if (bv <= startBar || bv >= endBar) continue;
          const bx = barToX(bv);
          ctx.beginPath();
          ctx.moveTo(bx, lanesTop);
          ctx.lineTo(bx, lanesTop + lanesHeight);
          ctx.stroke();
        }
        ctx.restore();
      }

      // 整数小节实线
      if (b >= startBar - 1e-6 && b <= endBar + 1e-6) {
        const bx = barToX(b);
        ctx.beginPath();
        ctx.moveTo(bx, lanesTop);
        ctx.lineTo(bx, lanesTop + lanesHeight);
        ctx.strokeStyle = COLORS.barLine;
        ctx.lineWidth = 1.25;
        ctx.stroke();
      }
    }

    // 3. 绘制各泳道音符（先画 HOLD 延伸线，再画普通音符与起手头，确保层次清晰）
    charts.forEach((chart, idx) => {
      const ly = lanesTop + idx * laneHeight;
      const midTop = ly + laneHeight * 0.2;
      const midBottom = ly + laneHeight * 0.8;
      const midH = midBottom - midTop;
      const sideTopY = ly + Math.max(10, laneHeight * 0.1);
      const sideBottomY = ly + laneHeight - Math.max(10, laneHeight * 0.1);

      const isRef = chart.id === refId;
      const pair =
        !isRef && analysis && analysis.hasRef ? analysis.pairs.get(chart.id) : null;

      // 裁剪在当前绘图区内
      ctx.save();
      ctx.beginPath();
      ctx.rect(plotX, ly, plotW, laneHeight);
      ctx.clip();

      const visibleNotes = [];
      const activeLanes = showSides ? ['front', 'left', 'right'] : ['front'];

      for (const lane of activeLanes) {
        const laneNotes = chart.lanes[lane];
        for (let i = 0; i < laneNotes.length; i++) {
          const note = laneNotes[i];
          const aligned = getAlignedRange(note, chart, anchorChart, alignMode);
          if (aligned.end < startBar - 0.1 || aligned.start > endBar + 0.1) continue;

          let ny;
          if (lane === 'front') {
            const clamped = Math.max(-0.25, Math.min(5.25, note.centerPos));
            ny = midBottom - (clamped / 5) * midH;
          } else if (lane === 'left') {
            ny = sideTopY;
          } else {
            ny = sideBottomY;
          }

          let diffStatus = 'normal'; // normal | matched | fp | fn
          let diffInfo = null;
          if (highlightDiff && analysis && analysis.hasRef) {
            if (isRef) {
              const missedMap =
                diffTolerance === 'strict'
                  ? analysis.refMissedStrict
                  : analysis.refMissedLoose;
              const missedBy = missedMap.get(note.uid);
              if (missedBy && missedBy.length > 0) {
                diffStatus = 'fn';
                diffInfo = { missedBy };
              } else {
                diffStatus = 'matched';
              }
            } else if (pair) {
              const mMap =
                diffTolerance === 'strict'
                  ? pair.candStrictMatch
                  : pair.candLooseMatch;
              const m = mMap.get(note.uid);
              if (m) {
                diffStatus = 'matched';
                diffInfo = { diffMs: m.diffMs };
              } else {
                diffStatus = 'fp';
              }
            }
          }

          visibleNotes.push({
            note,
            chart,
            nx: barToX(aligned.start),
            ex: barToX(aligned.end),
            ny,
            alignedStart: aligned.start,
            alignedEnd: aligned.end,
            color: getNoteColor(note, chart),
            diffStatus,
            diffInfo,
            isRef,
          });
        }
      }

      // 3a. 先画 HOLD 延伸线
      for (const item of visibleNotes) {
        if (item.note.type !== 'HOLD' || item.note.holdBars <= 1e-4) continue;
        const { nx, ex, ny, color, diffStatus, note, chart: c } = item;
        const isHovered = hoveredUid === note.uid && hoveredChartId === c.id;

        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineCap = 'round';
        ctx.lineWidth = note.lane === 'front' ? (isHovered ? 6.5 : 4.6) : isHovered ? 5 : 3.4;
        ctx.globalAlpha = isHovered ? 1 : 0.9;
        ctx.beginPath();
        ctx.moveTo(nx, ny);
        ctx.lineTo(Math.max(nx + 2, ex), ny);
        ctx.stroke();

        // 尾端小圆帽
        ctx.beginPath();
        ctx.arc(Math.max(nx + 2, ex), ny, note.lane === 'front' ? 2.8 : 2.1, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();

        if (diffStatus === 'fp') {
          ctx.strokeStyle = COLORS.diffFP;
          ctx.lineWidth = 1.6;
          ctx.setLineDash([4, 3]);
          ctx.beginPath();
          ctx.moveTo(nx, ny - 5.5);
          ctx.lineTo(Math.max(nx + 4, ex), ny - 5.5);
          ctx.stroke();
        }
        ctx.restore();
      }

      // 3b. 画差异光环（画在音符主体底下，保证高对比不遮挡键型）
      if (highlightDiff && analysis && analysis.hasRef) {
        for (const item of visibleNotes) {
          if (item.diffStatus !== 'fp' && item.diffStatus !== 'fn') continue;
          const { nx, ny, diffStatus } = item;
          ctx.save();
          if (diffStatus === 'fp') {
            ctx.beginPath();
            ctx.arc(nx, ny, 9.2, 0, Math.PI * 2);
            ctx.fillStyle = 'rgba(239, 68, 68, 0.16)';
            ctx.fill();
            ctx.strokeStyle = COLORS.diffFP;
            ctx.lineWidth = 1.8;
            ctx.stroke();
          } else {
            ctx.beginPath();
            ctx.arc(nx, ny, 9.2, 0, Math.PI * 2);
            ctx.strokeStyle = COLORS.diffFN;
            ctx.lineWidth = 1.8;
            ctx.setLineDash([3, 2]);
            ctx.stroke();
          }
          ctx.restore();
        }
      }

      // 3c. 画音符主体（确保蓝键/红键/黄条头/左右三角清晰分明）
      for (const item of visibleNotes) {
        const { note, chart: c, nx, ex, ny, color, diffStatus, diffInfo, isRef } = item;
        const isHovered = hoveredUid === note.uid && hoveredChartId === c.id;
        const scale = isHovered ? 1.32 : 1;

        ctx.save();
        if (note.lane === 'front') {
          if (note.type === 'NORMAL') {
            const r = 4.6 * scale;
            ctx.beginPath();
            ctx.arc(nx, ny, r, 0, Math.PI * 2);
            ctx.fillStyle = color;
            ctx.fill();
            ctx.strokeStyle = isHovered ? '#ffffff' : 'rgba(15,23,42,0.75)';
            ctx.lineWidth = isHovered ? 2 : 1;
            ctx.stroke();
          } else if (note.type === 'CHAIN') {
            const s = 8.4 * scale;
            ctx.fillStyle = color;
            ctx.fillRect(nx - s / 2, ny - s / 2, s, s);
            ctx.strokeStyle = isHovered ? '#ffffff' : 'rgba(15,23,42,0.75)';
            ctx.lineWidth = isHovered ? 2 : 1;
            ctx.strokeRect(nx - s / 2, ny - s / 2, s, s);
          } else if (note.type === 'HOLD') {
            drawDiamond(ctx, nx, ny, 6.2 * scale);
            ctx.fillStyle = color;
            ctx.fill();
            ctx.strokeStyle = isHovered ? '#ffffff' : '#713f12';
            ctx.lineWidth = isHovered ? 2 : 1.1;
            ctx.stroke();
          }
        } else if (note.lane === 'left') {
          drawUpTriangle(ctx, nx, ny, 8.2 * scale);
          ctx.fillStyle = color;
          ctx.fill();
          ctx.strokeStyle = isHovered ? '#ffffff' : 'rgba(15,23,42,0.8)';
          ctx.lineWidth = isHovered ? 1.8 : 0.9;
          ctx.stroke();
        } else {
          drawDownTriangle(ctx, nx, ny, 8.2 * scale);
          ctx.fillStyle = color;
          ctx.fill();
          ctx.strokeStyle = isHovered ? '#ffffff' : 'rgba(15,23,42,0.8)';
          ctx.lineWidth = isHovered ? 1.8 : 0.9;
          ctx.stroke();
        }
        ctx.restore();

        if (collectHits) {
          hitBoxes.push({
            nx,
            ex: note.type === 'HOLD' ? Math.max(nx, ex) : nx,
            ny,
            radius: 10,
            note,
            chart: c,
            isRef,
            diffStatus,
            diffInfo,
          });
        }
      }

      ctx.restore();
    });

    // 4. 绘制底部小节坐标轴
    const axisY = lanesTop + lanesHeight;
    ctx.font = `500 11px ${FONT_STACK}`;
    ctx.fillStyle = COLORS.textSub;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'center';

    const labelStep = pxPerBar < 30 ? 2 : 1;
    for (let b = firstIntBar; b <= lastIntBar; b++) {
      if (b < startBar - 1e-6 || b > endBar + 1e-6) continue;
      if (b % labelStep !== 0 && b !== startBar && b !== endBar) continue;
      const bx = barToX(b);
      ctx.fillText(`Bar ${b}`, bx, axisY + axisHeight / 2 + 1);
    }

    // 左下角图轴提示
    ctx.textAlign = 'left';
    ctx.fillStyle = COLORS.textMuted;
    ctx.font = `400 10.5px ${FONT_STACK}`;
    ctx.fillText('▲ 左侧轨  |  中部 正面(0~5)  |  ▼ 右侧轨', x + 12, axisY + axisHeight / 2 + 1);

    return { height: panelH, hitBoxes };
  }

  /**
   * 估算并绘制导出图顶部总标题与图例栏（支持图例自动换行防裁切）
   */
  function drawExportHeader(ctx, width, title, subtitle, showSides, highlightDiff) {
    const legendItems = [
      { shape: 'circle', color: COLORS.frontNormal, label: '正面 蓝键 NORMAL' },
      { shape: 'square', color: COLORS.frontChain, label: '正面 红滑键 CHAIN' },
      { shape: 'hold', color: COLORS.frontHold, label: '正面 长条 HOLD' },
    ];
    if (showSides) {
      legendItems.push(
        { shape: 'up', color: COLORS.leftChain, label: '左侧 滑键/MIXER' },
        { shape: 'up', color: COLORS.leftPad, label: '左侧 蓝键/PAD' },
        { shape: 'down', color: COLORS.rightPad, label: '右侧 蓝键/PAD' },
        { shape: 'down', color: COLORS.rightHold, label: '右侧 长条 HOLD' }
      );
    }
    if (highlightDiff) {
      legendItems.push(
        { shape: 'ringFP', color: COLORS.diffFP, label: '误采（多出）' },
        { shape: 'ringFN', color: COLORS.diffFN, label: '漏采（基准缺失）' }
      );
    }

    // 预排布局计算换行高度
    ctx.font = `500 11.5px ${FONT_STACK}`;
    const startX = 28;
    const maxX = width - 28;
    let curX = startX;
    let row = 0;
    const positions = [];
    for (const item of legendItems) {
      const extra = item.shape === 'hold' ? 10 : 0;
      const itemW = extra + 18 + ctx.measureText(item.label).width + 20;
      if (curX > startX && curX + itemW - 20 > maxX) {
        row++;
        curX = startX;
      }
      positions.push({ item, lx: curX, ly: 80 + row * 22, extra });
      curX += itemW;
    }

    const headerH = 104 + row * 22;
    ctx.fillStyle = '#0b1120';
    ctx.fillRect(0, 0, width, headerH);

    // 底部强调分割线
    ctx.strokeStyle = '#334155';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(0, headerH - 1);
    ctx.lineTo(width, headerH - 1);
    ctx.stroke();

    // 总标题
    ctx.font = `700 22px ${FONT_STACK}`;
    ctx.fillStyle = COLORS.textMain;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(title, 28, 18);

    // 副标题
    ctx.font = `400 12.5px ${FONT_STACK}`;
    ctx.fillStyle = COLORS.textMuted;
    ctx.fillText(subtitle, 28, 49);

    ctx.font = `500 11.5px ${FONT_STACK}`;
    ctx.textBaseline = 'middle';

    for (const { item, lx, ly, extra } of positions) {
      if (item.shape === 'circle') {
        ctx.beginPath();
        ctx.arc(lx + 6, ly, 4.8, 0, Math.PI * 2);
        ctx.fillStyle = item.color;
        ctx.fill();
      } else if (item.shape === 'square') {
        ctx.fillStyle = item.color;
        ctx.fillRect(lx + 1.5, ly - 4.5, 9, 9);
      } else if (item.shape === 'hold') {
        ctx.strokeStyle = item.color;
        ctx.lineWidth = 4;
        ctx.beginPath();
        ctx.moveTo(lx + 6, ly);
        ctx.lineTo(lx + 20, ly);
        ctx.stroke();
        drawDiamond(ctx, lx + 6, ly, 5.5);
        ctx.fillStyle = item.color;
        ctx.fill();
      } else if (item.shape === 'up') {
        drawUpTriangle(ctx, lx + 6, ly, 8);
        ctx.fillStyle = item.color;
        ctx.fill();
      } else if (item.shape === 'down') {
        drawDownTriangle(ctx, lx + 6, ly, 8);
        ctx.fillStyle = item.color;
        ctx.fill();
      } else if (item.shape === 'ringFP') {
        ctx.beginPath();
        ctx.arc(lx + 6, ly, 6.2, 0, Math.PI * 2);
        ctx.strokeStyle = item.color;
        ctx.lineWidth = 2;
        ctx.stroke();
      } else if (item.shape === 'ringFN') {
        ctx.save();
        ctx.beginPath();
        ctx.arc(lx + 6, ly, 6.2, 0, Math.PI * 2);
        ctx.strokeStyle = item.color;
        ctx.lineWidth = 2;
        ctx.setLineDash([3, 2]);
        ctx.stroke();
        ctx.restore();
      }

      ctx.fillStyle = COLORS.textSub;
      ctx.fillText(item.label, lx + extra + 18, ly);
    }

    return headerH;
  }

  /**
   * 导出当前所有选中的对比段为单张高分辨率 PNG DataURL
   */
  function renderExportCanvas(options) {
    const {
      charts,
      segments,
      refId,
      analysis,
      alignMode = 'bar',
      showSides = true,
      highlightDiff = true,
      diffTolerance = 'strict',
      scale = 2,
      title = 'Dynamix CMap 谱面多版本对比图',
      logicalWidth = 1480,
    } = options;

    const padX = 24;
    const gapY = 20;
    const padBottom = 26;
    const panelWidth = logicalWidth - padX * 2;
    const laneHeight = charts.length >= 4 ? 102 : 114;
    const panelH = computePanelHeight(charts.length, laneHeight);

    const refChart = charts.find((c) => c.id === refId);
    const alignText = alignMode === 'sec' ? '绝对秒数对齐' : '小节坐标对齐';
    const refText = refChart ? `基准谱：${refChart.displayName}` : '未指定基准谱';
    const diffText =
      highlightDiff && refChart
        ? `差异高亮：${diffTolerance === 'strict' ? '严格 ±30ms' : '宽松 ±80ms'}`
        : '差异高亮：关';
    const now = new Date();
    const dateStr = `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, '0')}-${String(
      now.getDate()
    ).padStart(2, '0')} ${String(now.getHours()).padStart(2, '0')}:${String(
      now.getMinutes()
    ).padStart(2, '0')}`;
    const subtitle = `${charts.length} 份谱面  |  ${segments.length} 个对比段  |  ${alignText}  |  ${refText}  |  ${diffText}  |  导出时间 ${dateStr}`;

    // 临时离屏测量实际头部高度（兼容图例换行）
    const measureCanvas = document.createElement('canvas');
    measureCanvas.width = logicalWidth;
    measureCanvas.height = 180;
    const mCtx = measureCanvas.getContext('2d');
    const headerH = drawExportHeader(
      mCtx,
      logicalWidth,
      title,
      subtitle,
      showSides,
      highlightDiff && !!refChart
    );

    const totalH =
      headerH +
      20 +
      segments.length * panelH +
      Math.max(0, segments.length - 1) * gapY +
      padBottom;

    const canvas = document.createElement('canvas');
    canvas.width = Math.round(logicalWidth * scale);
    canvas.height = Math.round(totalH * scale);
    const ctx = canvas.getContext('2d');
    ctx.scale(scale, scale);

    // 整体背景
    ctx.fillStyle = '#0b1120';
    ctx.fillRect(0, 0, logicalWidth, totalH);

    drawExportHeader(ctx, logicalWidth, title, subtitle, showSides, highlightDiff && !!refChart);

    let curY = headerH + 20;
    segments.forEach((seg, idx) => {
      const segTitle = seg.label
        ? `${seg.label}  （Bar ${seg.startBar}–${seg.endBar}）`
        : `对比段 ${idx + 1}：Bar ${seg.startBar}–${seg.endBar}`;
      drawSegmentPanel(ctx, {
        x: padX,
        y: curY,
        width: panelWidth,
        startBar: seg.startBar,
        endBar: seg.endBar,
        charts,
        refId,
        analysis,
        alignMode,
        showSides,
        highlightDiff,
        diffTolerance,
        laneHeight,
        segmentTitle: segTitle,
        collectHits: false,
      });
      curY += panelH + gapY;
    });

    return canvas;
  }

  /**
   * 命中测试（支持圆点、三角及 HOLD 线段）
   */
  function findHitNote(hitBoxes, mx, my) {
    let best = null;
    let bestDist = Infinity;

    for (let i = hitBoxes.length - 1; i >= 0; i--) {
      const hb = hitBoxes[i];
      // 优先检测起手点
      const d = Math.hypot(mx - hb.nx, my - hb.ny);
      if (d <= hb.radius) {
        if (d < bestDist) {
          best = hb;
          bestDist = d;
        }
        continue;
      }
      // 如果是 HOLD，同时允许悬浮在长条线上
      if (hb.note.type === 'HOLD' && hb.ex > hb.nx + 4) {
        if (mx >= hb.nx && mx <= hb.ex && Math.abs(my - hb.ny) <= 6) {
          const lineDist = Math.abs(my - hb.ny) + 4;
          if (lineDist < bestDist) {
            best = hb;
            bestDist = lineDist;
          }
        }
      }
    }
    return best;
  }

  global.CMapRenderer = {
    COLORS,
    FONT_STACK,
    computePanelHeight,
    drawSegmentPanel,
    renderExportCanvas,
    findHitNote,
  };
})(window);

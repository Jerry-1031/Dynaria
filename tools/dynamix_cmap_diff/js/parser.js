/**
 * Dynamix CMap (.xml) 精确解析器与基础谱面统计模块
 */
(function (global) {
  'use strict';

  const LANE_LABELS = {
    front: '正面',
    left: '左侧',
    right: '右侧',
  };

  const TYPE_LABELS = {
    NORMAL: '蓝键（NORMAL）',
    CHAIN: '红滑键（CHAIN）',
    HOLD: '长条（HOLD）',
    SUB: '长条尾（SUB）',
  };

  const REGION_LABELS = {
    PAD: '打击板（PAD）',
    MIXER: '混音器（MIXER）',
    MULTI: '复合（MULTI）',
    NONE: '无（NONE）',
  };

  function gcd(a, b) {
    let x = Math.abs(a);
    let y = Math.abs(b);
    while (y !== 0) {
      const t = x % y;
      x = y;
      y = t;
    }
    return x || 1;
  }

  /**
   * 识别小节坐标对应的拍子细分。
   * 支持 1/1、1/2、1/4、1/8、1/12、1/16、1/24、1/32，返回最简分母与可读标签。
   */
  function detectSubdivision(barTime, tolerance = 0.0026) {
    const intBar = Math.floor(barTime + 1e-9);
    const frac = barTime - intBar;
    const clampedFrac = frac < 0 ? 0 : frac;

    if (clampedFrac <= tolerance || Math.abs(1 - clampedFrac) <= tolerance) {
      return {
        denom: 1,
        numer: 0,
        label: '1/1（小节线）',
        shortLabel: '1/1',
        isTriplet12: false,
        isSub32: false,
        isExact: true,
        error: Math.min(clampedFrac, Math.abs(1 - clampedFrac)),
      };
    }

    const candidates = [2, 4, 8, 12, 16, 24, 32];
    let best = null;
    for (const d of candidates) {
      const n = Math.round(clampedFrac * d);
      const err = Math.abs(clampedFrac - n / d);
      if (err <= tolerance) {
        const g = gcd(n, d);
        const sn = n / g;
        const sd = d / g;
        if (!best || err < best.error - 1e-9 || (Math.abs(err - best.error) <= 1e-9 && sd < best.denom)) {
          best = { denom: sd, numer: sn, error: err };
        }
      }
    }

    if (!best) {
      // 找到误差最小的 1/32 或 1/24 近似值供参考
      let nearestD = 32;
      let nearestN = Math.round(clampedFrac * 32);
      let nearestErr = Math.abs(clampedFrac - nearestN / 32);
      const n24 = Math.round(clampedFrac * 24);
      const err24 = Math.abs(clampedFrac - n24 / 24);
      if (err24 < nearestErr) {
        nearestD = 24;
        nearestN = n24;
        nearestErr = err24;
      }
      const g = gcd(nearestN, nearestD);
      const sn = nearestN / g;
      const sd = nearestD / g;
      return {
        denom: 0,
        numer: 0,
        label: `非标准（约 ${sn}/${sd}）`,
        shortLabel: `≈1/${sd}`,
        isTriplet12: false,
        isSub32: false,
        isExact: false,
        error: nearestErr,
      };
    }

    const sd = best.denom;
    const sn = best.numer;
    let label = `1/${sd}（${sn}/${sd}）`;
    if (sd === 1) label = '1/1（小节线）';
    else if (sd === 2) label = `1/2（${sn}/${sd}）`;
    else if (sd === 4) label = `1/4（${sn}/${sd}）`;
    else if (sd === 8) label = `1/8（${sn}/${sd}）`;
    else if (sd === 12) label = `1/12 三连音（${sn}/${sd}）`;
    else if (sd === 16) label = `1/16（${sn}/${sd}）`;
    else if (sd === 24) label = `1/24 六连音（${sn}/${sd}）`;
    else if (sd === 32) label = `1/32（${sn}/${sd}）`;

    return {
      denom: sd,
      numer: sn,
      label,
      shortLabel: `1/${sd}`,
      isTriplet12: sd === 12,
      isSub32: sd === 32,
      isExact: true,
      error: best.error,
    };
  }

  function getDirectChildText(parent, tagName, fallback = '') {
    if (!parent || !parent.children) return fallback;
    for (let i = 0; i < parent.children.length; i++) {
      const el = parent.children[i];
      if (el.localName === tagName || el.tagName === tagName) {
        return (el.textContent || '').trim();
      }
    }
    return fallback;
  }

  function getDirectChildElement(parent, tagName) {
    if (!parent || !parent.children) return null;
    for (let i = 0; i < parent.children.length; i++) {
      const el = parent.children[i];
      if (el.localName === tagName || el.tagName === tagName) {
        return el;
      }
    }
    return null;
  }

  function parseFloatSafe(text, fallback = 0) {
    const n = Number.parseFloat(text);
    return Number.isFinite(n) ? n : fallback;
  }

  function parseIntSafe(text, fallback = -1) {
    const n = Number.parseInt(text, 10);
    return Number.isFinite(n) ? n : fallback;
  }

  function parseLaneNotes(root, containerTag, laneKey, barPerMin, timeOffset, warnings) {
    const outer = getDirectChildElement(root, containerTag);
    if (!outer) return { notes: [], orphanSubs: 0, unmatchedHolds: 0 };

    const inner = getDirectChildElement(outer, 'm_notes') || outer;
    const rawItems = [];

    for (let i = 0; i < inner.children.length; i++) {
      const el = inner.children[i];
      if (el.localName !== 'CMapNoteAsset' && el.tagName !== 'CMapNoteAsset') continue;

      const id = parseIntSafe(getDirectChildText(el, 'm_id', '-1'), -1);
      const rawType = getDirectChildText(el, 'm_type', 'NORMAL').toUpperCase();
      const time = parseFloatSafe(getDirectChildText(el, 'm_time', '0'), 0);
      const position = parseFloatSafe(getDirectChildText(el, 'm_position', '0'), 0);
      const width = parseFloatSafe(getDirectChildText(el, 'm_width', '1'), 1);
      const subId = parseIntSafe(getDirectChildText(el, 'm_subId', '-1'), -1);

      rawItems.push({
        id,
        type: rawType,
        time,
        position,
        width,
        subId,
      });
    }

    const secPerBar = barPerMin > 0 ? 60.0 / barPerMin : 1.0;
    const subMap = new Map();
    const usedSubIds = new Set();

    for (const item of rawItems) {
      if (item.type === 'SUB' && item.id >= 0) {
        subMap.set(item.id, item);
      }
    }

    const notes = [];
    let unmatchedHolds = 0;
    let uid = 0;

    for (const item of rawItems) {
      if (item.type === 'SUB') continue;

      let endBar = item.time;
      let hasPairedSub = false;
      if (item.type === 'HOLD') {
        const sub = item.subId >= 0 ? subMap.get(item.subId) : null;
        if (sub && sub.time >= item.time - 1e-6) {
          endBar = Math.max(item.time, sub.time);
          hasPairedSub = true;
          usedSubIds.add(sub.id);
        } else {
          unmatchedHolds++;
        }
      }

      const audioSec = (item.time - timeOffset) * secPerBar;
      const endSec = (endBar - timeOffset) * secPerBar;
      const holdBars = Math.max(0, endBar - item.time);
      const holdSec = Math.max(0, endSec - audioSec);
      const centerPos = item.position + item.width / 2;
      const subdiv = detectSubdivision(item.time);

      notes.push({
        uid: `${laneKey}_${uid++}_${item.id}`,
        id: item.id,
        lane: laneKey,
        type: item.type,
        bar: item.time,
        endBar,
        sec: audioSec,
        endSec,
        holdBars,
        holdSec,
        position: item.position,
        width: item.width,
        centerPos,
        subId: item.subId,
        hasPairedSub,
        subdiv,
      });
    }

    let orphanSubs = 0;
    for (const item of rawItems) {
      if (item.type === 'SUB' && !usedSubIds.has(item.id)) {
        orphanSubs++;
      }
    }

    if (unmatchedHolds > 0) {
      warnings.push(`${LANE_LABELS[laneKey]}存在 ${unmatchedHolds} 个未配对有效 SUB 的 HOLD 音符`);
    }
    if (orphanSubs > 0) {
      warnings.push(`${LANE_LABELS[laneKey]}存在 ${orphanSubs} 个未被引用的孤立 SUB 音符`);
    }

    notes.sort((a, b) => a.bar - b.bar || a.centerPos - b.centerPos);
    return { notes, orphanSubs, unmatchedHolds };
  }

  /**
   * 统计单个落键面内 HOLD 的交错嵌套情况（黄条塞黄条）。
   * - overlapPairs: 两个 HOLD 时间区间存在重叠的对数 (a.bar < b.bar < a.endBar，或同起同延)
   * - nestedNoteHolds: HOLD 区间内严格夹杂其他音符的 HOLD 条数
   * - nestedHoldInHold: 严格处于另一条 HOLD 区间内的 HOLD 数量
   */
  function analyzeHoldNesting(laneNotes) {
    const holds = laneNotes.filter((n) => n.type === 'HOLD' && n.holdBars > 1e-4);
    let overlapPairs = 0;
    let nestedHoldCount = 0;
    const nestedHoldIds = new Set();

    for (let i = 0; i < holds.length; i++) {
      const a = holds[i];
      for (let j = i + 1; j < holds.length; j++) {
        const b = holds[j];
        if (b.bar >= a.endBar - 1e-5) break;
        // 区间存在交叠
        overlapPairs++;
        nestedHoldIds.add(a.uid);
        nestedHoldIds.add(b.uid);
      }
    }

    let holdsWithInnerNotes = 0;
    for (const h of holds) {
      let hasInner = false;
      for (const n of laneNotes) {
        if (n.uid === h.uid) continue;
        if (n.bar > h.bar + 1e-4 && n.bar < h.endBar - 1e-4) {
          hasInner = true;
          break;
        }
      }
      if (hasInner) holdsWithInnerNotes++;
    }

    nestedHoldCount = nestedHoldIds.size;
    return {
      overlapPairs,
      nestedHoldCount,
      holdsWithInnerNotes,
    };
  }

  /**
   * 统计整份谱面的基础指标
   */
  function computeChartStats(chart) {
    const all = chart.allNotes;
    const byLane = { front: 0, left: 0, right: 0 };
    const byType = { NORMAL: 0, CHAIN: 0, HOLD: 0, OTHER: 0 };
    let holdSumBars = 0;
    let holdSumSec = 0;
    let holdCount = 0;
    let count12 = 0;
    let count24 = 0;
    let count32 = 0;
    let minBar = Infinity;
    let maxBar = 0;
    let minSec = Infinity;
    let maxSec = 0;

    for (const n of all) {
      byLane[n.lane] = (byLane[n.lane] || 0) + 1;
      if (n.type === 'NORMAL' || n.type === 'CHAIN' || n.type === 'HOLD') {
        byType[n.type]++;
      } else {
        byType.OTHER++;
      }

      if (n.type === 'HOLD') {
        holdCount++;
        holdSumBars += n.holdBars;
        holdSumSec += n.holdSec;
      }

      if (n.subdiv.denom === 12) count12++;
      else if (n.subdiv.denom === 24) count24++;
      else if (n.subdiv.denom === 32) count32++;

      if (n.bar < minBar) minBar = n.bar;
      if (n.endBar > maxBar) maxBar = n.endBar;
      if (n.sec < minSec) minSec = n.sec;
      if (n.endSec > maxSec) maxSec = n.endSec;
    }

    const nestFront = analyzeHoldNesting(chart.lanes.front);
    const nestLeft = analyzeHoldNesting(chart.lanes.left);
    const nestRight = analyzeHoldNesting(chart.lanes.right);

    const holdOverlapPairs =
      nestFront.overlapPairs + nestLeft.overlapPairs + nestRight.overlapPairs;
    const holdNestedCount =
      nestFront.nestedHoldCount + nestLeft.nestedHoldCount + nestRight.nestedHoldCount;
    const holdsWithInnerNotes =
      nestFront.holdsWithInnerNotes +
      nestLeft.holdsWithInnerNotes +
      nestRight.holdsWithInnerNotes;

    return {
      totalNotes: all.length,
      byLane,
      byType,
      holdCount,
      avgHoldBars: holdCount > 0 ? holdSumBars / holdCount : 0,
      avgHoldMs: holdCount > 0 ? (holdSumSec / holdCount) * 1000 : 0,
      holdOverlapPairs,
      holdNestedCount,
      holdsWithInnerNotes,
      holdNestingByLane: {
        front: nestFront,
        left: nestLeft,
        right: nestRight,
      },
      count12,
      count24,
      count32,
      minBar: Number.isFinite(minBar) ? minBar : 0,
      maxBar: Math.max(8, Math.ceil(maxBar)),
      rawMaxBar: maxBar,
      minSec: Number.isFinite(minSec) ? minSec : 0,
      maxSec: Math.max(1, maxSec),
      offsetMs: chart.offsetSec * 1000,
    };
  }

  /**
   * 解析 Dynamix CMap XML 文本
   */
  function parseCMapXML(xmlText, fileName = '未命名谱面.xml') {
    const cleaned = xmlText.replace(/^\uFEFF/, '');
    const parser = new DOMParser();
    const doc = parser.parseFromString(cleaned, 'application/xml');

    const parserErr = doc.querySelector('parsererror');
    if (parserErr) {
      throw new Error(`XML 格式解析失败：${fileName}`);
    }

    const root = doc.documentElement;
    if (!root || (root.localName !== 'CMap' && root.tagName !== 'CMap')) {
      throw new Error(`根节点不是 <CMap>（实际为 <${root ? root.tagName : '空'}>）`);
    }

    const barPerMin = parseFloatSafe(getDirectChildText(root, 'm_barPerMin', '30'), 30);
    if (barPerMin <= 0) {
      throw new Error('无效的 <m_barPerMin> 数值（必须大于 0）');
    }
    const timeOffset = parseFloatSafe(getDirectChildText(root, 'm_timeOffset', '0'), 0);
    const leftRegion = getDirectChildText(root, 'm_leftRegion', 'NONE').toUpperCase() || 'NONE';
    const rightRegion = getDirectChildText(root, 'm_rightRegion', 'NONE').toUpperCase() || 'NONE';
    const mapPath = getDirectChildText(root, 'm_path', '');
    const mapID = getDirectChildText(root, 'm_mapID', '');

    const warnings = [];
    const front = parseLaneNotes(root, 'm_notes', 'front', barPerMin, timeOffset, warnings);
    const left = parseLaneNotes(root, 'm_notesLeft', 'left', barPerMin, timeOffset, warnings);
    const right = parseLaneNotes(root, 'm_notesRight', 'right', barPerMin, timeOffset, warnings);

    const allNotes = [...front.notes, ...left.notes, ...right.notes].sort(
      (a, b) => a.bar - b.bar || a.lane.localeCompare(b.lane) || a.centerPos - b.centerPos
    );

    const secPerBar = 60.0 / barPerMin;
    const chart = {
      id: `chart_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`,
      fileName,
      displayName: fileName.replace(/\.xml$/i, ''),
      mapPath,
      mapID,
      barPerMin,
      bpm: barPerMin * 4,
      timeOffset,
      secPerBar,
      offsetSec: timeOffset * secPerBar,
      leftRegion,
      rightRegion,
      lanes: {
        front: front.notes,
        left: left.notes,
        right: right.notes,
      },
      allNotes,
      warnings,
      stats: null,
    };

    chart.stats = computeChartStats(chart);
    return chart;
  }

  /**
   * 坐标换算辅助函数
   */
  function barToSec(chart, bar) {
    return (bar - chart.timeOffset) * chart.secPerBar;
  }

  function secToBar(chart, sec) {
    return sec / chart.secPerBar + chart.timeOffset;
  }

  global.CMapParser = {
    LANE_LABELS,
    TYPE_LABELS,
    REGION_LABELS,
    detectSubdivision,
    parseCMapXML,
    barToSec,
    secToBar,
  };
})(window);

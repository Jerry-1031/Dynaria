/**
 * 多版本谱面对齐评估、差异标注与热点小节段识别模块
 */
(function (global) {
  'use strict';

  const STRICT_TOL_MS = 30;
  const LOOSE_TOL_MS = 80;
  const STRICT_TOL_SEC = STRICT_TOL_MS / 1000;
  const LOOSE_TOL_SEC = LOOSE_TOL_MS / 1000;

  /**
   * 一对一双指针最近邻匹配（按同落键面内时间升序）
   */
  function matchSortedNotes(refNotes, candNotes, tolSec) {
    const matchedRef = new Map(); // ref.uid -> { other, diffMs }
    const matchedCand = new Map(); // cand.uid -> { other, diffMs }

    let i = 0;
    let j = 0;
    // 为提升准确率，按候选对时间差由小到大做窗口内贪心匹配
    const pairs = [];
    for (let r = 0; r < refNotes.length; r++) {
      const rn = refNotes[r];
      while (j < candNotes.length && candNotes[j].sec < rn.sec - tolSec) {
        j++;
      }
      let k = j;
      while (k < candNotes.length && candNotes[k].sec <= rn.sec + tolSec) {
        const cn = candNotes[k];
        const diffSec = cn.sec - rn.sec;
        // 若时间差相同，稍微偏向相同键型
        const typePenalty = cn.type === rn.type ? 0 : 0.0005;
        pairs.push({
          rUid: rn.uid,
          cUid: cn.uid,
          absDiff: Math.abs(diffSec) + typePenalty,
          diffMs: diffSec * 1000,
        });
        k++;
      }
    }

    pairs.sort((a, b) => a.absDiff - b.absDiff);

    for (const p of pairs) {
      if (matchedRef.has(p.rUid) || matchedCand.has(p.cUid)) continue;
      matchedRef.set(p.rUid, { otherUid: p.cUid, diffMs: p.diffMs });
      matchedCand.set(p.cUid, { otherUid: p.rUid, diffMs: p.diffMs });
    }

    void i;
    return { matchedRef, matchedCand };
  }

  function calcPRF(tp, refTotal, candTotal) {
    const precision = candTotal > 0 ? tp / candTotal : 1;
    const recall = refTotal > 0 ? tp / refTotal : 1;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    return {
      tp,
      fp: Math.max(0, candTotal - tp),
      fn: Math.max(0, refTotal - tp),
      refTotal,
      candTotal,
      precision,
      recall,
      f1,
    };
  }

  /**
   * 对比单份候选谱与基准谱的全曲及各落键面匹配结果
   */
  function comparePair(refChart, candChart, options = {}) {
    const includeSides = options.includeSides !== false;
    const lanes = includeSides ? ['front', 'left', 'right'] : ['front'];

    const refStrictMatch = new Map();
    const candStrictMatch = new Map();
    const refLooseMatch = new Map();
    const candLooseMatch = new Map();

    let strictTp = 0;
    let looseTp = 0;
    let refTotal = 0;
    let candTotal = 0;
    const byLane = {};

    for (const lane of lanes) {
      const rNotes = [...refChart.lanes[lane]].sort((a, b) => a.sec - b.sec);
      const cNotes = [...candChart.lanes[lane]].sort((a, b) => a.sec - b.sec);

      const strict = matchSortedNotes(rNotes, cNotes, STRICT_TOL_SEC);
      const loose = matchSortedNotes(rNotes, cNotes, LOOSE_TOL_SEC);

      for (const [k, v] of strict.matchedRef) refStrictMatch.set(k, v);
      for (const [k, v] of strict.matchedCand) candStrictMatch.set(k, v);
      for (const [k, v] of loose.matchedRef) refLooseMatch.set(k, v);
      for (const [k, v] of loose.matchedCand) candLooseMatch.set(k, v);

      const sTp = strict.matchedRef.size;
      const lTp = loose.matchedRef.size;
      strictTp += sTp;
      looseTp += lTp;
      refTotal += rNotes.length;
      candTotal += cNotes.length;

      byLane[lane] = {
        strict: calcPRF(sTp, rNotes.length, cNotes.length),
        loose: calcPRF(lTp, rNotes.length, cNotes.length),
      };
    }

    const overall = {
      strict: calcPRF(strictTp, refTotal, candTotal),
      loose: calcPRF(looseTp, refTotal, candTotal),
      byLane,
    };

    // 每 8 小节窗口统计（基于基准谱小节坐标切分）
    const maxBar = Math.max(refChart.stats.maxBar, candChart.stats.maxBar, 8);
    const windowSize = 8;
    const windowCount = Math.ceil(maxBar / windowSize);
    const windows = [];

    for (let w = 0; w < windowCount; w++) {
      const startBar = w * windowSize;
      const endBar = (w + 1) * windowSize;
      const startSec = global.CMapParser.barToSec(refChart, startBar);
      const endSec = global.CMapParser.barToSec(refChart, endBar);

      let wRefCount = 0;
      let wCandCount = 0;
      let wStrictTp = 0;
      let wLooseTp = 0;
      let wRef12 = 0;
      let wCand12 = 0;
      let wRef32 = 0;
      let wCand32 = 0;

      for (const lane of lanes) {
        for (const rn of refChart.lanes[lane]) {
          if (rn.bar >= startBar && rn.bar < endBar) {
            wRefCount++;
            if (refStrictMatch.has(rn.uid)) wStrictTp++;
            if (refLooseMatch.has(rn.uid)) wLooseTp++;
            if (rn.subdiv.denom === 12) wRef12++;
            if (rn.subdiv.denom === 32) wRef32++;
          }
        }
        // 候选音符落入窗口时，按绝对时间窗统计以确保跨 BPM/Offset 谱面也能正确归段
        for (const cn of candChart.lanes[lane]) {
          if (cn.sec >= startSec && cn.sec < endSec) {
            wCandCount++;
            if (candStrictMatch.has(cn.uid)) {
              // 以 ref 窗口统计 TP，避免重复计数
            }
            if (candLooseMatch.has(cn.uid)) {
              // 同上
            }
            if (cn.subdiv.denom === 12) wCand12++;
            if (cn.subdiv.denom === 32) wCand32++;
          }
        }
      }

      // 为了窗口内 Precision 定义严谨，用窗口内候选音符实际匹配到（全曲）的数目
      let wCandStrictTp = 0;
      let wCandLooseTp = 0;
      for (const lane of lanes) {
        for (const cn of candChart.lanes[lane]) {
          if (cn.sec >= startSec && cn.sec < endSec) {
            if (candStrictMatch.has(cn.uid)) wCandStrictTp++;
            if (candLooseMatch.has(cn.uid)) wCandLooseTp++;
          }
        }
      }

      const sP = wCandCount > 0 ? wCandStrictTp / wCandCount : wRefCount === 0 ? 1 : 0;
      const sR = wRefCount > 0 ? wStrictTp / wRefCount : wCandCount === 0 ? 1 : 0;
      const sF1 = sP + sR > 0 ? (2 * sP * sR) / (sP + sR) : 0;

      const lP = wCandCount > 0 ? wCandLooseTp / wCandCount : wRefCount === 0 ? 1 : 0;
      const lR = wRefCount > 0 ? wLooseTp / wRefCount : wCandCount === 0 ? 1 : 0;
      const lF1 = lP + lR > 0 ? (2 * lP * lR) / (lP + lR) : 0;

      const sFP = Math.max(0, wCandCount - wCandStrictTp);
      const sFN = Math.max(0, wRefCount - wStrictTp);
      const lFP = Math.max(0, wCandCount - wCandLooseTp);
      const lFN = Math.max(0, wRefCount - wLooseTp);

      windows.push({
        startBar,
        endBar,
        refCount: wRefCount,
        candCount: wCandCount,
        strict: { tp: wStrictTp, fp: sFP, fn: sFN, precision: sP, recall: sR, f1: sF1 },
        loose: { tp: wLooseTp, fp: lFP, fn: lFN, precision: lP, recall: lR, f1: lF1 },
        ref12: wRef12,
        cand12: wCand12,
        ref32: wRef32,
        cand32: wCand32,
        diffScore: sFP + sFN,
      });
    }

    return {
      refId: refChart.id,
      candId: candChart.id,
      refName: refChart.displayName,
      candName: candChart.displayName,
      offsetDiffMs: (candChart.offsetSec - refChart.offsetSec) * 1000,
      overall,
      windows,
      refStrictMatch,
      candStrictMatch,
      refLooseMatch,
      candLooseMatch,
    };
  }

  /**
   * 汇总所有候选谱相对基准谱的对比结果与 Top-N 热点段
   */
  function analyzeAll(charts, refId, options = {}) {
    const refChart = charts.find((c) => c.id === refId) || null;
    if (!refChart) {
      return {
        hasRef: false,
        refChart: null,
        pairs: new Map(),
        refMissedStrict: new Map(), // refUid -> [candName, ...]
        refMissedLoose: new Map(),
        hotspots: [],
        aggregatedWindows: [],
      };
    }

    const pairs = new Map();
    const refMissedStrict = new Map();
    const refMissedLoose = new Map();

    const candidates = charts.filter((c) => c.id !== refChart.id);
    for (const cand of candidates) {
      const pair = comparePair(refChart, cand, options);
      pairs.set(cand.id, pair);

      const lanes = options.includeSides !== false ? ['front', 'left', 'right'] : ['front'];
      for (const lane of lanes) {
        for (const rn of refChart.lanes[lane]) {
          if (!pair.refStrictMatch.has(rn.uid)) {
            if (!refMissedStrict.has(rn.uid)) refMissedStrict.set(rn.uid, []);
            refMissedStrict.get(rn.uid).push(cand.displayName);
          }
          if (!pair.refLooseMatch.has(rn.uid)) {
            if (!refMissedLoose.has(rn.uid)) refMissedLoose.set(rn.uid, []);
            refMissedLoose.get(rn.uid).push(cand.displayName);
          }
        }
      }
    }

    // 汇总每 8 小节窗口差异，用于热点段一键定位
    const maxWindows = Math.max(
      0,
      ...Array.from(pairs.values()).map((p) => p.windows.length)
    );
    const aggregatedWindows = [];
    for (let i = 0; i < maxWindows; i++) {
      let startBar = i * 8;
      let endBar = (i + 1) * 8;
      let totalDiff = 0;
      let sumStrictF1 = 0;
      let count = 0;
      let maxNotes = 0;
      let perCand = [];

      for (const cand of candidates) {
        const pair = pairs.get(cand.id);
        const w = pair.windows[i];
        if (!w) continue;
        startBar = w.startBar;
        endBar = w.endBar;
        totalDiff += w.diffScore;
        sumStrictF1 += w.strict.f1;
        maxNotes = Math.max(maxNotes, w.refCount, w.candCount);
        count++;
        perCand.push({ candId: cand.id, candName: cand.displayName, window: w });
      }

      aggregatedWindows.push({
        startBar,
        endBar,
        totalDiff,
        avgStrictF1: count > 0 ? sumStrictF1 / count : 1,
        maxNotes,
        perCand,
      });
    }

    const hotspots = aggregatedWindows
      .filter((w) => w.maxNotes > 0)
      .sort((a, b) => b.totalDiff - a.totalDiff || a.avgStrictF1 - b.avgStrictF1)
      .slice(0, 4)
      .sort((a, b) => a.startBar - b.startBar)
      .map((w) => ({
        startBar: w.startBar,
        endBar: w.endBar,
        totalDiff: w.totalDiff,
        avgStrictF1: w.avgStrictF1,
      }));

    return {
      hasRef: true,
      refChart,
      pairs,
      refMissedStrict,
      refMissedLoose,
      hotspots,
      aggregatedWindows,
    };
  }

  global.CMapMetrics = {
    STRICT_TOL_MS,
    LOOSE_TOL_MS,
    comparePair,
    analyzeAll,
  };
})(window);

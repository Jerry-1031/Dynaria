# Dynaria × DyNode 工具化集成接口说明

本文档面向 **DyNode 插件化 / 工具化集成开发**（[Jerry-1031/DyNode](https://github.com/Jerry-1031/DyNode)），在不破坏标准 Dynamix CMap `.xml` 兼容性的前提下，原生抹平 Dynaria 与 DyNode 之间的 4 处坐标系差异。

---

## 一、坐标系差异与原生兼容方案

| 数据项 | DyNode 内部约定 | 标准 CMap XML 规范 | Dynaria `v1.2.0` 原生兼容支持 |
| :--- | :--- | :--- | :--- |
| **小节编号** | **1-based**（第1小节=`1`，第3小节=`3`，第7小节=`7`） | 0-based（`0`，`2`，`6`） | 传入 `--dynode-compat`（或 `--bar-index-base 1`），`--start-bar` / `--end-bar` 与输出 JSON `bar`/`end_bar` 自动采用 **1-based**；导出 `.xml` 仍严格保持标准 0-based |
| **时间偏移** | **毫秒（ms）** | 小节偏移（`m_timeOffset`） | 新增 `--offset-ms <float>`，直接传毫秒值（如 `--offset-ms 44` 或 `--offset-ms -135`），无需手动除以 1000 |
| **音符位置** | **中心点（center）** | 左边缘（`m_position`） | 新增 `--output-json <path>`，每个音符直接给出 `pos` / `center_pos`（`= left_pos + width / 2`）以及 `width` / `visual_width` |
| **Hold 表示** | **头部 + 持续时间** | `HOLD` 与 `SUB` 成对节点 | `--output-json` 中每条 `HOLD` 直接合并为单个对象，包含 `bar`、`end_bar`、`duration_bar`、`time_ms`、`duration_ms`，无 `SUB` 节点 |

---

## 二、DyNode 推荐一键调用命令

### 1. 仅输出 DyNode 原生 JSON（适合直接插入编辑器选区）

例如在 DyNode 中选中「第 3 小节开始到第 7 小节开始」（即 1-based `[3, 7)`，对应 XML 0-based `[2, 6)`）：

```bash
python scripts/generate_v11.py \
  --input path/to/song.mp3 \
  --output-json path/to/draft_dynode.json \
  --dynode-compat \
  --bpm 210 \
  --offset-ms 44 \
  --difficulty 14.5 \
  --left-region MIXER \
  --right-region PAD \
  --start-bar 3 \
  --end-bar 7 \
  --enable-midi
```

### 2. 同时输出标准 XML 与 DyNode JSON

同时传入 `--output draft.xml` 与 `--output-json draft_dynode.json` 即可一次推理输出双格式：
- `draft.xml`：标准 Dynamix CMap XML（0-based `m_time`、左边缘 `m_position`、`HOLD+SUB` 成对），可直接用于游戏试玩与 `DynaChartView` 渲染；
- `draft_dynode.json`：DyNode 内存直读结构（1-based `bar`、中心点 `pos`/`center_pos`、毫秒时间戳与 `HOLD` 时长）。

---

## 三、`dynaria-dynode-v1` JSON 结构示例

```json
{
  "schema_version": "dynaria-dynode-v1",
  "bar_index_base": 1,
  "position_mode": "center",
  "meta": {
    "title": "Consequences",
    "bpm": 210.0,
    "bar_per_min": 52.5,
    "offset_ms": 44.0,
    "offset_sec": 0.044,
    "left_region": "MIXER",
    "right_region": "PAD",
    "difficulty": 14.5,
    "start_bar": 3.0,
    "end_bar": 7.0,
    "total_notes": 62,
    "front_notes": 40,
    "left_notes": 22,
    "right_notes": 0
  },
  "notes": [
    {
      "face": "front",
      "type": "NORMAL",
      "bar": 3.0,
      "end_bar": 3.0,
      "duration_bar": 0.0,
      "time_ms": 2329.71,
      "duration_ms": 0.0,
      "pos": 2.5,
      "center_pos": 2.5,
      "left_pos": 2.0,
      "width": 1.0,
      "visual_width": 1.0
    },
    {
      "face": "front",
      "type": "HOLD",
      "bar": 3.5,
      "end_bar": 4.0,
      "duration_bar": 0.5,
      "time_ms": 2901.14,
      "duration_ms": 571.43,
      "pos": 1.5,
      "center_pos": 1.5,
      "left_pos": 1.0,
      "width": 1.0,
      "visual_width": 1.0
    }
  ],
  "faces": {
    "front": [ "..." ],
    "left": [ "..." ],
    "right": [ "..." ]
  }
}
```

### 字段说明
- `bar` / `end_bar`：起止小节号；在 `--dynode-compat`（`bar_index_base=1`）下第一小节为 `1.0`。
- `duration_bar` / `duration_ms`：Hold 持续小节数与毫秒数（`NORMAL` 与 `CHAIN` 恒为 `0.0`）。
- `pos` / `center_pos`：音符中心点坐标（范围 `[0, 5]`），与 DyNode 中心点约定一致；同时保留 `left_pos` 供核对。
- `width` / `visual_width`：`width` 为原生 CMap 宽度（与 XML `m_width` 一致），`visual_width` 在正面等于 `width`、在左/右侧板等于 `width / 2`。

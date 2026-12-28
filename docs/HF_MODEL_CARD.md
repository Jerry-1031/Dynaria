---
license: mit
library_name: pytorch
tags:
  - dynamix
  - rhythm-game
  - music-game
  - ai-charting
  - audio
  - music-information-retrieval
  - dpo
  - pytorch
---

# Dynaria (V1.1.5) — Pretrained Weights

**Dynaria** 是面向 **Dynamix / Dynamite** 社区的三面统一 AI 辅助写谱框架（`Dynaria = Dynamix + Aria`），同时开源了面向全音游社区可迁移的两阶段采音 + 排键 + DPO 训练方法论。

- **Bilibili 实机预览视频**：[https://www.bilibili.com/video/BV1bb2FzjE5x](https://www.bilibili.com/video/BV1bb2FzjE5x)
- **GitHub 源码、方法论白皮书与 Windows 一键绿色整合包**：[https://github.com/PurpleDuck810/Dynaria](https://github.com/PurpleDuck810/Dynaria)

---

## 权重文件说明

将以下权重放入代码仓库的 `models/` 目录即可直接推理（最新源码运行 `scripts/generate_v11.py` 或 `app.py` 时也会自动从本仓库拉取）：

| 文件名 | 大小 | 架构与用途 |
| :--- | :---: | :--- |
| `v11_unified_best.pt` | `53.7 MB` | 阶段一通用底模（`UnifiedOnsetV11`，14.06M，TCN + BiGRU + 真实 CFG + 三面联合输出，适用于全定数） |
| `v11_unified_giga1415.pt` | `53.7 MB` | 阶段一 `Lv.14–15` GIGA 专精权重（启用 `+1/32` 红滑键头，`difficulty >= 13.5` 时自动路由） |
| `v11_layout_best.pt` | `19.1 MB` | 阶段二感知侧板无轨自回归排键 + DPO 偏好对齐模型（`FrontLayoutTransformer V1.1`，5.00M，注入 8 维实时侧板占手条件） |
| `reb_diff_estimator.pt` | `0.12 MB` | Reb / Explode 小数定数参考体检回归器 |

---

## 纯盲测性能基准（MERT 音频指纹跨曲去重，`±22ms` 严格容差）

| 模型权重 | 纯盲测验证集 | 核心指标 |
| :--- | :--- | :--- |
| `v11_unified_best.pt` | 176 谱 | 正面 F1 `74.45%`（P `68.6%` / R `81.3%`），三面并集 F1 `80.14%`，侧板宽度 ±1 `88.35%` |
| `v11_unified_giga1415.pt` | 74 谱（均定数 `14.71`） | 正面 F1 **`78.13%`**（P `73.4%` / R `83.5%`），三面并集 F1 **`82.40%`** |
| `v11_layout_best.pt` | 173 谱 | 左右手准确率 `82.9%`，Chain F1 `99.2%`，DPO 胜率 **`88.1%`**，原生侧板避让率 **`90.1%`** |

---

## 快速使用

```bash
git clone https://github.com/PurpleDuck810/Dynaria.git
cd Dynaria
pip install -r requirements.txt

# 首次运行将自动从 PurpleDuck810/Dynaria 下载所需权重到 models/
python scripts/generate_v11.py \
  --input path/to/song.mp3 \
  --output outputs/MySong_GIGA145.xml \
  --bpm 190 \
  --difficulty 14.5 \
  --left-region MIXER \
  --right-region PAD \
  --enable-midi
```

国内用户如需加速下载，可在运行前设置镜像源：`HF_ENDPOINT=https://hf-mirror.com`。

---

## 已知局限性与后续生态

- **定位与局限**：定位为高质量 AI 打底辅助工具，在 `Lv.14–15` GIGA 区间表现最佳；当前仅原生支持恒定 BPM 与常规 `4/4` 拍，中低难样本相对稀疏，极端失真混音与连奏 Lead 仍有误差，建议导出 `.xml` 后导入 DyNode 二次精修。
- **DyNode 编辑器集成**：后续将 Dynaria 接入 **DyNode** 制谱编辑器的工具化与工作流集成工作将由 **jerry1031** 负责推进。

## 人工反馈与精修投稿（Human Feedback）

- **邮箱投稿**：`2760833917@qq.com`（欢迎发送 AI 初稿 `.xml` + 人工精修 `.xml` 对照、问题小节与手感建议，请勿附带未授权版权音频；被采纳的反馈将征询署名并写入 `CREDITS.md`）
- **GitHub Issues**：[https://github.com/PurpleDuck810/Dynaria/issues](https://github.com/PurpleDuck810/Dynaria/issues)

## 致谢（Credits）

- **核心协助者**：**Xenokega**（早期核心训练谱面数据集与多轮精修对照反馈）、**jerry1031**（社区代表谱筛选参考及后续 DyNode 工具化集成）
- **曲师鸣谢**：感谢曲师 **Particulate** 授权提供端到端标杆测试曲目《恶果-consequences-》！
- **社区致谢**：感谢 **Dynamite 社区玩家与谱师** 提供的定数参考、测试反馈与支持！
- **第三方开源底座**：`Demucs` (MIT)、`MERT-v1-95M` (MIT)、`Basic Pitch` (Apache-2.0)、`DynaChartView` (MIT)。

param(
    [switch]$IncludeOfflineCache = $false
)

$ErrorActionPreference = "Stop"

# 动态定位仓库根目录与用户缓存目录（零硬编码本机路径）
$Root = Split-Path -Parent $PSScriptRoot
$Version = "v1.2.0"
$PkgName = if ($IncludeOfflineCache) { "Dynaria-$Version-Portable-Offline" } else { "Dynaria-$Version-Portable" }
$PkgDir = Join-Path $Root "release\$PkgName"
$ZipPath = Join-Path $Root "release\$PkgName.zip"
$PyDir = Join-Path $PkgDir "python"
$TmpDl = Join-Path $Root "release\_dl_cache"
$HfUserCache = Join-Path $env:USERPROFILE ".cache\huggingface"

New-Item -ItemType Directory -Force -Path $TmpDl | Out-Null
if (Test-Path $PkgDir) { Remove-Item -Recurse -Force $PkgDir }
if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
New-Item -ItemType Directory -Force -Path `
    $PkgDir, $PyDir, "$PkgDir\src", "$PkgDir\scripts", "$PkgDir\configs", "$PkgDir\docs", `
    "$PkgDir\models", "$PkgDir\tools", "$PkgDir\hf_cache" | Out-Null

Write-Output "=== 1. 下载并配置 Python 3.12.10 Embeddable 便携运行时 ==="
$pyZip = Join-Path $TmpDl "python-3.12.10-embed-amd64.zip"
if (-not (Test-Path $pyZip)) {
    Invoke-WebRequest -Uri "https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip" -OutFile $pyZip
}
Expand-Archive -Path $pyZip -DestinationPath $PyDir -Force

# 启用 site-packages 并把整合包根目录加入搜索路径
$pthFile = Join-Path $PyDir "python312._pth"
@"
python312.zip
.
..
Lib\site-packages
import site
"@ | Set-Content -Path $pthFile -Encoding ASCII

$getPip = Join-Path $TmpDl "get-pip.py"
if (-not (Test-Path $getPip)) {
    Invoke-WebRequest -Uri "https://bootstrap.pypa.org/get-pip.py" -OutFile $getPip
}
$PyExe = Join-Path $PyDir "python.exe"
$env:PYTHONNOUSERSITE = "1"
& $PyExe $getPip --no-warn-script-location
if ($LASTEXITCODE -ne 0) { throw "get-pip 安装失败" }

Write-Output "=== 2. 安装 CPU 通用版 PyTorch 与 Dynaria V1.2.0 完整推理/WebUI依赖 ==="
& $PyExe -m pip install --no-warn-script-location torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { throw "PyTorch CPU 安装失败" }

& $PyExe -m pip install --no-warn-script-location `
    demucs librosa soundfile einops transformers pillow gradio pyyaml tqdm `
    scikit-learn onnxruntime pretty-midi resampy
if ($LASTEXITCODE -ne 0) { throw "核心依赖安装失败" }

# 无 TensorFlow 零臃肿安装 basic-pitch（仅走内置 ONNX 引擎）与 nnAudio（供 MERT 使用）
& $PyExe -m pip install --no-warn-script-location --no-deps nnAudio basic-pitch
if ($LASTEXITCODE -ne 0) { throw "nnAudio / basic-pitch 安装失败" }

Write-Output "=== 3. 复制 Dynaria V1.2.0 源码、权重与内置工具 ==="
foreach ($rootFile in @("app.py", "README.md", "CREDITS.md", "LICENSE")) {
    if (Test-Path (Join-Path $Root $rootFile)) {
        Copy-Item (Join-Path $Root $rootFile) (Join-Path $PkgDir $rootFile) -Force
    }
}
foreach ($docFile in @("METHODOLOGY.md", "DYNODE_INTEGRATION.md")) {
    if (Test-Path "$Root\docs\$docFile") {
        Copy-Item "$Root\docs\$docFile" "$PkgDir\docs\$docFile" -Force
    }
}
if (Test-Path "$Root\configs\charting_rules.json") {
    Copy-Item "$Root\configs\charting_rules.json" "$PkgDir\configs\charting_rules.json" -Force
}

# 复制完整 src/ 模块，杜绝遗漏传递依赖
Copy-Item "$Root\src\*.py" "$PkgDir\src\" -Force
"" | Set-Content -Path "$PkgDir\src\__init__.py" -Encoding UTF8

# 复制完整 scripts/*.py（体积 < 600KB，彻底杜绝传递导入缺失）
Copy-Item "$Root\scripts\*.py" "$PkgDir\scripts\" -Force
"" | Set-Content -Path "$PkgDir\scripts\__init__.py" -Encoding UTF8

# 复制 Dynaria 全部核心模型权重（含可选虚拟打击音效听审模型）
$weights = @("v11_unified_best.pt", "v11_unified_giga1415.pt", "v11_layout_best.pt", "reb_diff_estimator.pt")
foreach ($w in $weights) {
    $wp = Join-Path "$Root\models" $w
    if (-not (Test-Path $wp)) { throw "缺少核心权重文件: $wp" }
    Copy-Item $wp (Join-Path "$PkgDir\models" $w) -Force
}
if (Test-Path "$Root\models\v11_hitsound_critic.pt") {
    Copy-Item "$Root\models\v11_hitsound_critic.pt" "$PkgDir\models\v11_hitsound_critic.pt" -Force
}

if (Test-Path "$Root\tools\DynaChartView.exe") {
    Copy-Item "$Root\tools\DynaChartView.exe" "$PkgDir\tools\DynaChartView.exe" -Force
}
if (Test-Path "$Root\tools\DynaChartView_LICENSE.txt") {
    Copy-Item "$Root\tools\DynaChartView_LICENSE.txt" "$PkgDir\tools\DynaChartView_LICENSE.txt" -Force
}

$env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")
$ffmpegCmd = Get-Command ffmpeg -ErrorAction SilentlyContinue
if ($ffmpegCmd) {
    Copy-Item $ffmpegCmd.Source "$PkgDir\tools\ffmpeg.exe" -Force
} else {
    Write-Warning "本机 PATH 未找到 ffmpeg.exe，请手动放入 tools/ 目录以支持更多音频格式。"
}

if ($IncludeOfflineCache) {
    Write-Output "=== 4. 打包纯离线 HuggingFace 缓存（HTDemucs + MERT-v1-95M） ==="
    New-Item -ItemType Directory -Force -Path "$PkgDir\hf_cache\hub", "$PkgDir\hf_cache\modules" | Out-Null
    $demucsCache = Join-Path $HfUserCache "hub\models--adefossez--HTDemucs"
    $mertCache = Join-Path $HfUserCache "hub\models--m-a-p--MERT-v1-95M"
    $modCache = Join-Path $HfUserCache "modules"
    if (Test-Path $demucsCache) {
        Copy-Item $demucsCache "$PkgDir\hf_cache\hub\models--adefossez--HTDemucs" -Recurse -Force
    }
    if (Test-Path $mertCache) {
        Copy-Item $mertCache "$PkgDir\hf_cache\hub\models--m-a-p--MERT-v1-95M" -Recurse -Force
    }
    if (Test-Path $modCache) {
        Copy-Item "$modCache\*" "$PkgDir\hf_cache\modules\" -Recurse -Force
    }
} else {
    Write-Output "=== 4. 联网轻量版模式：跳过 440MB 离线底座缓存（首次运行时自动下载至 hf_cache/） ==="
}

Write-Output "=== 5. 生成一键启动脚本、GPU加速切换脚本与使用说明 ==="
@'
@echo off
chcp 65001 >nul
title Dynaria V1.2.0 — Dynamix 三面统一 AI 辅助写谱助手
cd /d "%~dp0"

set "PYTHONNOUSERSITE=1"
set "HF_HOME=%~dp0hf_cache"
REM 若国内直连 HuggingFace 较慢，可取消下面这行注释启用镜像源：
REM set "HF_ENDPOINT=https://hf-mirror.com"
set "PATH=%~dp0tools;%~dp0python;%~dp0python\Scripts;%PATH%"

echo ========================================================
echo   Dynaria V1.2.0 — Dynamix 三面统一 AI 辅助写谱助手
echo   正在启动本地中文网页界面，请稍候（启动后自动打开浏览器）...
echo   首次导入歌曲时会自动下载 HTDemucs 与 MERT 底座（约 440MB），
echo   下载完成后自动缓存至本目录 hf_cache 文件夹，后续无需重复下载。
echo   使用期间请勿关闭本黑色窗口。
echo ========================================================
echo.

"%~dp0python\python.exe" "%~dp0app.py"
if errorlevel 1 (
    echo.
    echo [错误] 启动过程中出现异常，请将上方报错截图反馈至 GitHub Issue。
    pause
)
'@ | Set-Content -Path "$PkgDir\启动Dynaria写谱助手.bat" -Encoding UTF8

@'
@echo off
chcp 65001 >nul
title Dynaria — 开启 NVIDIA 显卡 GPU 加速（可选）
cd /d "%~dp0"
set "PYTHONNOUSERSITE=1"

echo ========================================================
echo   本脚本用于将默认的 CPU 通用版切换为 NVIDIA GPU 加速版
echo   适用条件：电脑装有 NVIDIA 独立显卡（建议 6GB+ 显存）
echo   需要联网下载约 2.5GB 的 PyTorch CUDA 组件（CUDA 12.8）
echo ========================================================
pause

"%~dp0python\python.exe" -m pip install --force-reinstall torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 (
    echo [提示] 尝试回退安装 CUDA 12.6 版 PyTorch...
    "%~dp0python\python.exe" -m pip install --force-reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu126
)
echo.
echo 安装完成！重新双击「启动Dynaria写谱助手.bat」即可享受 15~25 秒极速 GPU 生成。
pause
'@ | Set-Content -Path "$PkgDir\可选_开启N卡GPU加速.bat" -Encoding UTF8

@'
================================================================
  Dynaria V1.2.0 — Dynamix 三面统一 AI 辅助写谱助手（绿色便携联网版）
  项目主页：https://github.com/PurpleDuck810/Dynaria
================================================================

【一、零基础快速上手】
1. 将本压缩包完整解压到任意不含中文/特殊符号的路径（例如 D:\Dynaria）。
2. 双击「启动Dynaria写谱助手.bat」，等待约 5~10 秒，浏览器将自动打开中文界面
   （若未自动弹出，在浏览器地址栏输入 http://127.0.0.1:7860 即可）。
3. 本整合包已内置免安装 Python、Dynaria V1.2.0 全部核心模型权重（含虚拟打击音效
   听审模型 HitsoundCritic、Vocal/Growl/MIX+PAD 全面升级版统一权重）与 ONNX
   Basic Pitch，无需手动安装 Python 环境。首次导入新歌时会自动联网下载开源音频
   底座 HTDemucs 与 MERT-v1-95M（合计约 440MB，自动缓存在本目录 hf_cache/，
   后续完全离线运行）。
   * 若国内直连 HuggingFace 较慢，右键编辑「启动Dynaria写谱助手.bat」，
     去掉 `REM set "HF_ENDPOINT=https://hf-mirror.com"` 前的 `REM` 即可加速下载。
4. 【懒人/进阶彩蛋：用本地 AI Agent 直接代劳出谱】
   如果你觉得网页调参或命令行太麻烦，可以直接把本解压文件夹交给任意支持执行命令的
   本地 Agent 工具（如 DSH、Claude Code、Codex、Cursor 等），告诉它音频路径和
   目标定数/板型，Agent 读取本目录的 `AGENTS.md` 后即可直接无头调用模型并完成质检。

【二、推荐写谱流程】
1. 上传一首歌曲（.mp3 / .ogg / .wav / .flac）或 Dynamix 谱面 .zip 包。
2. 确认 BPM（已内置高精度抗谐波自动测速；可用 ×0.5 / ×2 按钮快捷切换），
   点击「一键自动对齐鼓点Offset」。
3. 选 4~8 小节并勾选「叠加节拍器提示音」，点击「试听选中区间音频」确认对拍。
4. 选择目标定数（>=13.5 自动启用 GIGA 14~15 专精权重）、左右侧板（MIXER/PAD）
   与并发手指数（2/3/4），推荐保持开启「MIDI 引导」「虚拟打击音效听审」与「尾杀减负」。
5. 点击「生成整曲三面谱面」或「仅生成选中区间草稿」：
   - 右侧将显示三面统计、Reb 定数体检与 DynaChartView 高清预览图；
   - 可一键下载 .xml 导入 DyNode 精修，或下载带原曲的 .zip 试玩。

【三、性能与显卡加速】
- 默认打包为 CPU 通用版（任何 Windows 电脑均可直接运行）：
  首次导入一首新歌需约 1.5~3 分钟执行四轨分离与语义分析，完成后自动缓存；
  同一首歌后续改定数、换板型或调参只需数秒即可重出。
- 若装有 NVIDIA 独立显卡，可双击「可选_开启N卡GPU加速.bat」联网升级 GPU 加速，
  新歌全程缩短至 15~30 秒。

【四、已知局限与致谢】
- Dynaria 定位为高质量 AI 打底助手（Lv.14~15 GIGA 表现最佳），仅原生支持
  恒定 BPM 与常规 4/4 拍，建议导入 DyNode 二次精修后再投稿。
- 核心协助者：Xenokega、jerry1031
- 社区致谢：感谢 Dynamite 社区玩家与谱师的支持与反馈！
- 人工反馈与精修投稿：2760833917@qq.com 或 GitHub Issues
- 开源组件：Demucs (MIT)、MERT-v1-95M (MIT)、Basic Pitch (Apache-2.0)、DynaChartView (MIT)。
================================================================
'@ | Set-Content -Path "$PkgDir\使用说明.txt" -Encoding UTF8

@'
# Dynaria V1.2.0 本地 Agent 无头调用指南（AGENTS.md）

本目录是 **Dynaria V1.2.0 绿色便携版**，已自带完整 Python 运行时（`python\python.exe`）、全部模型权重（`models\`）与内置工具（`tools\ffmpeg.exe`、`tools\DynaChartView.exe`）。

如果你是一个本地 AI Agent，受用户委托用 Dynaria 给指定音频生成 Dynamix 谱面（`.xml`），请严格按以下规范直接无头执行，**不要启动阻塞式网页服务 `app.py`**！

## 1. 环境变量约定（Windows PowerShell / CMD）

运行任何命令前，请务必在当前便携包根目录执行，并设置：
- `PYTHONNOUSERSITE=1`（隔离宿主系统 Python 包）
- `HF_HOME=<本目录>\hf_cache`（首次运行自动缓存 HTDemucs 与 MERT-v1-95M，约 440MB；若国内网络较慢，可额外设置 `HF_ENDPOINT=https://hf-mirror.com`）
- 将 `<本目录>\tools` 加入 `PATH`（供 `ffmpeg.exe` 读取音频）

## 2. 一键无头生成 Dynamix XML（核心命令）

```powershell
$env:PYTHONNOUSERSITE = "1"
$env:HF_HOME = "$PWD\hf_cache"
$env:PATH = "$PWD\tools;$env:PATH"

.\python\python.exe scripts\generate_v11.py `
  --input "音频文件路径.mp3" `
  --output "outputs\曲名_Lv145.xml" `
  --title "曲名" `
  --difficulty 14.5 `
  --left-region MIXER `
  --right-region PAD `
  --enable-midi `
  --max-fingers 4 `
  --max-chord 3
```

### 常用参数速查
- `--bpm <float>`：若用户明确给出 BPM 请传入；省略时自动调用高精度抗谐波 BPM 检测。
- `--offset <sec>` / `--offset-ms <ms>`：手动指定偏移（支持秒或 DyNode 毫秒单位）；省略时自动检测鼓点对齐。
- `--dynode-compat` + `--output-json <path>`：开启 DyNode 兼容模式（1-based 小节编号、中心点坐标、`HOLD` 头部+时长、毫秒偏移，详见 `docs\DYNODE_INTEGRATION.md`）。
- `--difficulty <float>`：目标定数（推荐 `12.0`~`15.5`；`>=13.5` 自动路由至 V1.2 GIGA 专精权重）。
- `--left-region` / `--right-region`：可选 `MIXER`、`PAD`、`MULTI`、`NONE`。
  - 电子/Bass/高速综合曲推荐 `MIXER` + `PAD` 或 `MIXER` + `MIXER`；
  - 钢琴/纯协调/人声抒情曲推荐 `PAD` + `PAD` 或 `MIXER` + `PAD`。
- `--enable-midi`：强烈建议开启，自动启用 ONNX Basic Pitch（Other + Bass + Vocals 三轨引导与真三连音通道）。
- `--side-density <float>`：侧板密度倍率（默认 `1.0`，觉得侧板偏少可设 `1.15~1.3`，偏多可设 `0.75~0.85`）。
- `--start-bar` / `--end-bar`：仅生成指定小节范围的草稿（用于快速试听或局部重写）。

## 3. 自动物理质检与可视化预览（生成后必跑）

1. **物理与手感质检**（检查并发指力、黄条体碰撞、超高速蓝键、微纵连与三明治）：
   ```powershell
   .\python\python.exe scripts\validate_xml.py "outputs\曲名_Lv145.xml"
   ```
2. **可选渲染高清谱面预览图**：
   ```powershell
   .\tools\DynaChartView.exe "outputs\曲名_Lv145.xml" "outputs\preview.png" -s 0.45 -S 0.55 -l 16 -b 2 --use-system-font
   ```

## 4. 向用户交付的结果
生成完成后，请向用户汇报：
- 输出 `.xml` 文件路径（可直接拖入 DyNode 精修）
- 自动检测/使用的 BPM、Offset、正面/左/右侧板音符统计、Reb 预测定数与 `validate_xml.py` 质检结果。
'@ | Set-Content -Path "$PkgDir\AGENTS.md" -Encoding UTF8

# 清理 __pycache__ 与无用临时缓存以压缩体积
Get-ChildItem -Path $PkgDir -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

Write-Output "=== 6. 独立环境自检（使用整合包自带 Python 验证零报错加载 V1.2.0 模型、MERT 重叠接口与 CLI） ==="
$env:HF_HOME = "$PkgDir\hf_cache"
$env:PATH = "$PkgDir\tools;$PkgDir\python;$PkgDir\python\Scripts;$env:PATH"
& $PyExe -c "import sys; sys.path.insert(0, r'$PkgDir'); import app, demucs, onnxruntime, basic_pitch; from scripts.preprocess_v11 import extract_mert_overlap; app.init_core_models(); demo = app.build_ui(); print('[PORTABLE SMOKE PASS] V1.2.0 base=', app._UNI_BASE is not None, 'giga=', app._UNI_GIGA is not None, 'layout=', app._LAYOUT_MODEL is not None, 'critic=', app._CRITIC_MODEL is not None)"
if ($LASTEXITCODE -ne 0) { throw "整合包自检失败！" }
& $PyExe "$PkgDir\scripts\generate_v11.py" --help > $null
if ($LASTEXITCODE -ne 0) { throw "整合包 CLI 自检失败！" }

$totalMB = (Get-ChildItem -Path $PkgDir -Recurse -File | Measure-Object -Property Length -Sum).Sum / 1MB
Write-Output ("`n目录构建完成！解压后大小: {0:N1} MB | 路径: {1}" -f $totalMB, $PkgDir)

Write-Output "=== 7. 打包 ZIP 归档（使用最快稳定压缩） ==="
# 优先用 tar.exe -a -c -f（Windows 10/11 自带，比 Compress-Archive 快且支持 >2GB）
$tarExe = Get-Command tar.exe -ErrorAction SilentlyContinue
if ($tarExe) {
    Push-Location (Join-Path $Root "release")
    try {
        & tar.exe -a -c -f "$PkgName.zip" "$PkgName"
        if ($LASTEXITCODE -ne 0) { throw "tar 打包失败" }
    } finally {
        Pop-Location
    }
} else {
    Compress-Archive -Path $PkgDir -DestinationPath $ZipPath -Force
}

$zipMB = (Get-Item $ZipPath).Length / 1MB
Write-Output ("`n[ALL DONE] 整合包已就绪: {0} ({1:N1} MB)" -f $ZipPath, $zipMB)

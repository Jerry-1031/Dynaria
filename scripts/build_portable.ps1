$ErrorActionPreference = "Stop"

$Root = "c:\Users\27608\Documents\AGY"
$PkgDir = Join-Path $Root "release\DynamixAI-V0.5-Portable"
$PyDir = Join-Path $PkgDir "python"
$TmpDl = Join-Path $Root "release\_dl_cache"

New-Item -ItemType Directory -Force -Path $TmpDl | Out-Null
if (Test-Path $PkgDir) { Remove-Item -Recurse -Force $PkgDir }
New-Item -ItemType Directory -Force -Path $PkgDir, $PyDir, "$PkgDir\src", "$PkgDir\scripts", "$PkgDir\models", "$PkgDir\tools", "$PkgDir\hf_cache\hub", "$PkgDir\hf_cache\modules" | Out-Null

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
    Invoke-WebRequest -Uri "https://bootstrap.pypa.io/get-pip.py" -OutFile $getPip
}
$PyExe = Join-Path $PyDir "python.exe"
& $PyExe $getPip --no-warn-script-location
if ($LASTEXITCODE -ne 0) { throw "get-pip 失败" }

Write-Output "=== 2. 安装 CPU 通用版 PyTorch 与推理/WebUI依赖 ==="
& $PyExe -m pip install --no-warn-script-location torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { throw "PyTorch CPU 安装失败" }

& $PyExe -m pip install --no-warn-script-location demucs librosa soundfile einops transformers pillow gradio pyyaml tqdm
if ($LASTEXITCODE -ne 0) { throw "核心依赖安装失败" }

& $PyExe -m pip install --no-warn-script-location --no-deps nnAudio
if ($LASTEXITCODE -ne 0) { throw "nnAudio 安装失败" }

Write-Output "=== 3. 复制项目推理源码、模型权重与自带工具 ==="
Copy-Item "$Root\app.py" "$PkgDir\app.py" -Force
Copy-Item "$Root\CREDITS.md" "$PkgDir\CREDITS.md" -Force

foreach ($f in @("chart_parser.py", "credits.py", "front_features.py", "hand_dp.py", "model_v04_layout.py", "model_v04_onset.py", "model_v05_onset.py", "model.py", "onset_refine.py")) {
    if (Test-Path "$Root\src\$f") { Copy-Item "$Root\src\$f" "$PkgDir\src\$f" -Force }
}
"" | Set-Content -Path "$PkgDir\src\__init__.py" -Encoding UTF8

foreach ($f in @("chart_parser_safe.py", "extract_mert.py", "generate.py", "generate_v04.py", "generate_v05.py", "preprocess.py", "render_compare.py")) {
    if (Test-Path "$Root\scripts\$f") { Copy-Item "$Root\scripts\$f" "$PkgDir\scripts\$f" -Force }
}
"" | Set-Content -Path "$PkgDir\scripts\__init__.py" -Encoding UTF8

Copy-Item "$Root\models\v05_onset_best.pt" "$PkgDir\models\v05_onset_best.pt" -Force
Copy-Item "$Root\models\v04_layout_best.pt" "$PkgDir\models\v04_layout_best.pt" -Force

Copy-Item "$Root\tools\DynaChartView.exe" "$PkgDir\tools\DynaChartView.exe" -Force
Copy-Item "$Root\tools\DynaChartView_LICENSE.txt" "$PkgDir\tools\DynaChartView_LICENSE.txt" -Force

$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")
$ffmpegExe = (Get-Command ffmpeg -ErrorAction Stop).Source
Copy-Item $ffmpegExe "$PkgDir\tools\ffmpeg.exe" -Force

Write-Output "=== 4. 打包纯离线 HuggingFace 缓存（HTDemucs + MERT-v1-95M） ==="
Copy-Item "C:\Users\27608\.cache\huggingface\hub\models--adefossez--HTDemucs" "$PkgDir\hf_cache\hub\models--adefossez--HTDemucs" -Recurse -Force
Copy-Item "C:\Users\27608\.cache\huggingface\hub\models--m-a-p--MERT-v1-95M" "$PkgDir\hf_cache\hub\models--m-a-p--MERT-v1-95M" -Recurse -Force
if (Test-Path "C:\Users\27608\.cache\huggingface\modules") {
    Copy-Item "C:\Users\27608\.cache\huggingface\modules\*" "$PkgDir\hf_cache\modules\" -Recurse -Force
}

Write-Output "=== 5. 生成一键启动脚本与使用说明 ==="
@'
@echo off
chcp 65001 >nul
title Dynamix AI 正面打底草稿助手 V0.5
cd /d "%~dp0"

set "PYTHONNOUSERSITE=1"
set "HF_HOME=%~dp0hf_cache"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "PATH=%~dp0tools;%~dp0python;%~dp0python\Scripts;%PATH%"

echo ========================================================
echo   Dynamix AI 正面打底草稿助手 (V0.5 绿色离线便携版)
echo   正在启动本地网页界面，请稍候（启动后将自动打开浏览器）...
echo   使用期间请勿关闭本黑色窗口。
echo ========================================================
echo.

"%~dp0python\python.exe" "%~dp0app.py"
if errorlevel 1 (
    echo.
    echo [错误] 启动过程中出现异常，请将上方报错截图发给作者排查。
    pause
)
'@ | Set-Content -Path "$PkgDir\启动打底助手.bat" -Encoding UTF8

@'
@echo off
chcp 65001 >nul
title 开启 NVIDIA 显卡 GPU 加速（可选）
cd /d "%~dp0"
set "PYTHONNOUSERSITE=1"

echo ========================================================
echo   本脚本用于将默认的 CPU 通用版切换为 NVIDIA GPU 加速版
echo   适用条件：电脑装有 NVIDIA 独立显卡（4GB显存及以上）
echo   需要联网下载约 2.5GB 的 PyTorch CUDA 组件（CUDA 12.6）
echo ========================================================
pause

"%~dp0python\python.exe" -m pip install --force-reinstall torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126
if errorlevel 1 (
    echo [提示] 如果提示版本不匹配，尝试自动安装最新 CUDA 12.6 版 PyTorch...
    "%~dp0python\python.exe" -m pip install --force-reinstall torch torchaudio --index-url https://download.pytorch.org/whl/cu126
)
echo.
echo 安装完成！重新双击「启动打底助手.bat」即可享受 10 秒极速 GPU 生成。
pause
'@ | Set-Content -Path "$PkgDir\可选_开启N卡GPU加速.bat" -Encoding UTF8

@'
================================================================
  Dynamix AI 正面打底草稿助手（V0.5 测试版）使用说明
================================================================

【一、快速上手】
1. 将本压缩包完整解压到任意不含特殊符号的文件夹（如 D:\DynamixAI）。
2. 双击「启动打底助手.bat」，等待约 5~10 秒，浏览器会自动打开中文操作界面
   （若未自动弹出，手动在浏览器输入 http://127.0.0.1:7860 即可）。
3. 本整合包已内置全部模型权重与离线依赖，无需安装 Python，无需科学上网。

【二、推荐写谱流程】
1. 上传一首歌曲（.mp3 / .ogg / .wav）或 Dynamix 谱面 .zip 包。
2. 填入 BPM（可用 ×0.5 / ×2 按钮快速切半速或倍速），选择拍号（常规 4/4）。
3. 点击「一键自动对齐鼓点 Offset」，随后输入起始与结束小节（如 16 ~ 24），
   勾选「叠加节拍器提示音」点击「试听选中区间音频」确认对拍无误。
4. 调节目标难度定数（Lv.3 ~ Lv.16 自动控制舍音疏密）、采音风格（DEFAULT /
   Xenokega 等）和双押倾向，按需展开「四轨声部舍音推子」控制鼓组/人声/Lead权重。
5. 点击「生成整曲正面草稿」或「仅生成选中区间草稿」：
   - 右侧将自动调用 DynaChartView 渲染高清预览图；
   - 可一键下载 .xml 草稿导入 DyNode 精修大小键与侧面，或下载带原曲的 .zip 试玩。

【三、性能与缓存说明】
- 默认打包为 CPU 通用版（任何 Windows 电脑零报错直接能跑）：
  首次导入一首新歌需要约 1.5~3 分钟进行四轨分轨与音色分析，完成后会自动缓存；
  同一首歌后续反复改难度、换风格、拉推子或选小节重摇，只需 3~5 秒即可秒出！
- 如果你电脑装有 NVIDIA 独立显卡（4GB 显存及以上），可双击「可选_开启N卡GPU加速.bat」
  联网切换至 GPU 加速版，首次新歌缩短至 10~25 秒，后续调参不到 1 秒。

【四、定位与致谢】
- 本工具定位为 Dynamix 正面采音与基础手序打底草稿助手，统一输出干净的 1.0 标准键宽，
  不建议将未经人工精修的 AI 直出谱面直接投稿 Ranked 审核。
- 特别鸣谢授权提供初始核心数据集的社区谱师：Xenokega。
- 第三方开源组件致谢：Demucs (MIT)、MERT-v1-95M (MIT)、DynaChartView (MIT)。
================================================================
'@ | Set-Content -Path "$PkgDir\使用说明.txt" -Encoding UTF8

# 清理 __pycache__ 保持干净
Get-ChildItem -Path $PkgDir -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

$totalMB = (Get-ChildItem -Path $PkgDir -Recurse -File | Measure-Object -Property Length -Sum).Sum / 1MB
Write-Output ("`n绿色整合包构建完成！目录大小: {0:N1} MB | 路径: {1}" -f $totalMB, $PkgDir)

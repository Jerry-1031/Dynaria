"""环境自检脚本：验证FFmpeg、CUDA/BF16算力与音频特征管线。"""

import shutil
import subprocess
import sys

import einops
import librosa
import numpy as np
import sklearn
import soundfile as sf
import torch
import torchaudio
import demucs


def main() -> None:
    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__} | torchaudio: {torchaudio.__version__}")
    print(f"demucs: {demucs.__version__} | librosa: {librosa.__version__} | soundfile: {sf.__version__}")
    print(f"einops: {einops.__version__} | scikit-learn: {sklearn.__version__}")

    # 1. 检查FFmpeg
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        raise RuntimeError("未找到ffmpeg，请检查PATH环境变量。")
    ver_line = subprocess.check_output([ffmpeg_path, "-version"], text=True).splitlines()[0]
    print(f"FFmpeg: {ver_line}")

    # 2. 检查CUDA与BF16计算
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA不可用！")
    device_name = torch.cuda.get_device_name(0)
    bf16_ok = torch.cuda.is_bf16_supported()
    print(f"GPU: {device_name} | CUDA: {torch.version.cuda} | BF16支持: {bf16_ok}")

    x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    y = torch.matmul(x, x)
    torch.cuda.synchronize()
    print(f"GPU BF16矩阵乘法自检通过，输出形状: {tuple(y.shape)}")

    # 3. 检查音频特征提取（1秒440Hz合成信号）
    sr = 22050
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    wave = 0.5 * np.sin(2 * np.pi * 440.0 * t)
    mel = librosa.feature.melspectrogram(y=wave, sr=sr, n_mels=64)
    onset = librosa.onset.onset_strength(y=wave, sr=sr)
    print(f"音频特征自检通过，Mel形状: {mel.shape} | Onset长度: {len(onset)}")

    # 4. 检查demucs API可导入
    from demucs.api import Separator
    print(f"Demucs Separator类加载成功: {Separator}")

    print("\n全部自检项均已通过，开发环境就绪！")


if __name__ == "__main__":
    main()

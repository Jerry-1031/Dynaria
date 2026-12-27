"""Dynaria Hugging Face 预训练权重自动拉取辅助模块。

本地 `models/` 目录已有权重时直接返回路径（零网络请求、100% 兼容离线模式）；
当源码用户首次运行缺少权重时，自动从 `PurpleDuck810/Dynaria` 下载至 `models/` 目录。
"""

from __future__ import annotations

from pathlib import Path

DEFAULT_HF_REPO_ID = "PurpleDuck810/Dynaria"


def ensure_dynaria_weight(
    filename: str,
    models_dir: Path,
    repo_id: str = DEFAULT_HF_REPO_ID,
    required: bool = True,
) -> Path:
    """确保指定权重存在于 `models_dir/filename`，不存在时自动从 Hugging Face 拉取。"""
    models_dir.mkdir(parents=True, exist_ok=True)
    local_path = models_dir / filename
    if local_path.exists():
        return local_path

    try:
        from huggingface_hub import hf_hub_download

        print(f"[Dynaria 权重拉取] 本地未找到 {filename}，正在从 Hugging Face ({repo_id}) 自动下载…")
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(models_dir),
        )
        return Path(downloaded)
    except Exception as exc:
        if required:
            raise FileNotFoundError(
                f"无法自动下载 {filename}（来源：{repo_id}）：{exc}\n"
                f"请手动从 https://huggingface.co/{repo_id} 下载并放入 {models_dir} 目录"
                f"（国内用户可先设置环境变量 HF_ENDPOINT=https://hf-mirror.com）。"
            ) from exc
        print(f"[Dynaria 权重拉取] 可选权重 {filename} 下载跳过：{exc}")
        return local_path

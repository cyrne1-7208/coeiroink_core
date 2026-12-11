# ESPnet VITSチェックポイントから推論に必要な重みだけを読み込む処理

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

_VITS_TRAINING_MODULES = (
    "discriminator",
    "generator_adv_loss",
    "discriminator_adv_loss",
    "feat_match_loss",
    "mel_loss",
    "kl_loss",
)


# COEIROINKが使用するText2Speechの推論用インターフェースだけを保持するクラス
class GeneratorOnlyText2Speech:
    def __init__(
        self,
        *,
        model: torch.nn.Module,
        train_args: argparse.Namespace,
        preprocess_fn: Callable[[str, dict[str, str]], dict[str, np.ndarray]],
        device: str,
        noise_scale: float,
        noise_scale_dur: float,
    ) -> None:
        self.model = model
        self.tts = model.tts
        self.train_args = train_args
        self.preprocess_fn = preprocess_fn
        self.device = device
        self.decode_conf = {
            "use_teacher_forcing": False,
            "alpha": 1.0,
            "noise_scale": noise_scale,
            "noise_scale_dur": noise_scale_dur,
        }

    @torch.no_grad()
    def __call__(
        self,
        text: str | torch.Tensor | np.ndarray,
        decode_conf: dict[str, Any] | None = None,
    ) -> dict[str, torch.Tensor]:
        from espnet2.torch_utils.device_funcs import to_device

        if isinstance(text, str):
            text = self.preprocess_fn("<dummy>", {"text": text})["text"]
        batch = to_device({"text": text}, self.device)
        config = self.decode_conf
        if decode_conf is not None:
            config = self.decode_conf | decode_conf
        # 現行ESPnetのVITSは継続長も返すため、アライメントからの再集計は不要
        return self.model.inference(**batch, **config)


def _read_train_args(config_path: Path) -> argparse.Namespace:
    try:
        # 大きなtoken_listを含む設定を速く読むため、libyamlによるC実装のSafeLoaderを使う。
        config = yaml.load(
            config_path.read_text(encoding="utf-8"), Loader=yaml.CSafeLoader
        )
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise RuntimeError(f"failed to read ESPnet config: {config_path}") from error
    if not isinstance(config, dict):
        raise TypeError(f"ESPnet config must be a YAML mapping: {config_path}")
    return argparse.Namespace(**config)


# TTSTask.build_modelと同じ引数で、推論に使うVITSとそれを包むESPnetTTSModelだけを構築する。
#
# TTSTaskのimportは全TTSモデルを読み込んで起動を遅くするため、VITSの構築に必要なクラスだけを読み込む。
def _build_vits_model(train_args: argparse.Namespace) -> torch.nn.Module:
    from espnet2.gan_tts.vits.vits import VITS
    from espnet2.tts.espnet_model import ESPnetTTSModel
    from espnet2.tts.feats_extract.linear_spectrogram import LinearSpectrogram

    if getattr(train_args, "tts", None) != "vits":
        raise TypeError("generator-only loading supports ESPnet VITS models only")
    token_list = getattr(train_args, "token_list", None)
    if not isinstance(token_list, list):
        raise TypeError("the loaded ESPnet config does not contain token_list")
    odim = train_args.odim
    if odim is None:
        # odimは学習時のposterior encoderの入力次元で、学習時の特徴量抽出と同じ方法で求める。
        if train_args.feats_extract != "linear_spectrogram":
            raise TypeError(
                "generator-only loading supports linear spectrogram VITS models only"
            )
        odim = LinearSpectrogram(**train_args.feats_extract_conf).output_size()
    # 学習時の特徴量抽出と正規化は推論で使わないため、構築しない。
    return ESPnetTTSModel(
        feats_extract=None,
        pitch_extract=None,
        energy_extract=None,
        normalize=None,
        pitch_normalize=None,
        energy_normalize=None,
        tts=VITS(idim=len(token_list), odim=odim, **train_args.tts_conf),
    )


def _prune_training_modules(model: torch.nn.Module) -> None:
    tts = model.tts
    generator = tts.generator
    if not hasattr(generator, "posterior_encoder"):
        raise RuntimeError("unsupported VITS generator without posterior_encoder")

    for name in _VITS_TRAINING_MODULES:
        setattr(tts, name, None)
    generator.posterior_encoder = None
    tts._cache = None


def _restore_relative_position_encodings(model: torch.nn.Module) -> None:
    from espnet2.legacy.nets.pytorch_backend.transformer.embedding import (
        RelPositionalEncoding,
    )

    for module in model.modules():
        if not isinstance(module, RelPositionalEncoding):
            continue
        position = module.pe
        if not isinstance(position, torch.Tensor) or position.device.type != "meta":
            continue
        max_length = (position.size(1) + 1) // 2
        module.pe = None
        # バッファとして登録されていない相対位置埋め込みは、to_empty後もmetaテンソルのまま残るため、設定済みの最大長でCPU上に作り直す。
        module.extend_pe(torch.empty((1, max_length), dtype=torch.float32))


def _move_relative_position_encodings(
    model: torch.nn.Module,
    device: str,
) -> None:
    from espnet2.legacy.nets.pytorch_backend.transformer.embedding import (
        RelPositionalEncoding,
    )

    for module in model.modules():
        if isinstance(module, RelPositionalEncoding):
            module.pe = module.pe.to(device=device, dtype=torch.float32)


def _checkpoint_state(model_path: Path) -> Mapping[str, torch.Tensor]:
    state: object = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    if isinstance(state, Mapping) and isinstance(state.get("module"), Mapping):
        state = state["module"]
    if not isinstance(state, Mapping) or not all(
        isinstance(key, str) and isinstance(value, torch.Tensor)
        for key, value in state.items()
    ):
        raise RuntimeError("unsupported ESPnet checkpoint state")
    return state


def _load_inference_state(model: torch.nn.Module, model_path: Path) -> None:
    checkpoint = _checkpoint_state(model_path)
    # 学習専用の重みだけを除き、必要なキーの不足と形状不一致はload_state_dictの厳密検証に任せる。
    selected = {
        name: checkpoint[name] for name in model.state_dict() if name in checkpoint
    }

    # Windowsでモデルファイルをロックし続けないよう、assign=Falseでmmap領域から重みをコピーしてファイルハンドルを解放する。
    model.load_state_dict(selected, strict=True, assign=False)


# VITSの構造だけをPyTorchのmetaデバイス上で構築し、推論用generatorの重みを厳密に読み込む。
def load_generator_only_text_to_speech(
    *,
    config_path: Path,
    model_path: Path,
    device: str,
    noise_scale: float,
    noise_scale_dur: float,
) -> GeneratorOnlyText2Speech:
    from espnet2.train.preprocessor import CommonPreprocessor

    train_args = _read_train_args(config_path)
    with torch.device("meta"):
        model = _build_vits_model(train_args)
    if getattr(model.tts, "use_gst", False):
        raise RuntimeError("generator-only loading does not support GST VITS models")

    _prune_training_modules(model)
    # 重みをCPU上に展開してから転送せず、推論デバイス上の領域へ直接読み込む。
    model.to_empty(device=device)
    _restore_relative_position_encodings(model)
    _load_inference_state(model, model_path)
    model.eval()
    _move_relative_position_encodings(model, device)

    # TTSTask.build_preprocess_fnと同じ引数で、推論用の前処理を構築する。
    if not train_args.use_preprocessor:
        raise RuntimeError("ESPnet config does not provide a text preprocessor")
    preprocess_fn = CommonPreprocessor(
        train=False,
        token_type=train_args.token_type,
        token_list=train_args.token_list,
        bpemodel=train_args.bpemodel,
        non_linguistic_symbols=train_args.non_linguistic_symbols,
        text_cleaner=train_args.cleaner,
        g2p_type=train_args.g2p,
    )
    return GeneratorOnlyText2Speech(
        model=model,
        train_args=train_args,
        preprocess_fn=preprocess_fn,
        device=device,
        noise_scale=noise_scale,
        noise_scale_dur=noise_scale_dur,
    )


__all__ = ["GeneratorOnlyText2Speech", "load_generator_only_text_to_speech"]

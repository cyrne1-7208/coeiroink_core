import gc
import json
import logging
import math
import threading
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from typing import cast

import numpy as np
import torch
import yaml

from .devices import DeviceBackend, DeviceSelection, normalize_backend, resolve_device
from .directml import DirectMLVitsMode
from .espnet_inference import optimize_espnet_for_inference
from .espnet_vits_loader import load_generator_only_text_to_speech
from .model_memory import model_load_memory_error
from .opencl import OpenCLVitsMode
from .pyworld_compat import load_pyworld
from .vits_decoder import VitsDecoder, install_vits_decoder
from .waveform import (
    _configure_resampler_threads,
    ensure_resampler_available,
    resample_waveform,
    trim_silence,
)

_LOGGER = logging.getLogger(__name__)

# COEIROINKのVITS推論で使用するノイズ尺度
_VITS_NOISE_SCALE = 0.333


# boolはintのサブクラスなので、整数の引数としては受け付けない。
def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _world_f0(wave: np.ndarray, sampling_rate: int) -> tuple[np.ndarray, np.ndarray]:
    world = load_pyworld()
    f0, time_axis = world.harvest(wave, sampling_rate)
    return world.stonemask(wave, f0, time_axis, sampling_rate), time_axis


# CheapTrickとD4Cをフレーム区間に分け、Torchと同じCPUスレッド数で並列実行する。
#
# WORLDは呼び出しごとに安全用の微小な乱数を初期化するため、区間に分けると無音に近いフレームの値がわずかに変わる。
def _chunked_world_spectra(
    wave: np.ndarray, f0: np.ndarray, time_axis: np.ndarray, sampling_rate: int
) -> tuple[np.ndarray, np.ndarray]:
    world = load_pyworld()
    bounds = np.linspace(0, f0.size, torch.get_num_threads() + 1, dtype=int)
    spans = [(start, end) for start, end in pairwise(bounds) if start < end]
    with ThreadPoolExecutor(max_workers=len(spans)) as executor:
        futures = [
            [
                executor.submit(
                    analysis, wave, f0[start:end], time_axis[start:end], sampling_rate
                )
                for start, end in spans
            ]
            for analysis in (world.cheaptrick, world.d4c)
        ]
        spectral_envelope, aperiodicity = (
            np.concatenate([future.result() for future in group]) for group in futures
        )
    return spectral_envelope, aperiodicity


# TorchとNumbaに、指定された同一のCPUスレッド数を設定する。
def _configure_cpu_threads(num_threads: int) -> None:
    torch.set_num_threads(num_threads)
    # PyTorchのinter-opスレッド数は並列処理開始後に変更できないため、既存値と異なる場合だけ設定し、変更不能ならPyTorchの例外を伝播させる。
    if torch.get_num_interop_threads() != num_threads:
        torch.set_num_interop_threads(num_threads)

    _configure_resampler_threads(num_threads)


# モデル生成時にだけESPnetの推論スタックを読み込む。
@lru_cache(maxsize=1)
def _load_text_to_speech() -> type:
    from espnet2.bin.tts_inference import Text2Speech

    return Text2Speech


# 文字変換のみの呼び出し時には推論関連の依存モジュールを読み込まない。
@lru_cache(maxsize=1)
def _load_g2p_prosody() -> Callable[..., list[str]]:
    from espnet2.text.phoneme_tokenizer import pyopenjtalk_g2p_prosody

    return pyopenjtalk_g2p_prosody


# モデル生成時にトークンID変換器を読み込む。
@lru_cache(maxsize=1)
def _load_token_id_converter() -> type:
    from espnet2.text.token_id_converter import TokenIDConverter

    return TokenIDConverter


# COEIROINK Coreが送出する例外の基底クラス
class CoeiroCoreError(RuntimeError):
    pass


# MYCOEIROINK話者パッケージが不正な場合の例外
class SpeakerInfoError(CoeiroCoreError):
    pass


# 指定されたMYCOEIROINKスタイルが未導入の場合の例外
class StyleNotFoundError(CoeiroCoreError):
    pass


# 従来形式のスタイルIDが複数話者に一致する場合の例外
class AmbiguousStyleError(CoeiroCoreError):
    pass


# 導入済みMYCOEIROINKモデルを読み込めない場合の例外
class ModelLoadError(CoeiroCoreError):
    pass


# 読み込み済みMYCOEIROINKモデルの推論に失敗した場合の例外
class SynthesisError(CoeiroCoreError):
    pass


# 音声合成パラメーターが有効範囲外の場合の例外
class InvalidSynthesisParameterError(CoeiroCoreError, ValueError):
    pass


@dataclass(frozen=True)
class ModelPath:
    model_path: Path
    config_path: Path
    hop_length: int


# VITSの生波形と音響フレーム単位のトークン継続長
@dataclass(frozen=True)
class PredictionResult:
    wav: np.ndarray
    duration_frames: list[int]


ModelKey = tuple[str, int]


# 新しいdevice指定と互換用のuse_gpu指定を検証し、一つの設定に変換する。
def _resolve_inference_device(
    *,
    device: str | DeviceBackend | DeviceSelection | None,
    use_gpu: bool | None,
    device_index: int,
    opencl_platform_index: int,
) -> DeviceSelection:
    if isinstance(device, DeviceSelection):
        if use_gpu is not None or device_index != 0 or opencl_platform_index != 0:
            raise ValueError(
                "a resolved device cannot be combined with use_gpu or device indices"
            )
        return device

    if use_gpu is not None:
        legacy_backend = DeviceBackend.CUDA if use_gpu else DeviceBackend.CPU
        if device is not None and normalize_backend(device) is not legacy_backend:
            raise ValueError(
                f"device={normalize_backend(device).value!r} conflicts with "
                f"use_gpu={use_gpu!r}"
            )
        device = legacy_backend

    return resolve_device(
        device or DeviceBackend.CPU,
        device_index=device_index,
        platform_index=opencl_platform_index,
    )


_PROSODY_BOUNDARY_MARKERS = frozenset(("[", "]", "#"))
_MAX_PAUSE_CONTROLLED_SECONDS = 600.0


# ESPnetが返したトークン長を使い、句読点由来の休止だけを置き換える。
def _replace_internal_pauses(
    wave: np.ndarray,
    tokens: Sequence[str],
    duration_frames: Sequence[int],
    sampling_rate: int,
    speed_scale: float,
    pause_length: float | None,
    pause_length_scale: float,
) -> np.ndarray:
    if len(tokens) != len(duration_frames):
        raise SynthesisError("ESPnet token and duration counts do not match")
    total_frames = sum(duration_frames)
    if total_frames <= 0 or wave.size % total_frames != 0:
        raise SynthesisError("ESPnet duration frames do not align with the waveform")
    samples_per_frame = wave.size // total_frames

    pauses: list[tuple[int, int]] = []
    cursor = 0
    pending_samples = 0
    for token, frame_count in zip(tokens, duration_frames, strict=True):
        if frame_count < 0:
            raise SynthesisError("ESPnet returned a negative token duration")
        token_samples = frame_count * samples_per_frame
        if token in _PROSODY_BOUNDARY_MARKERS:
            # ESPnetが境界記号にも割り当てた長さを次の区間へ加え、記号を除いた後も波形との対応を保つ。
            pending_samples += token_samples
            continue
        if token == "_":
            start = cursor
            cursor += pending_samples + token_samples
            pauses.append((start, cursor))
            pending_samples = 0
            continue
        cursor += pending_samples + token_samples
        pending_samples = 0
    cursor += pending_samples
    if cursor != wave.size:
        raise SynthesisError("ESPnet durations did not consume the waveform")

    chunks: list[np.ndarray] = []
    cursor = 0
    output_samples = wave.size
    max_output_samples = round(sampling_rate * _MAX_PAUSE_CONTROLLED_SECONDS)
    for start, end in pauses:
        chunks.append(wave[cursor:start])
        target_samples = (
            round((end - start) * pause_length_scale)
            if pause_length is None
            else round(sampling_rate * pause_length * pause_length_scale / speed_scale)
        )
        output_samples += target_samples - (end - start)
        if output_samples > max_output_samples:
            raise InvalidSynthesisParameterError(
                f"controlled waveform must not exceed {_MAX_PAUSE_CONTROLLED_SECONDS} seconds"
            )
        chunks.append(np.zeros(target_samples, dtype=wave.dtype))
        cursor = end
    chunks.append(wave[cursor:])
    return np.concatenate(chunks)


# MYCOEIROINKのメタデータとモデル配置を検証し、話者UUIDとスタイルIDの対応表を作るクラス
class MetaManager:
    def __init__(self, speaker_info_dir: str | Path = Path("speaker_info")) -> None:
        self.speaker_info_dir = Path(speaker_info_dir).expanduser().resolve()
        self.speaker_infos: list[dict] = []
        self.model_map: dict[ModelKey, ModelPath] = {}
        self.style_id_speaker_uuids: dict[int, list[str]] = {}
        # 話者間で一意な従来形式のスタイルIDを使う呼び出し元との互換性を保つ。
        self.id_model_map: dict[int, ModelPath] = {}

        if not self.speaker_info_dir.is_dir():
            raise SpeakerInfoError(
                f"Speaker information directory does not exist: {self.speaker_info_dir}"
            )

        speaker_uuids: set[str] = set()
        for speaker_path in self._speaker_paths():
            self.speaker_infos.append(self._load_speaker(speaker_path, speaker_uuids))
        self._finalize_indexes()

    # 利用者が配置した話者ディレクトリだけを安定した順序で返す。
    def _speaker_paths(self) -> list[Path]:
        return sorted(
            path
            for path in self.speaker_info_dir.iterdir()
            if path.is_dir()
            and not path.name.startswith(".")
            and path.name != "__MACOSX"
        )

    @staticmethod
    def _read_metadata(speaker_path: Path) -> tuple[Path, dict]:
        metas_path = speaker_path / "metas.json"
        if not metas_path.is_file():
            raise SpeakerInfoError(
                f"metas.json is missing from MYCOEIROINK directory: {speaker_path}"
            )
        try:
            metadata = json.loads(metas_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise SpeakerInfoError(
                f"Failed to read MYCOEIROINK metadata: {metas_path}"
            ) from error
        if not isinstance(metadata, dict):
            raise SpeakerInfoError(
                f"MYCOEIROINK metadata must be a JSON object: {metas_path}"
            )
        return metas_path, metadata

    # 1スタイルを検証し、公開メタデータとモデル配置を返す。
    @staticmethod
    def _load_style(
        speaker_path: Path,
        metas_path: Path,
        speaker_uuid: str,
        style: object,
        speaker_style_ids: set[int],
    ) -> tuple[dict[str, object], int, ModelPath]:
        if not isinstance(style, dict):
            raise SpeakerInfoError(f"Each style must be a JSON object: {metas_path}")
        style_id = style.get("styleId")
        style_name = style.get("styleName")
        if not _is_strict_int(style_id):
            raise SpeakerInfoError(f"styleId is missing or invalid: {metas_path}")
        if not isinstance(style_name, str) or not style_name.strip():
            raise SpeakerInfoError(f"styleName is missing or invalid: {metas_path}")
        if style_id in speaker_style_ids:
            raise SpeakerInfoError(
                f"Duplicate styleId {style_id} for speakerUuid {speaker_uuid}"
            )
        speaker_style_ids.add(style_id)

        model_folder_path = speaker_path / "model" / str(style_id)
        config_path = model_folder_path / "config.yaml"
        model_paths = sorted(model_folder_path.glob("*.pth"))
        if not config_path.is_file():
            raise SpeakerInfoError(
                f"config.yaml is missing for style {style_id}: {config_path}"
            )
        if len(model_paths) != 1:
            raise SpeakerInfoError(
                f"Style {style_id} must contain exactly one .pth model; "
                f"found {len(model_paths)} in {model_folder_path}"
            )
        try:
            config = yaml.load(
                config_path.read_text(encoding="utf-8"), Loader=yaml.CSafeLoader
            )
        except (OSError, UnicodeError, yaml.YAMLError) as error:
            raise SpeakerInfoError(
                f"Failed to read model config: {config_path}"
            ) from error
        if not isinstance(config, dict):
            raise SpeakerInfoError(
                f"Model config must be a YAML mapping: {config_path}"
            )
        feats_extract_conf = config.get("feats_extract_conf") or {}
        if not isinstance(feats_extract_conf, dict):
            raise SpeakerInfoError(
                f"feats_extract_conf must be a mapping: {config_path}"
            )
        hop_length = feats_extract_conf.get("hop_length", 512)
        if not _is_strict_int(hop_length) or hop_length <= 0:
            raise SpeakerInfoError(
                f"hop_length must be a positive integer: {config_path}"
            )

        return (
            {"name": style_name, "id": style_id},
            style_id,
            ModelPath(
                model_path=model_paths[0].resolve(),
                config_path=config_path.resolve(),
                hop_length=hop_length,
            ),
        )

    # 1話者を検証し、モデルの対応表へ登録する。
    def _load_speaker(
        self, speaker_path: Path, speaker_uuids: set[str]
    ) -> dict[str, object]:
        metas_path, metadata = self._read_metadata(speaker_path)
        speaker_uuid = metadata.get("speakerUuid")
        speaker_name = metadata.get("speakerName")
        metadata_styles = metadata.get("styles")
        if not isinstance(speaker_uuid, str) or not speaker_uuid.strip():
            raise SpeakerInfoError(f"speakerUuid is missing or invalid: {metas_path}")
        if not isinstance(speaker_name, str) or not speaker_name.strip():
            raise SpeakerInfoError(f"speakerName is missing or invalid: {metas_path}")
        if not isinstance(metadata_styles, list) or not metadata_styles:
            raise SpeakerInfoError(f"styles must be a non-empty list: {metas_path}")
        if speaker_uuid in speaker_uuids:
            raise SpeakerInfoError(f"Duplicate speakerUuid: {speaker_uuid}")
        speaker_uuids.add(speaker_uuid)

        styles: list[dict[str, object]] = []
        speaker_style_ids: set[int] = set()
        for raw_style in metadata_styles:
            style, style_id, model_path = self._load_style(
                speaker_path,
                metas_path,
                speaker_uuid,
                raw_style,
                speaker_style_ids,
            )
            styles.append(style)
            self.model_map[(speaker_uuid, style_id)] = model_path
            self.style_id_speaker_uuids.setdefault(style_id, []).append(speaker_uuid)

        version = metadata.get("version", "0.0.1")
        return {
            "name": speaker_name,
            "speaker_uuid": speaker_uuid,
            "styles": styles,
            "version": version if isinstance(version, str) else str(version),
        }

    # 公開順を決め、重複しない従来形式のスタイルIDを対応表へ登録する。
    def _finalize_indexes(self) -> None:
        self.speaker_infos = sorted(
            self.speaker_infos,
            key=lambda speaker: (
                min(style["id"] for style in speaker["styles"]),
                speaker["speaker_uuid"],
            ),
        )
        for style_id, speaker_uuids in self.style_id_speaker_uuids.items():
            speaker_uuids.sort()
            if len(speaker_uuids) == 1:
                self.id_model_map[style_id] = self.model_map[
                    (speaker_uuids[0], style_id)
                ]

    def get_metas_dict(self) -> list[dict]:
        return self.speaker_infos

    def resolve_model_path(
        self,
        style_id: int,
        speaker_uuid: str | None = None,
    ) -> tuple[str, ModelPath]:
        """
        UUID指定時は完全一致、未指定時は全話者で一意なスタイルIDだけを解決する。

        Parameters
        ----------
        style_id : int
            スタイルID
        speaker_uuid : str | None
            話者UUID

        Returns
        -------
        speaker_uuid : str
            解決した話者UUID
        model_path : ModelPath
            モデルと設定ファイルのパスと音響フレーム幅

        Raises
        ------
        StyleNotFoundError
            スタイルが導入されていない場合やspeaker_uuidが不正な値の場合
        AmbiguousStyleError
            speaker_uuidを省略し、同じスタイルIDが複数の話者にある場合
        """
        if speaker_uuid is not None:
            if not isinstance(speaker_uuid, str) or not speaker_uuid.strip():
                raise StyleNotFoundError(
                    f"MYCOEIROINK speakerUuid is invalid: {speaker_uuid!r}"
                )
            model_key = (speaker_uuid, style_id)
            try:
                return speaker_uuid, self.model_map[model_key]
            except KeyError as error:
                raise StyleNotFoundError(
                    f"MYCOEIROINK style is not installed for speakerUuid "
                    f"{speaker_uuid}: {style_id}"
                ) from error

        speaker_uuids = self.style_id_speaker_uuids.get(style_id, [])
        if not speaker_uuids:
            raise StyleNotFoundError(f"MYCOEIROINK style is not installed: {style_id}")
        if len(speaker_uuids) > 1:
            installed_speakers = ", ".join(speaker_uuids)
            raise AmbiguousStyleError(
                f"MYCOEIROINK style {style_id} is ambiguous across speakerUuid "
                f"values ({installed_speakers}); specify speaker_uuid"
            )

        resolved_speaker_uuid = speaker_uuids[0]
        return resolved_speaker_uuid, self.model_map[(resolved_speaker_uuid, style_id)]

    # 話者UUIDとスタイル、または一意な従来形式IDからモデルを解決する。
    def get_model_path(
        self,
        style_id: int,
        speaker_uuid: str | None = None,
    ) -> ModelPath:
        return self.resolve_model_path(
            style_id=style_id,
            speaker_uuid=speaker_uuid,
        )[1]

    # 指定モデルの音響フレーム幅を起動時に検証済みの設定から返す。
    def get_hop_length(
        self,
        style_id: int,
        speaker_uuid: str | None = None,
    ) -> int:
        return self.get_model_path(
            style_id=style_id,
            speaker_uuid=speaker_uuid,
        ).hop_length


# 文末を表すプロソディ記号
_SENTENCE_END_TOKENS = frozenset(("$", "?"))


# ESPnetのMYCOEIROINKモデルとそのモデル固有のトークン変換器を保持するクラス
class EspnetModel:
    def __init__(
        self,
        config_path: Path,
        model_path: Path,
        speed_scale: float = 1.0,
        use_gpu: bool | None = None,
        device: str | DeviceBackend | DeviceSelection | None = None,
        device_index: int = 0,
        opencl_platform_index: int = 0,
        generator_only: bool = True,
        chunked_decoding: bool = False,
    ) -> None:
        self.device_selection = _resolve_inference_device(
            device=device,
            use_gpu=use_gpu,
            device_index=device_index,
            opencl_platform_index=opencl_platform_index,
        )
        TokenIDConverter = _load_token_id_converter()
        # 旧API互換のため引数名はspeed_scaleだが、実際にはAudioManagerが逆数化したVITSの音素継続長倍率であるalphaを受け取る。
        self._speed_control_alpha = speed_scale
        runtime_device = str(self.device_selection.runtime_device)
        if generator_only:
            self.tts_model = load_generator_only_text_to_speech(
                config_path=config_path,
                model_path=model_path,
                device=runtime_device,
                noise_scale=_VITS_NOISE_SCALE,
                noise_scale_dur=_VITS_NOISE_SCALE,
            )
        else:
            Text2Speech = _load_text_to_speech()
            self.tts_model = Text2Speech(
                config_path,
                model_path,
                # ESPnetはtypeguardでdeviceをstrに限定するため、検証済みTorchデバイスの標準名を渡す。
                device=runtime_device,
                seed=0,
                # リクエスト固有の値はdecode_confで渡す。
                speed_control_alpha=1.0,
                noise_scale=_VITS_NOISE_SCALE,
                noise_scale_dur=_VITS_NOISE_SCALE,
            )
        optimize_espnet_for_inference(self.tts_model)
        # 実験的な分割実行は、読み込み時にdecoderを置き換えて有効にする。
        self._vits_decoder: VitsDecoder | None = (
            install_vits_decoder(self.tts_model, chunked=True)
            if chunked_decoding
            else None
        )
        # alpha非対応モデルへ推論引数を渡さないよう、モデル読み込み時に対応状況を確認する。
        self._supports_speed_control = "alpha" in self.tts_model.decode_conf
        if not self._supports_speed_control and speed_scale != 1.0:
            raise ValueError("the loaded ESPnet model does not support speed control")

        token_list = getattr(self.tts_model.train_args, "token_list", None)
        if not isinstance(token_list, list):
            raise TypeError("the loaded ESPnet config does not contain token_list")
        self.token_id_converter = TokenIDConverter(
            token_list=token_list,
            unk_symbol="<unk>",
        )
        self._sentence_end_ids = frozenset(
            index
            for index, token in enumerate(token_list)
            if token in _SENTENCE_END_TOKENS
        )

    # メモリ判定時点のモデルの常駐テンソル量の概算値を返す。
    @property
    def resident_bytes(self) -> int:
        model = self.tts_model.model
        tensors = [*model.parameters(), *model.buffers()]
        # 旧ESPnetの相対位置埋め込みはバッファとして登録されていないため、OpenCLの使用量へ明示的に加える。
        tensors.extend(
            position
            for module in model.modules()
            if isinstance(position := getattr(module, "pe", None), torch.Tensor)
        )
        seen: set[int] = set()
        resident_bytes = 0
        for tensor in tensors:
            if id(tensor) in seen:
                continue
            seen.add(id(tensor))
            resident_bytes += tensor.numel() * tensor.element_size()
        return resident_bytes

    # 重みを再読み込みせず、次回推論の音素継続長倍率を変更する。
    # 倍率は話速の逆数
    def set_speed_control_alpha(self, speed_control_alpha: float) -> None:
        if not math.isfinite(speed_control_alpha) or speed_control_alpha <= 0:
            raise ValueError("speed_control_alpha must be a positive finite number")
        if not self._supports_speed_control and speed_control_alpha != 1.0:
            raise ValueError("the loaded ESPnet model does not support speed control")
        self._speed_control_alpha = speed_control_alpha

    # 文末記号で終わる入力の推論で、文末の無音をdecoderに通さない範囲を返す。
    #
    # VITS以外のモデルや文末記号で終わらない入力では、何もしない範囲を返す。
    def skipping_trailing_silence(
        self, text: str | torch.Tensor | np.ndarray
    ) -> AbstractContextManager[None]:
        if isinstance(text, str):
            text, _ = self.encode_text_with_tokens(text)
        if len(text) == 0 or int(text[-1]) not in self._sentence_end_ids:
            return nullcontext()
        if self._vits_decoder is None:
            self._vits_decoder = install_vits_decoder(self.tts_model)
        if self._vits_decoder is None:
            return nullcontext()
        return self._vits_decoder.skipping_trailing_silence()

    @staticmethod
    def text2tokens(text: str) -> list[str]:
        pyopenjtalk_g2p_prosody = _load_g2p_prosody()
        return pyopenjtalk_g2p_prosody(text)

    def tokens2ids(self, tokens: Iterable[str]) -> np.ndarray:
        return np.array(self.token_id_converter.tokens2ids(tokens), dtype=np.int64)

    # モデル既定の正規化・G2Pを一度だけ行い、同じID列から補正用の音素列も取得する。
    def encode_text_with_tokens(self, text: str) -> tuple[np.ndarray, list[str]]:
        ids = self.tts_model.preprocess_fn("<dummy>", {"text": text})["text"]
        return ids, self.token_id_converter.ids2tokens(ids)

    # 公開APIから受け取ったトークン列を一度だけIDへ変換する。
    def _prepare_text(
        self,
        text: str | list[str] | torch.Tensor | np.ndarray,
    ) -> str | torch.Tensor | np.ndarray:
        if isinstance(text, list):
            return self.tokens2ids(text)
        return text

    # 引数で指定された乱数シードを使ってESPnet推論を実行する。
    def _run_inference(
        self,
        text: str | torch.Tensor | np.ndarray,
        seed: int,
    ) -> dict:
        np.random.seed(seed)
        torch.manual_seed(seed)
        backend = self.device_selection.backend
        grad_mode: AbstractContextManager[object] = torch.inference_mode()
        dispatch_mode: AbstractContextManager[object] = nullcontext()
        if backend is DeviceBackend.OPENCL:
            dispatch_mode = OpenCLVitsMode()
        elif backend is DeviceBackend.DIRECTML:
            # DirectMLバックエンドはinference_mode内で既存テンソルのviewを作れないため、no_gradで推論する。
            grad_mode = torch.no_grad()
            dispatch_mode = DirectMLVitsMode()
        with grad_mode, dispatch_mode:
            if not self._supports_speed_control:
                return self.tts_model(text)
            return self.tts_model(
                text,
                decode_conf={"alpha": self._speed_control_alpha},
            )

    # 継続長をリストへ変換せず、波形だけを取り出す。
    @staticmethod
    def _waveform(output: dict) -> np.ndarray:
        return output["wav"].detach().view(-1).cpu().numpy()

    def make_voice(
        self, text: str | list[str] | torch.Tensor | np.ndarray, seed: int = 0
    ) -> np.ndarray:
        # synthesisとpredictでは音素継続長を返さないため、テンソルからリストへの変換を省く。
        output = self._run_inference(self._prepare_text(text), seed=seed)
        return self._waveform(output)

    def make_voice_with_duration(
        self,
        text: str | list[str] | torch.Tensor | np.ndarray,
        seed: int = 0,
    ) -> PredictionResult:
        output = self._run_inference(self._prepare_text(text), seed=seed)
        wav = self._waveform(output)
        duration = output.get("duration")
        if duration is None:
            raise SynthesisError("ESPnet did not return token durations")
        duration_frames = [
            int(value) for value in duration.view(-1).detach().cpu().tolist()
        ]
        if any(value < 0 for value in duration_frames):
            raise SynthesisError("ESPnet returned a negative token duration")
        return PredictionResult(wav=wav, duration_frames=duration_frames)


# 推論デバイスに合う音声補正の実装を読み込む。
def _create_voice_smoother(selection: DeviceSelection) -> Callable[..., np.ndarray]:
    try:
        if selection.backend in (DeviceBackend.CUDA, DeviceBackend.OPENCL):
            from .voice_smoothing_gpu import GpuVoiceSmoother

            return GpuVoiceSmoother(selection)
        from .voice_smoothing import smooth_voice

        return smooth_voice
    except ModuleNotFoundError as error:
        if error.name not in ("cupy", "parselmouth", "pyopencl", "scipy"):
            raise
        raise RuntimeError(
            "voice smoothing dependency is missing from the selected backend extra"
        ) from error


class AudioManager:
    """
    モデルの保持と推論を同じロックで管理し、生成した波形の後処理も行うクラス

    Parameters
    ----------
    fs : int
        モデルが出力する波形のサンプリングレート
    use_gpu : bool | None
        旧API互換の指定で、Trueはcuda、Falseはcpuと同じ意味になる。deviceと矛盾する場合はValueErrorを送出する。
    device : str | DeviceBackend | DeviceSelection | None
        推論に使うバックエンドで、Noneの場合はCPUを使う。
        解決済みのDeviceSelectionを渡す場合はuse_gpuとデバイス番号を指定できない。
    device_index : int
        バックエンド内のデバイス番号
    opencl_platform_index : int
        OpenCLのプラットフォーム番号
    speaker_info_dir : str | Path
        MYCOEIROINKの話者フォルダを置いたディレクトリ
    cpu_num_threads : int | None
        TorchとNumbaに設定するCPUスレッド数で、Noneまたは0の場合は変更しない。
    resampler : str
        出力のリサンプリングに使う実装で、"resampy"か"soxr-vhq"を指定する。
    max_loaded_models : int | None
        同時に保持するモデル数の上限で、Noneの場合は上限を設けずprepare_modelsで全モデルを事前ロードする。
    generator_only : bool
        VITSの推論用generatorの重みだけを読み込むか
        Falseの場合はESPnetのText2Speechでモデル全体を読み込む。
    voice_smoothing : bool
        synthesisで音声補正を行うか
    preload_models : bool
        初期化時にprepare_modelsを呼ぶか
        Falseにすると起動時の容量確認と事前ロードを遅らせられるので、組み込み先の初期化後、リクエストの受付前にprepare_modelsを呼ぶ。
    dangerous_skip_check : bool
        容量不足を警告だけにし、容量不足による拒否と自動解放を省略するか
        保持数上限と実際の読み込みエラーは無効化しない。
    skip_trailing_silence : bool
        synthesisで文末の無音をdecoderに通さず、無音で埋めるか
    chunked_decoding : bool
        約9秒を超える推論で、decoderを重なり付きで分割して実行するか
    chunked_world_analysis : bool
        synthesisのピッチと抑揚の変更で、WORLDのCheapTrickとD4Cをフレーム区間に分けて並列実行するか
    """

    def __init__(
        self,
        fs: int = 44100,
        use_gpu: bool | None = None,
        device: str | DeviceBackend | DeviceSelection | None = None,
        device_index: int = 0,
        opencl_platform_index: int = 0,
        speaker_info_dir: str | Path = Path("speaker_info"),
        cpu_num_threads: int | None = None,
        resampler: str = "resampy",
        max_loaded_models: int | None = 1,
        generator_only: bool = True,
        voice_smoothing: bool = False,
        preload_models: bool = True,
        dangerous_skip_check: bool = False,
        skip_trailing_silence: bool = False,
        chunked_decoding: bool = False,
        chunked_world_analysis: bool = False,
    ) -> None:
        if not _is_strict_int(fs) or fs <= 0:
            raise ValueError("fs must be a positive integer")
        if max_loaded_models is not None and (
            not _is_strict_int(max_loaded_models) or max_loaded_models <= 0
        ):
            raise ValueError("max_loaded_models must be a positive integer or None")
        if not isinstance(generator_only, bool):
            raise TypeError("generator_only must be a boolean")
        if not isinstance(voice_smoothing, bool):
            raise TypeError("voice_smoothing must be a boolean")
        if not isinstance(dangerous_skip_check, bool):
            raise TypeError("dangerous_skip_check must be a boolean")
        if not isinstance(skip_trailing_silence, bool):
            raise TypeError("skip_trailing_silence must be a boolean")
        if not isinstance(chunked_decoding, bool):
            raise TypeError("chunked_decoding must be a boolean")
        if not isinstance(chunked_world_analysis, bool):
            raise TypeError("chunked_world_analysis must be a boolean")
        if cpu_num_threads is not None:
            if not _is_strict_int(cpu_num_threads) or cpu_num_threads < 0:
                raise ValueError("cpu_num_threads must be zero or a positive integer")
            if cpu_num_threads > 0:
                # VITSのアライメント処理はNumba、モデル推論はTorchを使うため、両方に同じCPUスレッド上限を適用する。
                _configure_cpu_threads(cpu_num_threads)

        self.fs = fs
        self.resampler = ensure_resampler_available(resampler)
        self.device_selection = _resolve_inference_device(
            device=device,
            use_gpu=use_gpu,
            device_index=device_index,
            opencl_platform_index=opencl_platform_index,
        )
        self._voice_smoother = (
            _create_voice_smoother(self.device_selection) if voice_smoothing else None
        )
        self.meta_manager = MetaManager(speaker_info_dir=speaker_info_dir)
        # 起動時は最大モデルの必要量を確認する。起動後の切替では対象モデルの実サイズを使う。
        self._startup_memory_reference_path = max(
            (paths.model_path for paths in self.meta_manager.model_map.values()),
            key=lambda path: path.stat().st_size,
            default=None,
        )
        self._loaded_models: dict[ModelKey, EspnetModel] = {}
        self._max_loaded_models = max_loaded_models
        self._generator_only = generator_only
        self._dangerous_skip_check = dangerous_skip_check
        self._skip_trailing_silence = skip_trailing_silence
        self._chunked_decoding = chunked_decoding
        self._chunked_world_analysis = chunked_world_analysis
        self._current_model_key: ModelKey | None = None
        self.current_speaker_model: EspnetModel | None = None
        self._synthesis_lock = threading.RLock()
        if preload_models:
            self.prepare_models()

    # 実際に解決されたバックエンド名を返す。
    @property
    def device(self) -> str:
        return self.device_selection.backend.value

    # 旧APIとの互換性のため推論バックエンドがCPU以外であるかを返す。
    @property
    def use_gpu(self) -> bool:
        return self.device_selection.backend is not DeviceBackend.CPU

    def get_hop_length(
        self,
        style_id: int,
        speaker_uuid: str | None = None,
    ) -> int:
        return self.meta_manager.get_hop_length(
            style_id=style_id,
            speaker_uuid=speaker_uuid,
        )

    # ロード済みモデルキーから現在の話者UUIDを取得する。
    def _active_speaker_uuid(self) -> str:
        if self._current_model_key is None:
            raise RuntimeError("no MYCOEIROINK model is loaded")
        return self._current_model_key[0]

    @staticmethod
    def _validate_speed_scale(speed_scale: float) -> None:
        if (
            isinstance(speed_scale, bool)
            or not isinstance(speed_scale, (int, float))
            or not math.isfinite(speed_scale)
            or speed_scale <= 0
        ):
            raise InvalidSynthesisParameterError(
                "speed_scale must be a positive finite number"
            )

    @staticmethod
    def _validate_finite_scale(
        name: str,
        value: float,
        minimum: float | None = None,
    ) -> None:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or (minimum is not None and value < minimum)
        ):
            suffix = (
                "finite number"
                if minimum is None
                else f"finite number greater than or equal to {minimum}"
            )
            raise InvalidSynthesisParameterError(f"{name} must be a {suffix}")

    # 読み込み済みモデルを再利用し、LRUの使用順を更新する。
    def _load_model(
        self,
        style_id: int,
        speed_scale: float,
        speaker_uuid: str | None = None,
        force_reload: bool = False,
    ) -> EspnetModel:
        resolved_speaker_uuid, model_paths = self.meta_manager.resolve_model_path(
            style_id=style_id,
            speaker_uuid=speaker_uuid,
        )
        model_key = (resolved_speaker_uuid, style_id)
        if not force_reload and model_key in self._loaded_models:
            model = self._loaded_models.pop(model_key)
            self._loaded_models[model_key] = model
            model.set_speed_control_alpha(1 / speed_scale)
            self.current_speaker_model = model
            self._current_model_key = model_key
            return model

        if force_reload:
            self._discard_model(model_key)

        self._make_room_for_model(model_paths.model_path, style_id)

        try:
            model = EspnetModel(
                model_path=model_paths.model_path,
                config_path=model_paths.config_path,
                speed_scale=1 / speed_scale,
                device=self.device_selection,
                generator_only=self._generator_only,
                chunked_decoding=self._chunked_decoding,
            )
        except Exception as error:
            raise ModelLoadError(
                f"Failed to load MYCOEIROINK style {style_id} for speakerUuid "
                f"{resolved_speaker_uuid} from {model_paths.model_path}"
            ) from error

        self._loaded_models[model_key] = model
        self.current_speaker_model = model
        self._current_model_key = model_key
        return model

    def _memory_error_for(
        self, model_path: Path, *, after_eviction: bool = False
    ) -> str | None:
        resident_bytes = sum(
            model.resident_bytes for model in self._loaded_models.values()
        )
        return model_load_memory_error(
            model_path=model_path,
            selection=self.device_selection,
            generator_only=self._generator_only,
            resident_device_bytes=resident_bytes,
            reclaimable_bytes=resident_bytes if after_eviction else 0,
        )

    # 保持数と空きメモリの条件を満たすまで、最後に使ってから最も時間が経ったモデルを解放する。
    def _make_room_for_model(self, model_path: Path, style_id: int) -> None:
        # 全候補を解放しても不足すると見込まれる場合は、使用可能なモデルを残して拒否する。
        if self._loaded_models and not self._dangerous_skip_check:
            memory_error = self._memory_error_for(model_path, after_eviction=True)
            if memory_error is not None:
                raise ModelLoadError(
                    f"Refusing to load MYCOEIROINK style {style_id}: {memory_error}"
                )

        while (
            self._max_loaded_models is not None
            and len(self._loaded_models) >= self._max_loaded_models
        ):
            self._discard_model(next(iter(self._loaded_models)))

        memory_error = self._memory_error_for(model_path)
        if memory_error is not None and self._dangerous_skip_check:
            _LOGGER.warning(
                "Insufficient memory for MYCOEIROINK style %s (%s); "
                "continuing without memory-based eviction because "
                "dangerous_skip_check=True",
                style_id,
                memory_error,
            )
            return
        while memory_error is not None and self._loaded_models:
            evicted_key = next(iter(self._loaded_models))
            _LOGGER.warning(
                "Insufficient memory for another MYCOEIROINK model (%s); "
                "evicting least recently used model %s",
                memory_error,
                evicted_key,
            )
            self._discard_model(evicted_key)
            memory_error = self._memory_error_for(model_path)
        if memory_error is not None:
            raise ModelLoadError(
                f"Refusing to load MYCOEIROINK style {style_id}: {memory_error}"
            )

    # 指定モデルへの参照を外し、再読み込みの前に古い重みを解放する。
    def _discard_model(self, model_key: ModelKey) -> None:
        model = self._loaded_models.pop(model_key, None)
        if self._current_model_key == model_key:
            self.current_speaker_model = None
            self._current_model_key = None
        if model is not None:
            del model
            self._collect_released_model_memory()

    # 解放したモデルの循環参照とOpenCLのアロケーターキャッシュを回収する。
    def _collect_released_model_memory(self) -> None:
        gc.collect()
        if self.device_selection.backend is DeviceBackend.OPENCL:
            # OpenCLには再利用可能な予約メモリ量を取得する共通APIがないため、追い出した重みをキャッシュへ残さず容量判定と実使用量を一致させる。
            opencl_module = getattr(torch, "ocl", None)
            if opencl_module is None:
                raise RuntimeError(
                    "OpenCL backend is active but torch.ocl is unavailable"
                )
            opencl_module.empty_cache()

    # 全モデルへの参照を外し、確保済みの重みを回収する。
    def _discard_all_models(self) -> None:
        had_models = bool(self._loaded_models)
        self._loaded_models.clear()
        self.current_speaker_model = None
        self._current_model_key = None
        # 大きなTorchモジュールは循環参照を含み得るため、次の重みを確保する前に回収する。
        if had_models:
            self._collect_released_model_memory()

    # 起動時の空きメモリを確認し、保持数が無制限の場合だけ全モデルを事前ロードする。
    def prepare_models(self) -> None:
        with self._synthesis_lock:
            if self._startup_memory_reference_path is not None:
                memory_error = self._memory_error_for(
                    self._startup_memory_reference_path, after_eviction=True
                )
                if memory_error is not None:
                    if not self._dangerous_skip_check:
                        raise ModelLoadError(
                            f"Insufficient memory to load the largest installed MYCOEIROINK model: {memory_error}"
                        )
                    _LOGGER.warning(
                        "Insufficient memory to load the largest installed "
                        "MYCOEIROINK model (%s); continuing startup because "
                        "dangerous_skip_check=True",
                        memory_error,
                    )
            if self._max_loaded_models is None:
                self.initialize_all_speakers()

    # 全モデル保持モードへ切り替え、導入済みモデルを順番に事前ロードする。
    #
    # メモリが不足すると古いモデルから解放されるため、全モデルを保持できない場合がある。途中で失敗した場合は、読み込み済みモデルを破棄して以前の保持上限へ戻す。
    def initialize_all_speakers(self) -> None:
        with self._synthesis_lock:
            previous_limit = self._max_loaded_models
            self._max_loaded_models = None
            try:
                for speaker_uuid, style_id in sorted(self.meta_manager.model_map):
                    self._load_model(
                        style_id=style_id,
                        speed_scale=1.0,
                        speaker_uuid=speaker_uuid,
                    )
            except Exception:
                self._discard_all_models()
                self._max_loaded_models = previous_limit
                raise
            total_models = len(self.meta_manager.model_map)
            if len(self._loaded_models) < total_models:
                _LOGGER.warning(
                    "Only %s of %s MYCOEIROINK models remain loaded because of "
                    "limited memory; other models will be loaded on demand",
                    len(self._loaded_models),
                    total_models,
                )

    # 指定されたモデルを読み込み、必要に応じて既存モデルを強制的に再初期化する。
    def initialize_speaker(
        self,
        style_id: int,
        speed_scale: float = 1.0,
        skip_reinit: bool = True,
        speaker_uuid: str | None = None,
    ) -> None:
        self._validate_speed_scale(speed_scale)
        with self._synthesis_lock:
            self._load_model(
                style_id=style_id,
                speed_scale=speed_scale,
                speaker_uuid=speaker_uuid,
                force_reload=not skip_reinit,
            )

    def is_speaker_initialized(
        self,
        style_id: int,
        speaker_uuid: str | None = None,
    ) -> bool:
        with self._synthesis_lock:
            try:
                resolved_speaker_uuid, _ = self.meta_manager.resolve_model_path(
                    style_id=style_id,
                    speaker_uuid=speaker_uuid,
                )
            except StyleNotFoundError:
                return False
            return (resolved_speaker_uuid, style_id) in self._loaded_models

    # 音声補正が有効で、合成時に継続長と追加解析が必要かを返す。
    @property
    def voice_smoothing(self) -> bool:
        return self._voice_smoother is not None

    # synthesisで文末の無音をdecoderに通さないかを返す。
    @property
    def skip_trailing_silence(self) -> bool:
        return self._skip_trailing_silence

    # synthesisでWORLDのCheapTrickとD4Cをフレーム区間に分けて並列実行するかを返す。
    @property
    def chunked_world_analysis(self) -> bool:
        return self._chunked_world_analysis

    # 未加工のpredictとは分け、ネイティブAPIとVOICEVOX互換APIに同じ音声補正を適用する。
    def smooth_voice(
        self,
        wave: np.ndarray,
        tokens: Sequence[str],
        duration_frames: Sequence[int],
        *,
        hop_length: int,
    ) -> np.ndarray:
        if self._voice_smoother is None:
            return wave
        smoothing_lock = (
            self._synthesis_lock
            if self.device_selection.backend
            in (DeviceBackend.CUDA, DeviceBackend.OPENCL)
            else nullcontext()
        )
        with smoothing_lock:
            try:
                return self._voice_smoother(
                    wave,
                    tokens,
                    duration_frames,
                    sampling_rate=self.fs,
                    hop_length=hop_length,
                )
            except Exception as error:
                raise SynthesisError(
                    "Failed to smooth the synthesized voice"
                ) from error

    def synthesis(
        self,
        text: str | list[str],
        style_id: int,
        speed_scale: float = 1.0,
        volume_scale: float = 1.0,
        pitch_scale: float = 0,
        intonation_scale: float = 1.0,
        pre_phoneme_length: float = 0,
        post_phoneme_length: float = 0,
        output_sampling_rate: int = 44100,
        speaker_uuid: str | None = None,
        pause_length: float | None = None,
        pause_length_scale: float = 1.0,
    ) -> np.ndarray:
        """
        推論後に任意の音声補正、休止置換、トリム、音量、F0、前後無音、リサンプリングを適用する。

        Parameters
        ----------
        text : str | list[str]
            読み上げる文、またはESPnetのプロソディ記号列
        style_id : int
            スタイルID
        speed_scale : float
            話速の倍率
        volume_scale : float
            音量の倍率
        pitch_scale : float
            音高の変化量で、F0を2のpitch_scale乗倍にする。
        intonation_scale : float
            有声音のF0の平均からのずれに掛ける抑揚の倍率
        pre_phoneme_length : float
            音声の前に付ける無音の秒数
        post_phoneme_length : float
            音声の後に付ける無音の秒数
        output_sampling_rate : int
            出力する波形のサンプリングレート
        speaker_uuid : str | None
            話者UUIDで、Noneの場合は全話者で一意なスタイルIDとして解決する。
        pause_length : float | None
            句読点由来の休止の秒数で、pause_length_scaleを掛けてspeed_scaleで割った長さに置き換える。
            Noneの場合はモデルが推論した長さを使う。
        pause_length_scale : float
            句読点由来の休止の長さに掛ける倍率

        Returns
        -------
        np.ndarray
            後処理を適用し、output_sampling_rateに変換した波形
        """
        self._validate_speed_scale(speed_scale)
        self._validate_finite_scale("volume_scale", volume_scale, minimum=0)
        self._validate_finite_scale("pitch_scale", pitch_scale)
        self._validate_finite_scale("intonation_scale", intonation_scale, minimum=0)
        self._validate_finite_scale("pre_phoneme_length", pre_phoneme_length, minimum=0)
        self._validate_finite_scale(
            "post_phoneme_length", post_phoneme_length, minimum=0
        )
        if pause_length is not None:
            self._validate_finite_scale("pause_length", pause_length, minimum=0)
        self._validate_finite_scale("pause_length_scale", pause_length_scale, minimum=0)
        if not _is_strict_int(output_sampling_rate) or output_sampling_rate <= 0:
            raise InvalidSynthesisParameterError(
                "output_sampling_rate must be a positive integer"
            )

        pause_control_requested = pause_length is not None or pause_length_scale != 1
        duration_frames: list[int] | None = None
        tokens: str | list[str]
        model_input: str | np.ndarray
        with self._synthesis_lock:
            model = self._load_model(
                style_id=style_id,
                speed_scale=speed_scale,
                speaker_uuid=speaker_uuid,
            )
            active_speaker_uuid = self._active_speaker_uuid()
            try:
                if isinstance(text, str) and (
                    self.voice_smoothing
                    or pause_control_requested
                    or self._skip_trailing_silence
                ):
                    model_input, tokens = model.encode_text_with_tokens(text)
                else:
                    tokens = text
                    model_input = (
                        tokens if isinstance(tokens, str) else model.tokens2ids(tokens)
                    )
                # 音声補正と休止長の変更が不要なら継続長をCPUへ転送しない。
                duration_required = self.voice_smoothing or (
                    pause_control_requested
                    and isinstance(tokens, list)
                    and "_" in tokens
                )
                # 合成結果は後ろの無音をトリムするため、文末の無音をdecoderに通さなくてよい。
                trailing_silence = (
                    model.skipping_trailing_silence(model_input)
                    if self._skip_trailing_silence
                    else nullcontext()
                )
                with trailing_silence:
                    if not duration_required:
                        wav = model.make_voice(model_input)
                    else:
                        prediction = model.make_voice_with_duration(model_input)
                        wav = prediction.wav
                        duration_frames = prediction.duration_frames
            except Exception as error:
                raise SynthesisError(
                    f"Failed to synthesize MYCOEIROINK style {style_id} for "
                    f"speakerUuid {active_speaker_uuid}"
                ) from error
            # 後処理中にモデルが切り替わっても古いモデルが残らないよう、推論直後に参照を外す。
            del model

        try:
            if self.voice_smoothing:
                # 音声補正が有効な場合は、推論時に必ず継続長を取得している。
                wav = self.smooth_voice(
                    wav,
                    tokens,
                    cast(list[int], duration_frames),
                    hop_length=self.get_hop_length(
                        style_id=style_id, speaker_uuid=active_speaker_uuid
                    ),
                )
            if duration_frames is not None and pause_control_requested:
                wav = _replace_internal_pauses(
                    wav,
                    tokens,
                    duration_frames,
                    self.fs,
                    speed_scale,
                    pause_length,
                    pause_length_scale,
                )
            wav = self.trim(wav)
            if volume_scale != 1:
                wav = self.volume(wav, volume_scale)
            if pitch_scale != 0 or intonation_scale != 1:
                wav = self.pitch_intonation(
                    wav,
                    self.fs,
                    pitch_scale,
                    intonation_scale,
                    chunked_world_analysis=self._chunked_world_analysis,
                )
            if pre_phoneme_length != 0 or post_phoneme_length != 0:
                wav = self.sil(wav, self.fs, pre_phoneme_length, post_phoneme_length)
            if output_sampling_rate != self.fs:
                wav = self.resample_output(wav, self.fs, output_sampling_rate)
        except InvalidSynthesisParameterError:
            raise
        except Exception as error:
            raise SynthesisError(
                f"Failed to post-process MYCOEIROINK style {style_id} for "
                f"speakerUuid {active_speaker_uuid}"
            ) from error

        return wav

    def predict_with_duration(
        self,
        text: str | list[str],
        style_id: int,
        speed_scale: float = 1.0,
        speaker_uuid: str | None = None,
        *,
        skip_trailing_silence: bool = False,
    ) -> PredictionResult:
        """
        未トリムのモデル波形とトークンごとのフレーム長を返す。

        推論はCore内で実行し、ESPnetの乱数状態とモデルキャッシュを通常の合成と同じロックで保護する。

        Parameters
        ----------
        text : str | list[str]
            読み上げる文、またはESPnetのプロソディ記号列
        style_id : int
            スタイルID
        speed_scale : float
            話速の倍率
        speaker_uuid : str | None
            話者UUIDで、Noneの場合は全話者で一意なスタイルIDとして解決する。
        skip_trailing_silence : bool
            文末の無音をdecoderに通さず、無音で埋めるか
            波形の後ろの無音をトリムする呼び出し元だけが指定する。

        Returns
        -------
        PredictionResult
            モデルが出力した波形とトークンごとの音響フレーム数
        """
        self._validate_speed_scale(speed_scale)
        with self._synthesis_lock:
            model = self._load_model(
                style_id=style_id,
                speed_scale=speed_scale,
                speaker_uuid=speaker_uuid,
            )
            active_speaker_uuid = self._active_speaker_uuid()
            try:
                model_input = text if isinstance(text, str) else model.tokens2ids(text)
                trailing_silence = (
                    model.skipping_trailing_silence(model_input)
                    if skip_trailing_silence
                    else nullcontext()
                )
                with trailing_silence:
                    return model.make_voice_with_duration(model_input)
            except SynthesisError:
                raise
            except Exception as error:
                raise SynthesisError(
                    f"Failed to predict MYCOEIROINK style {style_id} for "
                    f"speakerUuid {active_speaker_uuid}"
                ) from error

    def predict(
        self,
        text: str | list[str],
        style_id: int,
        speed_scale: float = 1.0,
        speaker_uuid: str | None = None,
        *,
        skip_trailing_silence: bool = False,
    ) -> np.ndarray:
        """
        COEIROINK v2のpredict APIに対応し、後処理前の未トリムなモデル波形を返す。

        Parameters
        ----------
        text : str | list[str]
            読み上げる文、またはESPnetのプロソディ記号列
        style_id : int
            スタイルID
        speed_scale : float
            話速の倍率
        speaker_uuid : str | None
            話者UUIDで、Noneの場合は全話者で一意なスタイルIDとして解決する。
        skip_trailing_silence : bool
            文末の無音をdecoderに通さず、無音で埋めるか
            波形の後ろの無音をトリムする呼び出し元だけが指定する。

        Returns
        -------
        np.ndarray
            後処理前の未トリムなモデル波形
        """
        self._validate_speed_scale(speed_scale)
        with self._synthesis_lock:
            model = self._load_model(
                style_id=style_id,
                speed_scale=speed_scale,
                speaker_uuid=speaker_uuid,
            )
            active_speaker_uuid = self._active_speaker_uuid()
            try:
                model_input = text if isinstance(text, str) else model.tokens2ids(text)
                trailing_silence = (
                    model.skipping_trailing_silence(model_input)
                    if skip_trailing_silence
                    else nullcontext()
                )
                with trailing_silence:
                    return model.make_voice(model_input)
            except Exception as error:
                raise SynthesisError(
                    f"Failed to predict MYCOEIROINK style {style_id} for "
                    f"speakerUuid {active_speaker_uuid}"
                ) from error

    @staticmethod
    def trim(wav: np.ndarray) -> np.ndarray:
        return trim_silence(wav, top_db=30)

    @staticmethod
    def volume(wav: np.ndarray, volume_scale: float) -> np.ndarray:
        return wav * volume_scale

    @staticmethod
    def pitch_intonation(
        wav: np.ndarray,
        fs: int,
        pitch_scale: float,
        intonation_scale: float,
        *,
        chunked_world_analysis: bool = False,
    ) -> np.ndarray:
        f0, sp, ap = AudioManager.get_world(
            wav.astype(np.float64), fs, chunked_world_analysis=chunked_world_analysis
        )
        if pitch_scale != 0:
            f0 *= 2**pitch_scale
        if intonation_scale != 1:
            # WORLDは無声音をF0=0で表すため、有声音の平均や抑揚倍率の計算には含めない。
            voiced = f0 > 0
            if np.any(voiced):
                voiced_f0 = f0[voiced]
                mean = float(voiced_f0.mean())
                deviation = voiced_f0 - mean
                f0[voiced] = mean + deviation * intonation_scale
        return load_pyworld().synthesize(f0, sp, ap, fs).astype(np.float32)

    # 波形の前後に指定された秒数の無音区間を付加する。
    @staticmethod
    def sil(
        wav: np.ndarray, fs: int, pre_phoneme_length: float, post_phoneme_length: float
    ) -> np.ndarray:
        pre_pause = np.zeros(int(fs * pre_phoneme_length), dtype=wav.dtype)
        post_pause = np.zeros(int(fs * post_phoneme_length), dtype=wav.dtype)
        return np.concatenate([pre_pause, wav, post_pause], 0)

    @staticmethod
    def resampling(
        wav: np.ndarray, fs: int, output_sampling_rate: int, resampler: str = "resampy"
    ) -> np.ndarray:
        return resample_waveform(
            wav,
            fs,
            output_sampling_rate,
            resampler=resampler,
        )

    # AudioManagerで選択されたリサンプラーを出力波形へ適用する。
    def resample_output(
        self, wav: np.ndarray, fs: int, output_sampling_rate: int
    ) -> np.ndarray:
        return self.resampling(
            wav,
            fs,
            output_sampling_rate,
            resampler=self.resampler,
        )

    # F0だけが必要な処理ではスペクトル包絡と非周期性指標を計算しない。
    @staticmethod
    def get_world_f0(x: np.ndarray, fs: int) -> np.ndarray:
        f0, _ = _world_f0(x, fs)
        return f0

    # WORLDで波形から基本周波数、スペクトル包絡、非周期性指標を抽出する。
    @staticmethod
    def get_world(
        x: np.ndarray, fs: int, *, chunked_world_analysis: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        f0_h, t_h = _world_f0(x, fs)
        if chunked_world_analysis:
            sp_h, ap_h = _chunked_world_spectra(x, f0_h, t_h, fs)
            return f0_h, sp_h, ap_h
        world = load_pyworld()
        # cheaptrickとd4cは互いに独立でGILを解放するため、並行実行しても結果は直列実行と一致する。
        # スレッドの起動コストは解析時間に比べて無視できるため、常駐させず呼び出しごとに作る。
        with ThreadPoolExecutor(max_workers=1) as executor:
            sp_future = executor.submit(world.cheaptrick, x, f0_h, t_h, fs)
            ap_h = world.d4c(x, f0_h, t_h, fs)
            sp_h = sp_future.result()
        return f0_h, sp_h, ap_h

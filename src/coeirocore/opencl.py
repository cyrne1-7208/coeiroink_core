# OpenCL実行時に、OpenCLバックエンドが扱えない引数を同じ結果になる形へ直す処理

from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode

_RANDN_LIKE = torch.ops.aten.randn_like.default


# VITSの推論で使う演算を、OpenCLバックエンドで実行できる引数に直すモード
#
# 1D畳み込みはATenが2D畳み込みへ展開してからバックエンドへ渡すため、ここでは変換しない。
class OpenCLVitsMode(TorchDispatchMode):
    def __torch_dispatch__(
        self,
        func: Any,
        types: tuple[type, ...] | None = None,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        call_kwargs = {} if kwargs is None else kwargs

        if func is _RANDN_LIKE and args:
            input_tensor = args[0]
            if (
                isinstance(input_tensor, torch.Tensor)
                and input_tensor.device.type == "ocl"
                and not input_tensor.is_contiguous()
            ):
                # OpenCLバックエンドのrandn_likeは非連続strideを扱えないため、同じ形状の連続テンソルへ正規化する。
                args = (input_tensor.contiguous(), *args[1:])

        return func(*args, **call_kwargs)

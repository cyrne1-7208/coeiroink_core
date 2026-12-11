# DirectML実行時に、DirectMLバックエンドが誤って扱う引数を同じ結果になる形へ直す処理

from typing import Any

import torch
from torch.utils._python_dispatch import TorchDispatchMode

_FLIP = torch.ops.aten.flip.default
_GATHER = torch.ops.aten.gather.default
_MUL = torch.ops.aten.mul.Tensor


# DirectMLデバイス上のテンソルかを返す。
def _is_directml_tensor(value: object) -> bool:
    return isinstance(value, torch.Tensor) and value.device.type == "privateuseone"


# 負の次元を、PyTorchと同じ規則で正の次元へ直す。範囲外の次元はPyTorchの検証に任せる。
def _wrap_dim(dim: int, ndim: int) -> int:
    rank = max(ndim, 1)
    return dim + rank if -rank <= dim < 0 else dim


# VITSの推論で使う演算を、DirectMLバックエンドが正しく実行できる引数に直すモード
#
# DirectMLバックエンドは負の次元と、boolを含む乗算の型昇格を正しく扱わないため、PyTorchの規則で正規化してから渡す。
class DirectMLVitsMode(TorchDispatchMode):
    def __torch_dispatch__(
        self,
        func: Any,
        types: tuple[type, ...] | None = None,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        call_kwargs = {} if kwargs is None else kwargs

        if func is _GATHER and _is_directml_tensor(args[0]):
            # DirectMLバックエンドのgatherは、負の次元を渡すとindicesを無視した値を返す。
            input_tensor, dim, *rest = args
            args = (input_tensor, _wrap_dim(dim, input_tensor.ndim), *rest)
        elif func is _FLIP and _is_directml_tensor(args[0]):
            # DirectMLバックエンドのflipは、負の次元を渡すとプロセスごと停止する。
            input_tensor, dims = args
            args = (input_tensor, [_wrap_dim(dim, input_tensor.ndim) for dim in dims])
        elif func is _MUL and any(_is_directml_tensor(value) for value in args):
            # DirectMLバックエンドのmulは、boolを含むとboolの論理積として計算するため、昇格後の型へ揃える。
            result_dtype = torch.result_type(*args)
            if result_dtype is not torch.bool:
                args = tuple(
                    value.to(result_dtype)
                    if isinstance(value, torch.Tensor) and value.dtype is torch.bool
                    else value
                    for value in args
                )

        return func(*args, **call_kwargs)

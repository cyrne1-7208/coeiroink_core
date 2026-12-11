# DirectMLVitsModeによる引数の正規化が、PyTorchの演算結果を変えないことを検証するテスト

from __future__ import annotations

import pytest
import torch

from coeirocore import directml
from coeirocore.directml import DirectMLVitsMode


# DirectMLのない環境でも正規化の経路を通すため、CPUテンソルをDirectMLのテンソルとして扱う。
@pytest.mark.parametrize("normalizes", [False, True])
def test_vits_mode_keeps_pytorch_results(
    monkeypatch: pytest.MonkeyPatch,
    normalizes: bool,
) -> None:
    monkeypatch.setattr(directml, "_is_directml_tensor", lambda _value: normalizes)
    values = torch.arange(24.0).reshape(2, 3, 4)
    indices = torch.tensor([[[3], [0], [2]], [[1], [3], [0]]])
    mask = torch.tensor([True, False, True])
    weights = torch.tensor([0.5, 2.0, 3.0])

    with DirectMLVitsMode():
        gathered = values.gather(-1, indices)
        flipped = values.flip([0, -1])
        masked = weights * mask
        masks = mask * mask

    torch.testing.assert_close(gathered, values.gather(2, indices))
    torch.testing.assert_close(flipped, values.flip([0, 2]))
    torch.testing.assert_close(masked, torch.tensor([0.5, 0.0, 3.0]))
    assert masks.dtype is torch.bool

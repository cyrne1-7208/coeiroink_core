# OpenCLVitsModeがOpenCL以外のテンソルの演算を変えないことを検証するテスト

from __future__ import annotations

import torch

from coeirocore.opencl import OpenCLVitsMode


def test_unrelated_operations_keep_their_normal_behavior() -> None:
    input_tensor = torch.tensor([-1.0, 0.0, 1.0])

    with OpenCLVitsMode():
        actual = torch.sin(input_tensor) + 2

    torch.testing.assert_close(actual, torch.sin(input_tensor) + 2)


def test_cpu_randn_like_keeps_the_input_layout() -> None:
    input_tensor = torch.empty(3, 2).t()
    torch.manual_seed(1)
    expected = torch.randn_like(input_tensor)

    torch.manual_seed(1)
    with OpenCLVitsMode():
        actual = torch.randn_like(input_tensor)

    assert actual.stride() == expected.stride()
    torch.testing.assert_close(actual, expected)

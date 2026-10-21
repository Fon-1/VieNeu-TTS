from unittest.mock import patch

import pytest

from vieneu.factory import Vieneu


@patch("vieneu.v3turbo.V3TurboVieNeuTTS")
def test_factory_default_is_v3turbo(mock_turbo):
    assert Vieneu() is mock_turbo.return_value
    mock_turbo.assert_called_once_with()


@patch("vieneu.v3turbo.V3TurboVieNeuTTS")
def test_factory_v3turbo_forwards_kwargs(mock_turbo):
    Vieneu(mode="v3turbo", device="cpu", precision="int8")
    mock_turbo.assert_called_once_with(device="cpu", precision="int8")


@patch("vieneu.v3nano.V3NanoVieNeuTTS")
def test_factory_v3nano(mock_nano):
    assert Vieneu(mode="v3nano", threads=2) is mock_nano.return_value
    mock_nano.assert_called_once_with(threads=2)


@pytest.mark.parametrize("mode", ["standard", "fast", "turbo", "turbo_gpu", "remote", "xpu", "unknown"])
def test_factory_rejects_removed_and_unknown_modes(mode):
    with pytest.raises(ValueError, match="Valid modes: v3turbo, v3nano"):
        Vieneu(mode=mode)

import torch

from tslimits.models.deeplob import CAPACITY_PRESETS, DeepLOB


def test_all_capacity_presets_produce_correct_output_shape():
    for preset in CAPACITY_PRESETS.values():
        model = DeepLOB(window=100, n_features=40, n_classes=3, **preset)
        x = torch.randn(4, 1, 100, 40)
        out = model(x)
        assert out.shape == (4, 3)


def test_lighten_variant_20_features():
    model = DeepLOB(window=100, n_features=20, conv_filters=16, lstm_hidden=32)
    out = model(torch.randn(2, 1, 100, 20))
    assert out.shape == (2, 3)


def test_from_capacity_matches_preset_dims():
    model = DeepLOB.from_capacity("small")
    assert model.lstm.input_size == CAPACITY_PRESETS["small"]["conv_filters"] * 2 * 3
    assert model.lstm.hidden_size == CAPACITY_PRESETS["small"]["lstm_hidden"]


def test_forward_returns_raw_logits_not_probabilities():
    # CrossEntropyLoss expects raw logits; softmax is applied downstream in
    # tslimits.inference, not inside the model.
    model = DeepLOB.from_capacity("tiny")
    out = model(torch.randn(3, 1, 100, 40))
    row_sums = out.sum(dim=-1)
    assert not torch.allclose(row_sums, torch.ones(3), atol=1e-3)

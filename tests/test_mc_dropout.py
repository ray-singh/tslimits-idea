import torch
from torch import nn

from tslimits.inference.mc_dropout import enable_mc_dropout, predict, predict_with_samples
from tslimits.models.deeplob import DeepLOB


def _tiny_model():
    return DeepLOB(window=100, n_features=40, conv_filters=8, lstm_hidden=16, dropout_p=0.5)


def test_s0_is_deterministic():
    model = _tiny_model()
    model.eval()
    x = torch.randn(2, 1, 100, 40)
    p1 = predict(model, x, n_samples=0)
    p2 = predict(model, x, n_samples=0)
    assert torch.allclose(p1, p2)


def test_positive_S_is_stochastic():
    model = _tiny_model()
    x = torch.randn(2, 1, 100, 40)
    samples = predict_with_samples(model, x, n_samples=8)
    assert samples.shape == (8, 2, 3)
    assert (samples[0] - samples[1]).abs().sum() > 0


def test_predict_mean_matches_manual_average():
    model = _tiny_model()
    x = torch.randn(2, 1, 100, 40)
    torch.manual_seed(0)
    samples = predict_with_samples(model, x, n_samples=5)
    torch.manual_seed(0)
    mean = predict(model, x, n_samples=5)
    assert torch.allclose(samples.mean(dim=0), mean, atol=1e-5)


def test_dropout_state_restored_after_mc_context():
    model = _tiny_model()
    model.eval()
    with enable_mc_dropout(model):
        for m in model.modules():
            if isinstance(m, nn.Dropout):
                assert m.training
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            assert not m.training


def test_non_dropout_layers_stay_in_eval_during_mc_sampling():
    model = _tiny_model()
    model.eval()
    with enable_mc_dropout(model):
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                assert not m.training

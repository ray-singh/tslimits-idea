import torch

from tslimits.calibration.temperature import TemperatureScaler


def test_temperature_scaling_raises_T_for_overconfident_model():
    # Logits are far more extreme than the true 80%-correct accuracy warrants.
    logits = torch.cat(
        [
            torch.tensor([[5.0, 0.0, 0.0]]).repeat(40, 1),
            torch.tensor([[0.0, 5.0, 0.0]]).repeat(40, 1),
        ]
    )
    labels = torch.cat(
        [
            torch.zeros(32, dtype=torch.long),
            torch.ones(8, dtype=torch.long),
            torch.ones(32, dtype=torch.long),
            torch.zeros(8, dtype=torch.long),
        ]
    )
    scaler = TemperatureScaler()
    T = scaler.fit(logits, labels)
    assert T > 1.0


def test_temperature_scaling_preserves_argmax():
    # Dividing logits by a positive scalar never changes which class wins.
    logits = torch.randn(20, 3) * 3
    labels = logits.argmax(dim=-1)  # perfectly "correct" -> still shouldn't flip predictions
    scaler = TemperatureScaler()
    scaler.fit(logits, labels)
    calibrated = scaler.calibrate_probs(logits)
    assert torch.equal(calibrated.argmax(dim=-1), logits.argmax(dim=-1))


def test_calibrate_probs_returns_valid_distribution():
    logits = torch.randn(10, 3)
    scaler = TemperatureScaler()
    probs = scaler.calibrate_probs(logits)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(10), atol=1e-5)
    assert (probs >= 0).all()

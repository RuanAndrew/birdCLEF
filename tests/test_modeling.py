import torch

from birdclef.modeling.model import CompactBirdCNN
from birdclef.modeling.train import specaugment_batch


def test_compact_bird_cnn_output_shape():
    model = CompactBirdCNN(num_classes=7)
    batch = torch.randn(2, 1, 128, 313)
    output = model(batch)
    assert output.shape == (2, 7)
    assert torch.isfinite(output).all()


def test_specaugment_preserves_shape_and_range():
    batch = torch.rand(4, 1, 128, 313)
    augmented = specaugment_batch(batch)
    assert augmented.shape == batch.shape
    assert torch.all(augmented >= 0.0)
    assert torch.all(augmented <= 1.0)

import torch

from birdclef.modeling.train import BirdCNN, specaugment_batch


def test_bird_cnn_output_shape():
    model = BirdCNN(num_classes=7)
    batch = torch.randn(2, 1, 128, 313)
    output = model(batch)
    assert output.shape == (2, 7)


def test_specaugment_preserves_shape_and_range():
    batch = torch.rand(4, 1, 128, 313)
    augmented = specaugment_batch(batch)
    assert augmented.shape == batch.shape
    assert torch.all(augmented >= 0.0)
    assert torch.all(augmented <= 1.0)

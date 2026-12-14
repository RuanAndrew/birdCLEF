from pathlib import Path

from birdclef.modeling.model import load_artifacts
from birdclef.modeling.inference import predict_recording
from birdclef.data.audio import read_audio_bytes

PROJECT_ROOT = Path(__file__).resolve().parent

CHECKPOINT_PATH = (
    PROJECT_ROOT / "artifacts" / "models" / "compact_bird_cnn_best.pt"
)
CONFIG_PATH = (
    PROJECT_ROOT / "artifacts" / "metadata" / "inference_config.json"
)

AUDIO_PATH = PROJECT_ROOT / "caminho" / "para" / "gravacao.ogg"

model, class_names, feature_config, device, checkpoint = load_artifacts(
    CHECKPOINT_PATH,
    CONFIG_PATH,
)

audio_bytes = AUDIO_PATH.read_bytes()

waveform, sample_rate = read_audio_bytes(audio_bytes)

result = predict_recording(
    model=model,
    waveform=waveform,
    sample_rate=sample_rate,
    class_names=class_names,
    feature_config=feature_config,
    device=device,
)

print("Predição concluída!")
print("Duração:", result["duration"])
print("Chunks:", result["num_chunks"])
print("\nTop 5 previsões:")

for prediction in result["ranking"][:5]:
    print(prediction)
from __future__ import annotations

from pathlib import Path

import streamlit as st

from birdclef.data.audio import read_audio_bytes
from birdclef.modeling.inference import predict_recording
from birdclef.modeling.model import load_artifacts


st.set_page_config(
    page_title="BirdCLEF 2024 | Classificador de aves",
    page_icon="🐦",
    layout="wide",
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "models"
    / "compact_bird_cnn_best.pt"
)

CONFIG_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "metadata"
    / "inference_config.json"
)


@st.cache_resource(show_spinner="Carregando o modelo...")
def cached_load_artifacts(
    checkpoint_path: str,
    config_path: str,
    checkpoint_mtime: float,
    config_mtime: float,
):
    return load_artifacts(
        checkpoint_path,
        config_path,
        checkpoint_mtime=checkpoint_mtime,
        config_mtime=config_mtime,
    )


st.title("🐦 Classificador de espécies de aves")
st.caption(
    "BirdCLEF 2024 · CompactBirdCNN · Classificação a partir de gravações sonoras"
)
st.write(
    "Envie uma gravação para estimar quais espécies do recorte experimental estão "
    "mais provavelmente associadas ao áudio. A predição é feita por segmentos de "
    "cinco segundos e consolidada pela média das probabilidades da gravação."
)

checkpoint_exists = CHECKPOINT_PATH.is_file()
config_exists = CONFIG_PATH.is_file()
artifacts_ready = checkpoint_exists and config_exists
model = class_names = feature_config = device = checkpoint_info = None

with st.sidebar:
    st.header("Modelo")
    if artifacts_ready:
        try:
            model, class_names, feature_config, device, checkpoint_info = cached_load_artifacts(
                str(CHECKPOINT_PATH),
                str(CONFIG_PATH),
                CHECKPOINT_PATH.stat().st_mtime,
                CONFIG_PATH.stat().st_mtime,
            )
            st.success("Artefatos carregados")
            st.metric("Classes", len(class_names))
            st.caption(f"Dispositivo de inferência: **{str(device).upper()}**")
            st.caption(
                f"Melhor época: **{checkpoint_info.get('best_epoch', 'não registrada')}**"
            )
            st.caption(f"Experimento: `{checkpoint_info.get('run_name', 'não registrado')}`")
            st.divider()
            st.subheader("Pré-processamento")
            st.write(f"Taxa de amostragem: **{feature_config['sample_rate']:,} Hz**")
            st.write(f"Duração do segmento: **{feature_config['chunk_seconds']} s**")
            st.write(f"Bandas Mel: **{feature_config['n_mels']}**")
        except Exception as exc:  # a interface deve informar falhas de carregamento
            st.error("Não foi possível carregar os artefatos do modelo.")
            st.exception(exc)
            artifacts_ready = False
            model = class_names = feature_config = device = checkpoint_info = None
    else:
        st.warning("Modelo ainda não configurado")
        missing = []
        if not checkpoint_exists:
            missing.append("`artifacts/models/compact_bird_cnn_best.pt`")
        if not config_exists:
            missing.append("`artifacts/inference_config.json`")
        st.markdown("Arquivos ausentes: " + ", ".join(missing) + ".")
        st.caption("Consulte `app/README.md` para copiar os artefatos gerados pelo Colab.")

st.divider()
left, right = st.columns([1.2, 0.8], gap="large")

with left:
    st.subheader("1. Envie uma gravação")
    uploaded_file = st.file_uploader(
        "Arquivo de áudio",
        type=["ogg", "wav", "flac", "aiff", "aif"],
        help="Formatos suportados pelo decodificador SoundFile: OGG, WAV, FLAC e AIFF.",
    )
    if uploaded_file is not None:
        st.audio(uploaded_file.getvalue())
        st.caption(
            f"Arquivo: `{uploaded_file.name}` · "
            f"{uploaded_file.size / (1024 * 1024):.2f} MB"
        )

with right:
    st.subheader("2. Execute a classificação")
    class_count = len(class_names) if class_names else 20
    top_k = st.slider(
        "Número de classes no ranking",
        min_value=1,
        max_value=min(10, class_count),
        value=min(5, class_count),
        disabled=not artifacts_ready,
    )
    st.write(
        "A classificação final usa a média das probabilidades dos segmentos válidos, "
        "seguindo a estratégia aplicada na avaliação por gravação."
    )
    classify_clicked = st.button(
        "Classificar gravação",
        type="primary",
        use_container_width=True,
        disabled=(uploaded_file is None or not artifacts_ready),
    )

if not artifacts_ready:
    st.info(
        "A interface está preparada. A classificação será habilitada quando o "
        "checkpoint e o `inference_config.json` do mesmo experimento forem copiados "
        "para a pasta `artifacts/`."
    )

if classify_clicked and uploaded_file is not None and artifacts_ready:
    try:
        with st.spinner("Processando o áudio e calculando as probabilidades..."):
            audio, sample_rate = read_audio_bytes(
                uploaded_file.getvalue(),
                target_sample_rate=int(feature_config["sample_rate"]),
            )
            result = predict_recording(
                audio=audio,
                sample_rate=sample_rate,
                model=model,
                class_names=class_names,
                feature_config=feature_config,
                device=device,
                batch_size=64,
            )

        st.divider()
        st.subheader("Resultado da classificação")
        best_prediction = result["ranking"][0]
        result_col, metric_col_1, metric_col_2 = st.columns([1.6, 1, 1])
        with result_col:
            st.success(f"Classe mais provável: **{best_prediction['species']}**")
            st.caption(
                "Probabilidade média prevista: "
                f"**{best_prediction['probability']:.1%}**"
            )
        with metric_col_1:
            st.metric("Segmentos analisados", result["num_chunks"])
        with metric_col_2:
            st.metric(
                "Duração da gravação",
                f"{result['duration_seconds'] / 60:.1f} min",
            )

        ranking = result["ranking"][:top_k]
        st.markdown("#### Ranking de classes")
        st.bar_chart(
            {
                "Probabilidade média": {
                    item["species"]: item["probability"] for item in ranking
                }
            },
            horizontal=True,
            height=max(220, 42 * len(ranking)),
            x_label="Probabilidade média",
        )
        st.dataframe(
            [
                {
                    "Posição": index,
                    "Classe": item["species"],
                    "Probabilidade média": f"{item['probability']:.2%}",
                }
                for index, item in enumerate(ranking, start=1)
            ],
            hide_index=True,
            use_container_width=True,
        )

        with st.expander("Distribuição das previsões por segmento"):
            st.write(
                "Frequência com que cada classe ficou em primeiro lugar nos segmentos. "
                "A previsão final da gravação continua baseada na média das probabilidades."
            )
            st.bar_chart(
                {
                    "Quantidade de segmentos": result["chunk_prediction_counts"]
                },
                horizontal=True,
                height=max(220, 36 * len(result["chunk_prediction_counts"])),
                x_label="Quantidade de segmentos",
            )

        st.caption(
            "A probabilidade exibida é a saída média do modelo e não foi calibrada "
            "como medida estatística de certeza. As classes correspondem aos rótulos "
            "do recorte BirdCLEF 2024 utilizado no treinamento."
        )
    except Exception as exc:  # a interface deve informar falhas de inferência
        st.error("Não foi possível classificar esta gravação.")
        st.exception(exc)

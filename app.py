"""Interface Streamlit para inspeção de frascos com YOLO11-cls."""

from __future__ import annotations

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from pharma_inspect.data import label_name
from pharma_inspect.evaluation import (
    STRATEGIES,
    aggregate,
    apply_threshold,
    performance_to_lines,
)
from pharma_inspect.pipeline import load_config
from pharma_inspect.vlm import build_client, build_prompt, resolve_report, review_key
from pharma_inspect.visualization import compose_comparison, overlay_activation
from pharma_inspect.yolo.explain import activation_map
from pharma_inspect.yolo.inference import letterbox_preview, predict_batch
from pharma_inspect.yolo.model import load_classifier, resolve_path

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def read_images(uploads: list[Any], max_frames: int) -> tuple[list[Image.Image], list[str]]:
    """Carrega e limita as imagens enviadas.

    Args:
        uploads (list[Any]): Arquivos enviados pelo Streamlit.
        max_frames (int): Quantidade máxima de imagens usadas.

    Returns:
        tuple[list[Image.Image], list[str]]: Imagens válidas e erros por arquivo.
    """
    images = []
    errors = []
    for upload in uploads:
        try:
            images.append(Image.open(upload).convert("RGB"))
        except Exception as exc:
            errors.append(f"Arquivo inválido {getattr(upload, 'name', upload)}: {exc}")
    return images[:max_frames], errors


def list_demo_sequences(samples_dir: Path) -> dict[str, list[Path]]:
    """Lista as sequências de demonstração versionadas no repositório.

    Args:
        samples_dir (Path): Pasta com uma subpasta de frames por sequência.

    Returns:
        dict[str, list[Path]]: Nome da sequência e seus frames ordenados.
    """
    if not samples_dir.is_dir():
        return {}
    sequences = {}
    for folder in sorted(path for path in samples_dir.iterdir() if path.is_dir()):
        frames = sorted(
            path for path in folder.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
        )
        if frames:
            sequences[folder.name] = frames
    return sequences


def select_input(config: dict[str, Any]) -> list[Any]:
    """Permite escolher uma sequência de demonstração ou enviar arquivos.

    Args:
        config (dict[str, Any]): Configuração carregada do YAML.

    Returns:
        list[Any]: Caminhos de demonstração ou arquivos enviados pelo Streamlit.
    """
    samples_dir = resolve_path(config.get("app", {}).get("samples_dir", "data_samples"), ROOT)
    demos = list_demo_sequences(samples_dir)
    source = st.radio(
        "Fonte das imagens",
        ["Amostra de demonstração", "Enviar arquivos"] if demos else ["Enviar arquivos"],
        horizontal=True,
    )
    if source == "Amostra de demonstração":
        name = st.selectbox("Sequência de demonstração (ResiDual, split de teste)", list(demos))
        st.caption(f"{len(demos[name])} frames em {samples_dir.name}/{name}")
        return demos[name]
    return st.file_uploader(
        "Selecione uma imagem ou várias imagens da mesma sequência",
        type=[suffix.lstrip(".") for suffix in sorted(IMAGE_SUFFIXES)],
        accept_multiple_files=True,
    ) or []


def render_controls(config: dict[str, Any]) -> tuple[float, str, int, bool, str]:
    """Exibe os controles da barra lateral.

    Args:
        config (dict[str, Any]): Configuração carregada do YAML.

    Returns:
        tuple[float, str, int, bool, str]: Limiar, agregação, máximo de frames,
            exibição de ativação e dispositivo de inferência.
    """
    inference_config = config.get("inference", {})
    with st.sidebar:
        st.header("Parâmetros")
        threshold = st.slider(
            "Limiar de decisão",
            min_value=0.0,
            max_value=1.0,
            value=float(inference_config.get("threshold", 0.5)),
            step=0.01,
        )
        configured_strategy = inference_config.get("aggregation", "mean")
        default_strategy = configured_strategy if configured_strategy in STRATEGIES else "mean"
        strategy = st.selectbox(
            "Agregação dos frames",
            options=STRATEGIES,
            index=STRATEGIES.index(default_strategy),
        )
        max_frames_value = inference_config.get("max_frames", 12)
        max_frames = st.number_input(
            "Máximo de frames",
            min_value=1,
            value=int(max_frames_value) if max_frames_value is not None else 12,
        )
        show_activation = st.checkbox(
            "Mostrar mapa de ativação",
            value=bool(inference_config.get("show_activation", False)),
        )
        device = st.selectbox(
            "Dispositivo de inferência",
            options=["cpu", "cuda:0"],
            index=0 if inference_config.get("device", "cpu") == "cpu" else 1,
        )
        st.caption(
            f"Entrada do YOLO: {config['model'].get('imgsz', 1280)}×"
            f"{config['model'].get('imgsz', 1280)} px com letterbox."
        )
    return threshold, strategy, max_frames, show_activation, device


@st.cache_resource(show_spinner="Carregando checkpoint YOLO...")
def cached_model(weights: str, device: str, class_names: tuple[str, ...]) -> Any:
    """Mantém o modelo em memória entre execuções da interface.

    Args:
        weights (str): Caminho absoluto do checkpoint.
        device (str): Dispositivo de inferência.
        class_names (tuple[str, ...]): Ordem das classes do checkpoint.

    Returns:
        Any: Modelo Ultralytics carregado.
    """
    config = {
        "model": {"weights": weights, "class_names": list(class_names)},
        "inference": {"device": device},
    }
    return load_classifier(config, root=ROOT)


def run_inference(
    images: list[Image.Image],
    config: dict[str, Any],
    weights_path: Path,
    device: str,
    threshold: float,
    strategy: str,
    show_activation: bool,
) -> dict[str, Any]:
    """Executa a inferência, a agregação e a visualização associada.

    Args:
        images (list[Image.Image]): Imagens válidas da sequência.
        config (dict[str, Any]): Configuração carregada do YAML.
        weights_path (Path): Checkpoint do YOLO.
        device (str): Dispositivo de inferência.
        threshold (float): Limiar de decisão.
        strategy (str): Estratégia de agregação.
        show_activation (bool): Se deve gerar o mapa de ativação.

    Returns:
        dict[str, Any]: Resultado com imagens, escores, decisão e metadados.
    """
    imgsz = int(config["model"].get("imgsz", 1280))
    class_names = tuple(config["model"].get("class_names", ("Clean", "Contaminated")))
    model = cached_model(str(weights_path), device, class_names)

    frame_scores = predict_batch(model, images, imgsz=imgsz, device=device)
    final_scores = aggregate(frame_scores, strategy)
    code = apply_threshold(final_scores, threshold)
    preview, _ = letterbox_preview(images[0], imgsz)

    activation = None
    activation_error = None
    if show_activation:
        try:
            map_array = activation_map(model, images[0], imgsz=imgsz, device=device)
            activation = overlay_activation(images[0], map_array)
        except Exception as exc:
            activation_error = str(exc)

    return {
        "image": images[0],
        "preview": preview,
        "comparison": compose_comparison(images[0], preview),
        "frame_scores": frame_scores,
        "final_scores": final_scores,
        "code": code,
        "decision": {
            "label": label_name(code),
            "probability": float(final_scores[1]),
            "threshold": threshold,
        },
        "frames": len(images),
        "strategy": strategy,
        "activation": activation,
        "activation_error": activation_error,
    }


def frame_statistics(frame_scores: Any, threshold: float) -> tuple[dict[str, float | int], list[dict[str, Any]]]:
    """Calcula estatísticas descritivas dos escores por frame.

    Args:
        frame_scores (Any): Matriz ``N, 2`` de escores por frame.
        threshold (float): Limiar de decisão.

    Returns:
        tuple[dict[str, float | int], list[dict[str, Any]]]: Resumo e linhas.
    """
    scores = np.asarray(frame_scores)
    contaminated = scores[:, 1]
    margins = np.abs(contaminated - threshold)
    decisions = (contaminated >= threshold).astype(int)
    summary = {
        "media": float(contaminated.mean()),
        "desvio": float(contaminated.std()),
        "minimo": float(contaminated.min()),
        "maximo": float(contaminated.max()),
        "margem_media": float(margins.mean()),
        "frames_clean": int((decisions == 0).sum()),
        "frames_contaminated": int((decisions == 1).sum()),
    }
    rows = [
        {
            "frame": index + 1,
            "clean": round(float(clean_value), 4),
            "contaminated": round(float(contaminated_value), 4),
            "decisao": label_name(int(decision)),
            "margem": round(float(margin), 4),
        }
        for index, (clean_value, contaminated_value, decision, margin) in enumerate(
            zip(scores[:, 0], contaminated, decisions, margins)
        )
    ]
    return summary, rows


def render_statistics(summary: dict[str, float | int], rows: list[dict[str, Any]], frame_scores: Any) -> None:
    """Exibe estatísticas e gráficos dos escores.

    Args:
        summary (dict[str, float | int]): Resumo calculado.
        rows (list[dict[str, Any]]): Escores detalhados por frame.
        frame_scores (Any): Matriz ``N, 2`` de escores por frame.

    Returns:
        None: Os elementos são renderizados no Streamlit.
    """
    st.subheader("Estatísticas dos frames")
    columns = st.columns(4)
    columns[0].metric("Média Contaminated", f"{summary['media']:.4f}")
    columns[1].metric("Desvio", f"{summary['desvio']:.4f}")
    columns[2].metric("Margem média", f"{summary['margem_media']:.4f}")
    columns[3].metric(
        "Frames contaminados", f"{summary['frames_contaminated']}/{len(rows)}"
    )
    st.caption(
        f"Contaminated: mínimo {summary['minimo']:.4f}, máximo {summary['maximo']:.4f}; "
        f"{summary['frames_clean']} frames Clean e "
        f"{summary['frames_contaminated']} frames Contaminated."
    )
    st.bar_chart(
        {
            "Clean": frame_scores[:, 0].tolist(),
            "Contaminated": frame_scores[:, 1].tolist(),
        }
    )
    st.dataframe(rows, width="stretch")
    st.caption("Escores softmax do YOLO, não probabilidades calibradas.")


def render_prediction(result: dict[str, Any], show_activation: bool) -> None:
    """Exibe a classe prevista e as visualizações associadas.

    Args:
        result (dict[str, Any]): Resultado retornado por ``run_inference``.
        show_activation (bool): Se a coluna de ativação foi solicitada.

    Returns:
        None: Os elementos são renderizados no Streamlit.
    """
    columns = st.columns([2, 1, 1] if show_activation else [2, 1])
    left, right = columns[0], columns[1]
    left.image(
        result["comparison"],
        caption="Imagem original e entrada quadrada do YOLO",
        width="stretch",
    )
    right.metric("Decisão", result["decision"]["label"])
    right.metric("Escore Contaminated", f"{result['decision']['probability']:.4f}")
    right.write(f"Limiar: {result['decision']['threshold']:.2f}")
    right.write(f"Frames analisados: {result['frames']}")
    right.write(f"Agregação: {result['strategy']}")
    right.progress(float(result["final_scores"][result["code"]]))
    right.write(f"Clean: {result['final_scores'][0]:.4f}")
    right.write(f"Contaminated: {result['final_scores'][1]:.4f}")
    if show_activation:
        if result.get("activation") is not None:
            columns[2].image(
                result["activation"],
                caption="Mapa de ativação do backbone",
                width="stretch",
            )
        else:
            columns[2].warning(result.get("activation_error") or "Ativação indisponível")
        columns[2].caption(
            "Escala de cor (jet): azul = ativação baixa, verde/amarelo = média, "
            "vermelho = ativação alta, com opacidade de 45% sobre a imagem original. "
            "Visualização associada: não é anotação de partícula nem prova causal."
        )


def render_test_report(config: dict[str, Any]) -> None:
    """Exibe métricas e matriz de confusão do relatório do YOLO.

    Args:
        config (dict[str, Any]): Configuração carregada do YAML.

    Returns:
        None: O painel é exibido quando o relatório existe.
    """
    reports_dir = resolve_path(
        config.get("evaluation", {}).get("reports_dir", "artifacts/yolo_reports"), ROOT
    )
    report_path = reports_dir / config.get("evaluation", {}).get("report_name", "test.json")
    if not report_path.is_file():
        st.info(
            "Relatório de teste ausente: rode scripts/evaluate_yolo.py no GPU externo "
            "após o treino para gerar métricas e matriz de confusão."
        )
        return
    report = json.loads(report_path.read_text(encoding="utf-8"))
    metrics = report.get("metrics", {})
    frame_metrics = report.get("frame_metrics", {})
    performance = report.get("performance", {})
    with st.expander("Métricas do conjunto de teste"):
        warning = config.get("evaluation", {}).get("report_warning")
        if warning:
            st.warning(warning)
        st.metric("Acurácia por sequência", f"{metrics.get('accuracy', 0.0):.4f}")
        st.metric(
            "Recall Contaminated", f"{metrics.get('positive_recall', 0.0):.4f}"
        )
        st.metric("Acurácia por frame", f"{frame_metrics.get('accuracy', 0.0):.4f}")
        if performance:
            for line in performance_to_lines(performance):
                st.caption(line)
        matrix = metrics.get("confusion_matrix", [[0, 0], [0, 0]])
        st.subheader("Matriz de confusão por sequência")
        st.dataframe(
            {
                "Classe real": ["Clean", "Contaminated"],
                "Previsto Clean": [matrix[0][0], matrix[1][0]],
                "Previsto Contaminated": [matrix[0][1], matrix[1][1]],
            },
            hide_index=True,
            width="stretch",
        )
        st.caption(f"Protocolo: {report.get('protocol', {})}")
        st.json(metrics)


def render_vlm(
    config: dict[str, Any],
    image: Image.Image,
    result: dict[str, Any],
    summary: dict[str, float | int],
) -> None:
    """Exibe o relatório de revisão: resultado YOLO e análise VLM auxiliar.

    Args:
        config (dict[str, Any]): Configuração carregada do YAML.
        image (Image.Image): Frame original enviado ao VLM (o primeiro).
        result (dict[str, Any]): Resultado da inferência YOLO, apenas lido.
        summary (dict[str, float | int]): Estatísticas dos frames.

    Returns:
        None: A API só é chamada após o clique no botão.
    """
    settings = dict(config.get("vlm") or {})
    st.sidebar.divider()
    st.sidebar.subheader("VLM auxiliar")
    enabled = st.sidebar.toggle(
        "Habilitar relatório com VLM",
        value=bool(settings.get("enabled", False)),
        help="Envia o primeiro frame ao OpenRouter somente após o clique no botão.",
    )
    if not enabled:
        st.caption(
            "VLM desativado: ative **Habilitar relatório com VLM** na barra lateral "
            "(exige a variável de ambiente com a chave do OpenRouter)."
        )
        return
    settings["enabled"] = True
    settings["share_yolo_result"] = st.sidebar.toggle(
        "Enviar resultado do YOLO como hipótese",
        value=bool(settings.get("share_yolo_result", False)),
        help="Desligado, o VLM descreve a imagem sem conhecer a decisão do YOLO.",
    )
    config = {**config, "vlm": settings}

    model = str(settings.get("model") or "")
    st.divider()
    st.header("Relatório de revisão")

    st.subheader("A. Resultado do classificador YOLO (decisão oficial)")
    st.dataframe(
        {
            "Campo": [
                "Classe prevista",
                "Escore Contaminated",
                "Escore Clean",
                "Limiar",
                "Agregação",
                "Frames analisados",
                "Frames classificados Contaminated",
                "Desvio do escore Contaminated",
            ],
            "Valor": [
                result["decision"]["label"],
                f"{result['final_scores'][1]:.4f}",
                f"{result['final_scores'][0]:.4f}",
                f"{result['decision']['threshold']:.2f}",
                result["strategy"],
                str(result["frames"]),
                f"{summary['frames_contaminated']}/{result['frames']}",
                f"{summary['desvio']:.4f}",
            ],
        },
        hide_index=True,
        width="stretch",
    )
    share = bool(settings.get("share_yolo_result", False))
    st.caption(
        "Valores copiados do pipeline YOLO. "
        + (
            "O VLM os recebe como hipótese a verificar, mas não pode alterá-los."
            if share
            else "O VLM não os recebe nem os altera."
        )
    )

    st.subheader("B. Análise visual auxiliar (VLM)")
    key = review_key(image, model, build_prompt(result) if share else "")
    requested = st.button("Gerar relatório de revisão com VLM")
    waiting = (
        st.spinner(f"Consultando {model} via OpenRouter...", show_time=True)
        if requested
        else nullcontext()
    )
    with waiting:
        report = resolve_report(
            st.session_state, key, requested, lambda: build_client(config), image, result
        )

    if report is None:
        st.caption("Nenhuma chamada à API foi feita. Clique no botão para solicitar a análise.")
        return
    if report["status"] == "error":
        st.error(
            f"Falha na análise auxiliar (a decisão YOLO permanece válida): {report['error']}"
        )
        return
    width, height = report["image_size"]
    st.info(
        f"Fonte: {report['model']} via OpenRouter. A análise se restringe ao frame "
        f"{report['frame_index']} de {report['frames_total']} ({width}×{height} px) "
        "e não representa necessariamente toda a sequência. "
        + (
            "O resultado do YOLO foi enviado como hipótese a verificar (item 6). "
            if report.get("yolo_context_shared")
            else "O VLM não recebeu o resultado do YOLO. "
        )
        + "Texto gerado por modelo, sem valor de decisão: não substitui o YOLO nem a revisão humana."
    )
    st.markdown(report["text"])


def main() -> None:
    """Executa a interface de inferência.

    Returns:
        None: A função interage com o Streamlit e não retorna valor.
    """
    st.set_page_config(page_title="PharmaInspect", layout="wide")
    config = load_config(ROOT / "configs/default.yaml")
    st.title(config.get("app", {}).get("title", "PharmaInspect — YOLO11-cls"))
    st.caption(
        "Triagem binária de frascos com YOLO11-cls em alta resolução. "
        "A classe oficial vem do modelo visual; o VLM, quando ativo, é apenas auxiliar."
    )

    threshold, strategy, max_frames, show_activation, device = render_controls(config)
    uploads = select_input(config)
    if not uploads:
        st.info("Nenhuma imagem selecionada.")
        st.stop()

    images, errors = read_images(uploads, max_frames)
    for error in errors:
        st.error(error)
    if not images:
        st.error("Nenhuma imagem válida foi carregada.")
        st.stop()

    weights_path = resolve_path(config["model"]["weights"], ROOT)
    if not weights_path.is_file():
        st.error(
            f"Checkpoint não encontrado: {weights_path}. "
            "Exporte o dataset, treine em GPU com scripts/train_yolo.py e copie o best.pt."
        )
        st.stop()

    try:
        result = run_inference(
            images, config, weights_path, device, threshold, strategy, show_activation
        )
    except Exception as exc:
        st.error(f"Falha na inferência: {exc}")
        st.stop()

    render_prediction(result, show_activation)
    summary, rows = frame_statistics(result["frame_scores"], threshold)
    render_statistics(summary, rows, result["frame_scores"])
    render_vlm(config, result["image"], result, summary)
    render_test_report(config)


if __name__ == "__main__":
    main()

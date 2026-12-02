"""Executa o pipeline completo nas sequências de demonstração em ``data_samples/``.

Para cada sequência: lê os frames, aplica o letterbox, infere com o YOLO11-cls,
agrega os escores, aplica o limiar e mede a latência. Grava uma tabela JSON e,
com ``--figures``, as figuras usadas no relatório técnico.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pharma_inspect.data import label_name
from pharma_inspect.evaluation import aggregate, apply_threshold, performance_metrics
from pharma_inspect.pipeline import load_config
from pharma_inspect.visualization import compose_comparison, overlay_activation
from pharma_inspect.yolo.explain import activation_map
from pharma_inspect.yolo.inference import letterbox_preview, predict_probs
from pharma_inspect.yolo.model import load_classifier, resolve_path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    """Lê os argumentos de linha de comando.

    Returns:
        argparse.Namespace: Argumentos da demonstração.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", default="data_samples")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--device", default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--aggregation", default=None)
    parser.add_argument("--output", default="docs/results/demo_samples.json")
    parser.add_argument("--figures", default=None, help="Pasta para salvar as figuras.")
    return parser.parse_args()


def expected_label(name: str) -> str:
    """Infere o rótulo binário esperado pelo nome da pasta da sequência.

    Args:
        name (str): Nome da pasta, por exemplo ``Clean_002`` ou ``Glass_023``.

    Returns:
        str: ``Clean`` ou ``Contaminated``.
    """
    return "Clean" if name.lower().startswith("clean") else "Contaminated"


def main() -> None:
    """Roda a demonstração e imprime um resumo por sequência.

    Returns:
        None: Os resultados vão para o terminal e para ``--output``.
    """
    args = parse_args()
    config = load_config(resolve_path(args.config, ROOT))
    inference = config.get("inference", {})
    device = args.device or inference.get("device", "cpu")
    threshold = args.threshold if args.threshold is not None else inference.get("threshold", 0.5)
    strategy = args.aggregation or inference.get("aggregation", "mean")
    imgsz = int(config["model"].get("imgsz", 1280))

    samples_dir = resolve_path(args.samples, ROOT)
    sequences = sorted(path for path in samples_dir.iterdir() if path.is_dir())
    if not sequences:
        raise SystemExit(f"Nenhuma sequência encontrada em {samples_dir}")

    model = load_classifier(config, device=device, root=ROOT)
    figures = resolve_path(args.figures, ROOT) if args.figures else None
    if figures:
        figures.mkdir(parents=True, exist_ok=True)

    rows = []
    latencies: list[float] = []
    for sequence in sequences:
        frames = sorted(p for p in sequence.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        images = [Image.open(frame).convert("RGB") for frame in frames]
        scores = []
        for image in images:
            start = time.perf_counter()
            scores.append(predict_probs(model, image, imgsz=imgsz, device=device))
            latencies.append((time.perf_counter() - start) * 1000.0)
        final = aggregate(scores, strategy)
        predicted = label_name(apply_threshold(final, threshold))
        expected = expected_label(sequence.name)
        rows.append(
            {
                "sequence": sequence.name,
                "frames": len(images),
                "expected": expected,
                "predicted": predicted,
                "score_contaminated": round(float(final[1]), 4),
                "frame_scores_contaminated": [round(float(s[1]), 4) for s in scores],
                "correct": predicted == expected,
            }
        )
        print(
            f"{sequence.name:<14} frames={len(images):<3} esperado={expected:<13} "
            f"previsto={predicted:<13} escore={float(final[1]):.4f}"
        )
        if figures:
            preview, _ = letterbox_preview(images[0], imgsz)
            compose_comparison(images[0], preview).save(figures / f"{sequence.name}_comparison.png")
            heat = activation_map(model, images[0], imgsz=imgsz, device=device)
            overlay_activation(images[0], heat).save(figures / f"{sequence.name}_activation.png")

    payload = {
        "warning": (
            "Checkpoint provisório, treinado no split antigo por diretório. "
            "Resultado demonstrativo, não é evidência de generalização."
        ),
        "threshold": threshold,
        "aggregation": strategy,
        "imgsz": imgsz,
        "device": device,
        "sequences": rows,
        "correct": sum(row["correct"] for row in rows),
        "total": len(rows),
        "performance": performance_metrics(latencies),
    }
    output = resolve_path(args.output, ROOT)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    perf = payload["performance"]
    print(
        f"Acertos: {payload['correct']}/{payload['total']} | "
        f"latência média {perf['latency_ms_mean']:.1f} ms | p95 {perf['latency_ms_p95']:.1f} ms | "
        f"{perf['fps']:.2f} FPS -> {output}"
    )


if __name__ == "__main__":
    main()

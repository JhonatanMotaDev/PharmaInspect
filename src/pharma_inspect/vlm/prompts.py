"""Prompts auxiliares do VLM; nunca substituem a decisão do YOLO."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

SYSTEM_PROMPT = (
    "Você é um assistente de apoio à revisão visual de inspeções de frascos "
    "farmacêuticos.\n\n"
    "Analise exclusivamente as características visualmente observáveis na imagem "
    "fornecida.\n\n"
    "Produza um relatório objetivo, em português, contendo:\n\n"
    "1. Resumo das características visuais observadas.\n"
    "2. Possíveis irregularidades ou elementos que mereçam atenção.\n"
    "3. Condições de iluminação, reflexos, contraste, nitidez ou obstruções que "
    "possam limitar a inspeção.\n"
    "4. Aspectos que mereçam verificação por um avaliador humano.\n"
    "5. Incertezas e limitações da interpretação.\n\n"
    "Não invente partículas, objetos ou características que não estejam visíveis.\n\n"
    "Não determine a composição química ou material de eventuais partículas com "
    "base apenas em sua aparência.\n\n"
    "Não afirme categoricamente a presença de contaminação quando não houver "
    "evidência visual suficiente.\n\n"
    "Não invente localização, quantidade ou dimensões de partículas.\n\n"
    "Não declare conformidade farmacêutica, aprovação ou reprovação do frasco.\n\n"
    "Quando não conseguir determinar alguma característica, informe explicitamente "
    "a incerteza.\n\n"
    "Sua análise é complementar e não substitui a classificação do modelo YOLO nem "
    "a revisão humana.\n\n"
    "Seja objetivo, técnico e cauteloso."
)


def build_visual_prompt(frames_total: int) -> str:
    """Monta a instrução enviada junto com o frame ao VLM.

    Args:
        frames_total (int): Quantidade de frames da sequência inspecionada.

    Returns:
        str: Instrução que restringe a análise ao frame enviado.

    Note:
        A classe do YOLO não é incluída de propósito: o VLM descreve
        evidências sem ser induzido a justificar uma decisão.
    """
    return (
        f"Imagem: frame 1 de {max(int(frames_total), 1)} da sequência de um mesmo frasco. "
        "Sua análise vale apenas para este frame e não representa necessariamente "
        "toda a sequência; mencione isso nas limitações. "
        "Use os cinco itens numerados como títulos do relatório."
    )


def build_prompt(result: Mapping[str, Any]) -> str:
    """Monta o resultado oficial do YOLO como hipótese a verificar.

    Args:
        result (Mapping[str, Any]): Resultado da inferência YOLO.

    Returns:
        str: Classe, escores, agregação, escore do frame enviado e instrução
            para avaliar a compatibilidade da evidência visível.

    Note:
        O texto pede verificação, não justificativa: o VLM pode discordar e
        deve responder "inconclusiva" quando nada for visível.
    """
    decision = result.get("decision") or {}
    final_scores = result.get("final_scores")
    if final_scores is None:  # no app é np.ndarray: ``or`` seria ambíguo
        final_scores = [0.0, 0.0]
    lines = [
        "Resultado estruturado do classificador visual YOLO (fonte oficial):",
        f"- classe da sequência: {decision.get('label', 'indefinida')}",
        f"- score Clean: {float(final_scores[0]):.4f}",
        f"- score Contaminated: {float(final_scores[1]):.4f}",
        f"- limiar: {float(decision.get('threshold', 0.5)):.2f}",
        f"- frames analisados: {result.get('frames', 0)}",
        f"- agregação: {result.get('strategy', 'mean')}",
    ]
    frame_scores = result.get("frame_scores")
    if frame_scores is not None and len(frame_scores):
        lines.append(f"- score Contaminated deste frame (frame 1): {float(frame_scores[0][1]):.4f}")
    lines += [
        "",
        "Escores softmax não são probabilidades calibradas. O frame enviado pode "
        "divergir da decisão da sequência.",
        "Primeiro descreva a imagem (itens 1 a 5) sem usar esse resultado como evidência. "
        "Depois acrescente o item 6. Compatibilidade com o resultado do YOLO: responda "
        "'compatível', 'incompatível' ou 'inconclusiva' com base apenas no que é visível "
        "neste frame, e explique. Você pode discordar do YOLO. Se não houver evidência "
        "visual clara, responda 'inconclusiva'; não procure partículas para confirmar a classe.",
        "Descreva observações visuais e limitações sem alterar essa classe.",
    ]
    return "\n".join(lines)


system_prompt = SYSTEM_PROMPT

__all__ = ["SYSTEM_PROMPT", "build_prompt", "build_visual_prompt", "system_prompt"]

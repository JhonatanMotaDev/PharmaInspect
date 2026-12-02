"""Estado do relatório VLM entre reexecuções da interface.

Mantém a lógica fora do Streamlit para que ``st.session_state`` (ou um
``dict`` nos testes) guarde o último relatório e a API só seja chamada quando
o usuário pedir explicitamente.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, MutableMapping
from typing import Any

from PIL import Image

STATE_KEY = "vlm_report"


def review_key(image: Image.Image, model: str, context: str = "") -> str:
    """Identifica tudo o que é enviado ao VLM.

    Args:
        image (Image.Image): Frame representativo da inspeção atual.
        model (str): Identificador do modelo VLM.
        context (str): Texto do resultado YOLO enviado junto, ou ``""``.

    Returns:
        str: Hash SHA-256 de pixels, tamanho, modo, modelo e contexto.

    Note:
        Com contexto, mudar limiar ou agregação muda a chave e exige novo
        clique; sem contexto, o relatório só depende da imagem.
    """
    digest = hashlib.sha256()
    digest.update(f"{model}|{image.mode}|{image.size}|{context}".encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


def resolve_report(
    state: MutableMapping[str, Any],
    key: str,
    requested: bool,
    client_factory: Callable[[], Any],
    image: Any,
    result: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Devolve o relatório da inspeção atual, chamando o VLM só se pedido.

    Args:
        state (MutableMapping[str, Any]): ``st.session_state`` ou equivalente.
        key (str): Chave da inspeção atual (``review_key``).
        requested (bool): Se o usuário clicou no botão nesta execução.
        client_factory (Callable[[], Any]): Cria o cliente com ``describe``.
        image (Any): Frame enviado ao VLM.
        result (Mapping[str, Any]): Resultado do YOLO, apenas lido.

    Returns:
        dict[str, Any] | None: ``{"key", "status": "ok", ...}`` ou
            ``{"key", "status": "error", "error"}``; ``None`` se nada foi
            solicitado para esta inspeção.

    Note:
        Erros também ficam guardados: reexecuções não repetem a chamada, e
        uma nova tentativa exige outro clique.
    """
    if requested:
        try:
            description = client_factory().describe(image, result)
            report = {"status": "ok", **description}
        except Exception as exc:
            report = {"status": "error", "error": str(exc)}
        report["key"] = key
        state[STATE_KEY] = report
    report = state.get(STATE_KEY)
    if report and report.get("key") == key:
        return report
    return None


__all__ = ["STATE_KEY", "resolve_report", "review_key"]

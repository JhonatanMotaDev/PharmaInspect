"""Cliente VLM opcional, desativado por padrão.

O único adaptador implementado usa o OpenRouter pela API compatível com a
OpenAI. A resposta é texto auxiliar: ``describe`` nunca altera a classe, os
escores ou a agregação produzidos pelo YOLO.
"""

from __future__ import annotations

import base64
import io
import os
from collections.abc import Mapping
from typing import Any, Protocol

import numpy as np
from PIL import Image

from .prompts import SYSTEM_PROMPT, build_prompt, build_visual_prompt

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_TIMEOUT_S = 60.0


class VLMClient(Protocol):
    """Contrato mínimo de um cliente de VLM via API."""

    def describe(self, image: Any, result: Mapping[str, Any]) -> dict[str, Any]:
        """Descreve a imagem e o resultado estruturado do classificador."""


class VLMError(RuntimeError):
    """Falha da chamada ao VLM; a decisão do YOLO permanece válida."""


def encode_image(image: Any) -> tuple[str, tuple[int, int]]:
    """Converte a imagem em data URL PNG sem redimensionar nem recortar.

    Args:
        image (Any): ``PIL.Image.Image`` (fluxo atual do app) ou array NumPy.

    Returns:
        tuple[str, tuple[int, int]]: Data URL ``image/png`` em base64 e o
            tamanho ``(largura, altura)`` enviado.

    Raises:
        VLMError: Se o tipo da imagem não for suportado.

    Note:
        PNG é sem perdas: a compressão não cria artefatos que o VLM possa
        confundir com partículas. A imagem de entrada não é modificada.
    """
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    if not isinstance(image, Image.Image):
        raise VLMError(f"Tipo de imagem não suportado pelo VLM: {type(image).__name__}")
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    payload = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{payload}", image.size


class OpenRouterClient:
    """Adaptador do OpenRouter (ex.: NVIDIA Nemotron VL) via SDK ``openai``."""

    provider = "openrouter"

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = OPENROUTER_BASE_URL,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        share_yolo_result: bool = False,
        sdk_client: Any = None,
    ) -> None:
        """Configura o cliente sem fazer nenhuma chamada de rede.

        Args:
            model (str): Identificador do modelo no OpenRouter.
            api_key (str): Chave lida da variável de ambiente configurada.
            base_url (str): URL base da API compatível com a OpenAI.
            timeout_s (float): Tempo limite por requisição, em segundos.
            share_yolo_result (bool): Se envia o resultado do YOLO como
                hipótese a verificar (``build_prompt``).
            sdk_client (Any): Cliente injetado nos testes; ``None`` cria um
                ``openai.OpenAI``.
        """
        self.model = model
        self.base_url = base_url
        self.timeout_s = float(timeout_s)
        self.share_yolo_result = bool(share_yolo_result)
        if sdk_client is None:
            from openai import OpenAI

            # max_retries=0: falhas são exibidas, nunca repetidas automaticamente.
            sdk_client = OpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=self.timeout_s,
                max_retries=0,
            )
        self._sdk = sdk_client

    def describe(self, image: Any, result: Mapping[str, Any]) -> dict[str, Any]:
        """Envia um frame ao modelo e devolve o relatório visual em texto.

        Args:
            image (Any): Frame representativo da sequência.
            result (Mapping[str, Any]): Resultado do YOLO, apenas lido. Sem
                ``share_yolo_result`` só o número de frames é enviado; com ele,
                o resultado segue depois da imagem como hipótese a verificar.

        Returns:
            dict[str, Any]: ``text``, ``provider``, ``model``, ``image_size``,
                ``frame_index``, ``frames_total`` e ``yolo_context_shared``.

        Raises:
            VLMError: Em falha de autenticação, limite de requisições,
                timeout, indisponibilidade ou resposta vazia/inválida.
        """
        import openai

        frames_total = int(result.get("frames", 1) or 1)
        data_url, size = encode_image(image)
        content: list[dict[str, Any]] = [
            {"type": "text", "text": build_visual_prompt(frames_total)},
            {"type": "image_url", "image_url": {"url": data_url}},
        ]
        if self.share_yolo_result:
            content.append({"type": "text", "text": build_prompt(result)})
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ]
        try:
            response = self._sdk.chat.completions.create(model=self.model, messages=messages)
        except openai.AuthenticationError as exc:
            raise VLMError(
                "Falha de autenticação no OpenRouter (401): verifique a chave de API."
            ) from exc
        except openai.PermissionDeniedError as exc:
            raise VLMError(f"Acesso negado pelo OpenRouter (403): {exc.message}") from exc
        except openai.RateLimitError as exc:
            raise VLMError(
                "Limite de requisições do OpenRouter atingido (429). "
                "Aguarde e solicite novamente."
            ) from exc
        except openai.APITimeoutError as exc:
            raise VLMError(f"Tempo limite de {self.timeout_s:g} s excedido.") from exc
        except openai.APIConnectionError as exc:
            raise VLMError(f"Não foi possível conectar ao OpenRouter: {exc}") from exc
        except openai.APIStatusError as exc:
            if exc.status_code >= 500:
                raise VLMError(
                    f"Modelo ou provedor indisponível ({exc.status_code})."
                ) from exc
            raise VLMError(f"Erro da API do OpenRouter ({exc.status_code}): {exc.message}") from exc
        except openai.OpenAIError as exc:
            raise VLMError(f"Falha na chamada ao OpenRouter: {exc}") from exc

        return {
            "text": _extract_text(response),
            "provider": self.provider,
            "model": getattr(response, "model", None) or self.model,
            "image_size": list(size),
            "frame_index": 1,
            "frames_total": frames_total,
            "yolo_context_shared": self.share_yolo_result,
        }


def _extract_text(response: Any) -> str:
    """Extrai o texto da primeira escolha, rejeitando respostas vazias.

    Args:
        response (Any): Objeto ``ChatCompletion`` devolvido pelo SDK.

    Returns:
        str: Texto do modelo sem espaços nas bordas.

    Raises:
        VLMError: Se não houver escolha, conteúdo textual ou se o corpo
            trouxer um erro do provedor.
    """
    choices = getattr(response, "choices", None)
    if not choices:
        error = getattr(response, "error", None)
        detail = f": {error}" if error else ""
        raise VLMError(f"Resposta inválida do VLM, sem conteúdo{detail}.")
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    if not isinstance(content, str) or not content.strip():
        raise VLMError("Resposta vazia do VLM.")
    return content.strip()


def build_client(config: Mapping[str, Any]) -> VLMClient | None:
    """Cria um cliente quando o VLM estiver explicitamente habilitado.

    Args:
        config (Mapping[str, Any]): Configuração carregada do YAML.

    Returns:
        VLMClient | None: ``None`` quando ``vlm.enabled`` for falso.

    Raises:
        RuntimeError: Se o VLM estiver habilitado sem provedor suportado, sem
            modelo ou sem a variável de ambiente com a chave de API.

    Note:
        Construir o cliente não faz chamada de rede.
    """
    settings = config.get("vlm") or {}
    if not settings.get("enabled", False):
        return None

    provider = settings.get("provider")
    if not provider:
        raise RuntimeError("vlm.enabled requires vlm.provider")
    api_key_env = settings.get("api_key_env")
    api_key = os.environ.get(str(api_key_env)) if api_key_env else None
    if not api_key:
        raise RuntimeError(f"VLM API key is missing in environment variable {api_key_env!r}")
    if provider != "openrouter":
        raise RuntimeError(
            f"No VLM adapter implemented for provider {provider!r}. "
            "Supported providers: 'openrouter'."
        )
    if not settings.get("model"):
        raise RuntimeError("vlm.provider 'openrouter' requires vlm.model")
    return OpenRouterClient(
        model=str(settings["model"]),
        api_key=api_key,
        base_url=str(settings.get("base_url") or OPENROUTER_BASE_URL),
        timeout_s=float(settings.get("timeout_s") or DEFAULT_TIMEOUT_S),
        share_yolo_result=bool(settings.get("share_yolo_result", False)),
    )


__all__ = ["OpenRouterClient", "VLMClient", "VLMError", "build_client", "encode_image"]

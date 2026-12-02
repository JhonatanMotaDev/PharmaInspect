"""Testes do adaptador OpenRouter e do relatório VLM; nenhuma chamada real."""

from __future__ import annotations

import base64
import copy
import io
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import openai
import pytest
from PIL import Image

from pharma_inspect.vlm import OpenRouterClient, VLMError, build_client
from pharma_inspect.vlm.client import encode_image
from pharma_inspect.vlm.prompts import SYSTEM_PROMPT, build_prompt, build_visual_prompt
from pharma_inspect.vlm.review import STATE_KEY, resolve_report, review_key

try:
    import httpx2 as httpx
except ImportError:  # SDKs openai mais antigos usam httpx
    import httpx

ROOT = Path(__file__).resolve().parents[1]
URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "nvidia/nemotron-3.5-super-vl:free"
CONFIG = {
    "vlm": {
        "enabled": True,
        "provider": "openrouter",
        "model": MODEL,
        "api_key_env": "OPENROUTER_API_KEY",
        "base_url": "https://openrouter.ai/api/v1",
        "timeout_s": 12,
    }
}
YOLO_RESULT = {
    "decision": {"label": "Contaminated", "probability": 0.91, "threshold": 0.5},
    "final_scores": [0.09, 0.91],
    "code": 1,
    "frames": 12,
    "strategy": "mean",
}


def status_error(cls: type, status: int) -> Exception:
    """Cria uma exceção HTTP do SDK com resposta sintética."""
    response = httpx.Response(status, request=httpx.Request("POST", URL))
    return cls("erro sintético", response=response, body=None)


class FakeCompletions:
    """Imita ``chat.completions`` registrando chamadas."""

    def __init__(self, outcome: object) -> None:
        self.outcome = outcome
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> object:
        """Registra a chamada e devolve a resposta ou lança a exceção."""
        self.calls.append(kwargs)
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def fake_sdk(outcome: object) -> SimpleNamespace:
    """Cliente SDK sintético com ``chat.completions.create``."""
    return SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions(outcome)))


def completion(content: object) -> SimpleNamespace:
    """Resposta ``ChatCompletion`` mínima com uma escolha."""
    message = SimpleNamespace(content=content)
    return SimpleNamespace(model=MODEL, choices=[SimpleNamespace(message=message)])


def make_client(outcome: object) -> OpenRouterClient:
    """Cliente OpenRouter com SDK falso."""
    return OpenRouterClient(model=MODEL, api_key="test", sdk_client=fake_sdk(outcome))


def frame() -> Image.Image:
    """Frame com a proporção do ResiDual (1600x768)."""
    return Image.new("RGB", (1600, 768), (40, 80, 120))


def test_build_client_creates_openrouter_client(monkeypatch):
    """Usa modelo, URL, timeout da config e desliga retentativas automáticas."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    client = build_client(CONFIG)
    assert isinstance(client, OpenRouterClient)
    assert client.model == MODEL
    assert client.timeout_s == 12
    assert str(client._sdk.base_url).rstrip("/") == "https://openrouter.ai/api/v1"
    assert client._sdk.max_retries == 0
    assert client._sdk.api_key == "sk-test"


def test_build_client_requires_api_key_env(monkeypatch):
    """Falha explicitamente sem a variável de ambiente."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        build_client(CONFIG)


def test_build_client_rejects_unknown_provider(monkeypatch):
    """Provedor sem adaptador continua gerando erro explícito."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    with pytest.raises(RuntimeError, match="No VLM adapter"):
        build_client({"vlm": {**CONFIG["vlm"], "provider": "other"}})


def test_describe_sends_png_image_and_returns_text():
    """Envia o frame inteiro como PNG multimodal e devolve o texto."""
    client = make_client(completion("  1. Resumo: frasco visível.  "))
    image = frame()
    original = image.tobytes()
    report = client.describe(image, YOLO_RESULT)

    assert report["text"] == "1. Resumo: frasco visível."
    assert report["model"] == MODEL
    assert report["image_size"] == [1600, 768]
    assert (report["frame_index"], report["frames_total"]) == (1, 12)
    assert image.tobytes() == original

    call = client._sdk.chat.completions.calls[0]
    assert call["model"] == MODEL
    system, user = call["messages"]
    assert system == {"role": "system", "content": SYSTEM_PROMPT}
    text_part, image_part = user["content"]
    assert text_part == {"type": "text", "text": build_visual_prompt(12)}
    url = image_part["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    sent = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert sent.size == (1600, 768)
    assert sent.tobytes() == original


def test_prompt_does_not_leak_yolo_decision_by_default():
    """Sem ``share_yolo_result``, o VLM não recebe a classe do YOLO."""
    client = make_client(completion("ok"))
    report = client.describe(frame(), YOLO_RESULT)
    parts = client._sdk.chat.completions.calls[0]["messages"][1]["content"]
    assert [part["type"] for part in parts] == ["text", "image_url"]
    assert "Contaminated" not in parts[0]["text"] and "0.91" not in parts[0]["text"]
    assert "frame 1 de 12" in parts[0]["text"]
    assert report["yolo_context_shared"] is False


def test_describe_shares_yolo_result_after_image_when_enabled():
    """Com a opção ativa, o resultado vai depois da imagem como hipótese."""
    sdk = fake_sdk(completion("6. Compatibilidade: inconclusiva."))
    client = OpenRouterClient(model=MODEL, api_key="t", share_yolo_result=True, sdk_client=sdk)
    result = {**copy.deepcopy(YOLO_RESULT), "frame_scores": np.array([[0.3, 0.7], [0.1, 0.9]])}
    snapshot = copy.deepcopy(result)

    report = client.describe(frame(), result)

    parts = sdk.chat.completions.calls[0]["messages"][1]["content"]
    assert [part["type"] for part in parts] == ["text", "image_url", "text"]
    context = parts[2]["text"]
    assert context == build_prompt(result)
    assert "classe da sequência: Contaminated" in context
    assert "score Contaminated deste frame (frame 1): 0.7000" in context
    assert "inconclusiva" in context and "pode discordar" in context
    assert report["yolo_context_shared"] is True
    assert result["decision"] == snapshot["decision"]
    assert np.array_equal(result["frame_scores"], snapshot["frame_scores"])


def test_build_prompt_accepts_numpy_scores_from_pipeline():
    """Regressão: no app, ``final_scores`` e ``frame_scores`` são ``np.ndarray``."""
    result = {
        **YOLO_RESULT,
        "final_scores": np.array([0.09, 0.91], dtype=np.float32),
        "frame_scores": np.array([[0.3, 0.7], [0.1, 0.9]], dtype=np.float32),
    }
    prompt = build_prompt(result)
    assert "score Contaminated: 0.9100" in prompt
    assert "score Contaminated deste frame (frame 1): 0.7000" in prompt
    review_key(frame(), MODEL, prompt)


def test_build_client_reads_share_yolo_result(monkeypatch):
    """A opção vem da config e é falsa quando ausente."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    assert build_client(CONFIG).share_yolo_result is False
    enabled = {"vlm": {**CONFIG["vlm"], "share_yolo_result": True}}
    assert build_client(enabled).share_yolo_result is True


def test_review_key_changes_with_shared_context():
    """Com contexto, mudar o resultado YOLO invalida o relatório guardado."""
    image = frame()
    other = {**YOLO_RESULT, "decision": {**YOLO_RESULT["decision"], "threshold": 0.8}}
    assert review_key(image, MODEL) == review_key(image, MODEL, "")
    assert review_key(image, MODEL, build_prompt(YOLO_RESULT)) != review_key(
        image, MODEL, build_prompt(other)
    )


def test_encode_image_accepts_numpy_and_rejects_other_types():
    """Aceita array RGB e rejeita tipos desconhecidos."""
    _, size = encode_image(np.zeros((10, 20, 3), dtype=np.uint8))
    assert size == (20, 10)
    with pytest.raises(VLMError):
        encode_image("frame.png")


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (status_error(openai.AuthenticationError, 401), "autenticação"),
        (status_error(openai.RateLimitError, 429), "Limite de requisições"),
        (status_error(openai.InternalServerError, 503), "indisponível"),
        (openai.APITimeoutError(request=httpx.Request("POST", URL)), "Tempo limite"),
        (openai.APIConnectionError(request=httpx.Request("POST", URL)), "conectar"),
    ],
)
def test_describe_maps_api_errors_without_retry(error, message):
    """Cada falha vira ``VLMError`` legível após uma única tentativa."""
    client = make_client(error)
    with pytest.raises(VLMError, match=message):
        client.describe(frame(), YOLO_RESULT)
    assert len(client._sdk.chat.completions.calls) == 1


@pytest.mark.parametrize(
    "response",
    [
        completion(""),
        completion("   "),
        completion(None),
        SimpleNamespace(model=MODEL, choices=[]),
        SimpleNamespace(model=MODEL, choices=None, error={"code": 502}),
    ],
)
def test_describe_rejects_empty_or_invalid_response(response):
    """Resposta vazia ou sem escolhas não vira relatório."""
    with pytest.raises(VLMError, match="Resposta"):
        make_client(response).describe(frame(), YOLO_RESULT)


def test_review_does_not_call_api_without_request():
    """Sem clique, a fábrica do cliente nunca é chamada."""
    state: dict[str, object] = {}

    def factory() -> None:
        raise AssertionError("API chamada sem solicitação")

    key = review_key(frame(), MODEL)
    assert resolve_report(state, key, False, factory, frame(), YOLO_RESULT) is None
    assert state == {}


def test_review_persists_report_across_reruns_and_preserves_yolo():
    """Uma chamada por clique; reexecuções reutilizam o relatório."""
    state: dict[str, object] = {}
    client = make_client(completion("relatório"))
    result = copy.deepcopy(YOLO_RESULT)
    key = review_key(frame(), MODEL)

    first = resolve_report(state, key, True, lambda: client, frame(), result)
    rerun = resolve_report(state, key, False, lambda: client, frame(), result)

    assert first["status"] == "ok" and first["text"] == "relatório"
    assert rerun is first
    assert len(client._sdk.chat.completions.calls) == 1
    assert result == YOLO_RESULT
    assert not {"decision", "final_scores", "code", "label"} & set(first)


def test_review_ignores_report_of_another_inspection():
    """Trocar a imagem não exibe o relatório da inspeção anterior."""
    state: dict[str, object] = {}
    client = make_client(completion("relatório"))
    resolve_report(state, review_key(frame(), MODEL), True, lambda: client, frame(), YOLO_RESULT)
    other = Image.new("RGB", (1600, 768), (0, 0, 0))
    assert resolve_report(state, review_key(other, MODEL), False, lambda: client, other, YOLO_RESULT) is None


def test_review_stores_error_without_retrying():
    """A falha é guardada e não é repetida nas reexecuções."""
    state: dict[str, object] = {}
    client = make_client(status_error(openai.RateLimitError, 429))
    key = review_key(frame(), MODEL)
    report = resolve_report(state, key, True, lambda: client, frame(), YOLO_RESULT)
    resolve_report(state, key, False, lambda: client, frame(), YOLO_RESULT)
    assert report["status"] == "error" and "429" in report["error"]
    assert state[STATE_KEY] is report
    assert len(client._sdk.chat.completions.calls) == 1


def render_review_page() -> None:
    """Script do AppTest: renderiza só a seção VLM do app com dados fixos."""
    import app
    import numpy as np
    from PIL import Image

    config = {
        "vlm": {
            "enabled": True,
            "provider": "openrouter",
            "model": "m",
            "share_yolo_result": True,
        }
    }
    result = {
        "decision": {"label": "Contaminated", "probability": 0.91, "threshold": 0.5},
        "final_scores": np.array([0.09, 0.91], dtype=np.float32),
        "frame_scores": np.array([[0.2, 0.8], [0.0, 1.0]], dtype=np.float32),
        "code": 1,
        "frames": 12,
        "strategy": "mean",
    }
    summary = {"frames_contaminated": 11, "desvio": 0.05}
    app.render_vlm(config, Image.new("RGB", (16, 8)), result, summary)


def test_streamlit_calls_vlm_only_on_click_and_keeps_report(monkeypatch):
    """No app, a API só é chamada no clique e o relatório sobrevive a reruns."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.syspath_prepend(str(ROOT))
    import app

    client = make_client(completion("Relatório **auxiliar**"))
    monkeypatch.setattr(app, "build_client", lambda config: client)
    calls = client._sdk.chat.completions.calls

    page = AppTest.from_function(render_review_page).run()
    assert not page.exception
    assert calls == []
    table = page.dataframe[0].value
    assert "Contaminated" in table["Valor"].tolist()
    assert "0.9100" in table["Valor"].tolist()

    page.button[0].click().run()
    assert len(calls) == 1
    assert any("Relatório **auxiliar**" in item.value for item in page.markdown)

    page.run()
    assert len(calls) == 1
    assert any("Relatório **auxiliar**" in item.value for item in page.markdown)
    assert "Contaminated" in page.dataframe[0].value["Valor"].tolist()
    sys.modules.pop("app", None)

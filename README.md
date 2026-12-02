# PharmaInspect

Protótipo acadêmico de inspeção visual de frascos farmacêuticos. O sistema classifica cada imagem como `Clean` ou `Contaminated` com **YOLO11-cls**, agrega os frames de uma sequência em uma decisão por frasco e apresenta o resultado em uma interface Streamlit.

## Início rápido (sem dataset e sem treino)

O repositório já traz um checkpoint provisório (`artifacts/yolo/yolo11n-cls.pt`) e 4 sequências de demonstração (`data_samples/`), então a aplicação roda logo após instalar as dependências:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                # 50 testes, sem rede e sem GPU
python scripts/run_demo.py         # pipeline nas amostras -> docs/results/demo_samples.json
streamlit run app.py               # interface em http://localhost:8501
```

Na interface, escolha **Amostra de demonstração** (ou envie seus próprios frames), ajuste limiar, agregação, máximo de frames e mapa de ativação na barra lateral. O relatório técnico completo está em [`docs/relatorio_tecnico/relatorio.pdf`](docs/relatorio_tecnico/relatorio.pdf).

> **Checkpoint provisório.** O peso versionado foi treinado no split antigo, que tem frames quase idênticos entre treino e teste. Ele serve para demonstrar a aplicação; suas métricas de teste estão infladas e não medem generalização. O retreino no dataset deduplicado é o próximo passo (seção *Treino e avaliação em GPU externa*).

## O que o projeto faz

- Classifica frames em alta resolução (1280×1280) com `YOLO11n-cls`.
- Preserva a proporção original com letterbox; não distorce o frasco. O canvas já letterboxado é enviado ao YOLO, porque o transform padrão de classificação do Ultralytics recortaria as laterais do frame 1600×768. Essa é a geometria oficial de inferência; o treino usa o transform padrão do Ultralytics e a diferença está declarada em [`agents/VALIDAÇÃO.md`](agents/VALIDAÇÃO.md).
- Agrupa previsões por sequência (`mean`, `median`, `max` ou `vote`) e aplica um limiar configurável ao escore de `Contaminated`.
- Mostra classe, escore, estatísticas por frame, gráficos, matriz de confusão e um mapa de ativação opcional.
- Gera, sob demanda, um relatório de revisão com análise visual auxiliar do NVIDIA Nemotron 3.5 Super VL (via OpenRouter), desativado por padrão; a decisão oficial é sempre do classificador visual.

## Dataset

Usamos o **ResiDual** ([página oficial](https://ditto.ing.unimore.it/residual/)), conjunto de sequências de frascos com líquido farmacêutico publicado por AImageLab/Unimore no ICPR 2024. O download exige cadastro na página oficial. A licença é [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); o uso é acadêmico e não comercial.

Publicação de referência: Rosati et al., *Identifying Impurities in Liquids of Pharmaceutical Vials*, [DOI 10.1007/978-3-031-78447-7_18](https://doi.org/10.1007/978-3-031-78447-7_18).

Cada diretório de sequência contém frames do mesmo frasco. Os cinco rótulos originais são binarizados:

| Rótulo original | Classe usada | Código |
|---|---|---:|
| `Clean` | `Clean` | 0 |
| `Glass`, `Plastic`, `Rubber`, `Sand` | `Contaminated` | 1 |

A auditoria encontrou frames quase idênticos em sequências **diferentes**, então a divisão original por diretório não garantia independência. O dataset oficial agora é o deduplicado: 730 sequências são fundidas em 493 clusters visuais, divididos por cluster (seed 42, 70/15/15) em 344 treino, 73 validação e 76 teste. Nenhum par com RMS<2 atravessa splits. O teste oficial tem apenas 6 clusters `Clean` e 70 `Contaminated`; o baseline majoritário é 92,1%. Protocolo, hashes e métricas completas estão em [`agents/VALIDAÇÃO.md`](agents/VALIDAÇÃO.md) e em `data/dedup/MANIFEST.YAML`; a inspeção original está em [`agents/AUDITORIA_DATASET.md`](agents/AUDITORIA_DATASET.md).

> `data/` e `.venv/` são locais e não devem acompanhar o repositório. Coloque o dataset em `data/raw/ResiDual_Dataset` e gere o manifesto antes de executar o projeto.

## Requisitos

- Python 3.11 ou superior (testado em 3.14.4, Linux, CPU).
- Dependências com versões fixadas em `requirements.txt`: `ultralytics==8.4.218`, PyTorch 2.15, torchvision 0.29, Pillow, NumPy, PyYAML, Streamlit, `openai` (cliente do OpenRouter, usado só pelo VLM opcional) e pytest. No Linux, o `pip` instala o PyTorch com CUDA por padrão; para uma instalação só de CPU, menor, use `pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu` antes do `requirements.txt`.

## Instalação

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Como rodar

### 1. Preparar os dados (opcional: só para avaliar ou treinar no dataset completo)

```bash
python scripts/build_manifest.py
python scripts/build_dedup_dataset.py
```

O primeiro comando gera `data/processed/residual_manifest.json`. O segundo produz o dataset oficial em `data/dedup/`: `MANIFEST.YAML` com hashes e métricas, `manifest.json` compatível com o pipeline, `data.yaml` e `{train,val,test}/{Clean,Contaminated}/` por links simbólicos. Os arquivos brutos não são alterados. Para restringir o agrupamento, use `--rms-threshold`; a nova execução substitui apenas uma saída gerada pelo próprio script.

### 2. Abrir a interface

```bash
streamlit run app.py
```

A interface lê `artifacts/yolo_reports/test_1280.json`, configurável em `evaluation.report_name`, e exibe junto o aviso de `evaluation.report_warning`. O checkpoint em `artifacts/yolo/yolo11n-cls.pt` é o modelo provisório: ele foi avaliado no dataset vazado e não deve ser usado como resultado oficial. Treino e avaliação do dataset oficial são executados em GPU externa (Colab/Kaggle); veja a seção seguinte.

### 3. Rodar os testes

```bash
python -m pytest -q
```

Os testes do VLM usam um SDK simulado e nunca chamam a API.

### 4. Relatório de revisão com VLM (opcional)

O VLM gera um texto auxiliar sobre **um frame** da sequência (o primeiro enviado), para apoiar a revisão humana do resultado do YOLO. Ele nunca altera a classe, os escores ou a agregação.

Com `vlm.share_yolo_result: true`, o resultado do YOLO (classe da sequência, escores, limiar, agregação e escore do frame enviado) vai depois da imagem como **hipótese a verificar**. O modelo descreve a imagem primeiro e acrescenta o item 6, *Compatibilidade com o resultado do YOLO*: `compatível`, `incompatível` ou `inconclusiva`, podendo discordar. Com `false`, a VLM descreve a imagem sem saber a decisão, o que evita que ela procure partículas para confirmar a classe. Compare os dois modos nas mesmas imagens.

1. Crie uma chave gratuita em [openrouter.ai/keys](https://openrouter.ai/keys) e exporte-a no terminal que vai rodar o Streamlit (nunca a coloque no repositório):

   ```bash
   # Linux / macOS (bash, zsh)
   export OPENROUTER_API_KEY="sk-or-..."
   ```

   ```powershell
   # Windows PowerShell (sessão atual)
   $env:OPENROUTER_API_KEY = "sk-or-..."
   # Windows, persistente (abra um novo terminal depois)
   setx OPENROUTER_API_KEY "sk-or-..."
   ```

   ```bat
   :: Windows cmd (sessão atual)
   set OPENROUTER_API_KEY=sk-or-...
   ```

2. Rode `streamlit run app.py`, escolha uma amostra ou envie as imagens e confira o resultado do YOLO.
3. Na barra lateral, ative **Habilitar relatório com VLM** (e, se quiser, desligue **Enviar resultado do YOLO como hipótese** para comparar os dois modos). Para deixar ligado por padrão, use `vlm.enabled: true` em `configs/default.yaml`.
4. Na seção **Relatório de revisão**, clique em **Gerar relatório de revisão com VLM**. Só então a API é chamada.

O relatório mostra em blocos separados: **A. Resultado do classificador YOLO** (classe, escores, limiar, agregação e estatísticas, copiados do pipeline) e **B. Análise visual auxiliar** (resumo visual, possíveis irregularidades, limitações da imagem, pontos para revisão humana e incertezas). O texto fica guardado em `st.session_state` enquanto o que foi enviado à VLM não mudar: trocar a imagem exige novo clique e, com `share_yolo_result: true`, mudar limiar ou agregação também, porque o resultado enviado mudou. Falhas (chave inválida, limite de requisições, timeout, modelo indisponível, resposta vazia) aparecem como erro, sem nova tentativa automática, e não afetam a classificação.

## Treino e avaliação em GPU externa

Monte o repositório e instale `requirements.txt`. O treino usa somente `data/dedup`; a avaliação também precisa de `data/raw` e do manifesto para reconstruir os clusters.

Na máquina que tem `data/raw`:

```bash
python scripts/build_manifest.py
python scripts/build_dedup_dataset.py
```

Copie `data/dedup` para a GPU junto com `data/raw` e `data/processed`. Rode **dois treinos**, mudando apenas a resolução:

```bash
python scripts/train_yolo.py --data data/dedup --imgsz 512 \
  --weights yolo11n-cls.pt \
  --output-weights artifacts/yolo/yolo11n-cls-512.pt --device cuda:0
python scripts/train_yolo.py --data data/dedup --imgsz 1280 \
  --weights yolo11n-cls.pt \
  --output-weights artifacts/yolo/yolo11n-cls-1280.pt --device cuda:0
```

Avalie no mesmo teste, com o mesmo limiar e agregação, escolhidos antes na validação:

```bash
python scripts/evaluate_yolo.py --weights artifacts/yolo/yolo11n-cls-1280.pt \
  --imgsz 1280 --device cuda:0 --output artifacts/yolo_reports/test.json
```

O Ultralytics baixa os pesos iniciais na primeira execução. Copie de volta o checkpoint e `artifacts/yolo_reports/test.json`. Depois, aponte `model.weights` para o novo checkpoint, troque `evaluation.report_name` para `test.json` e remova `evaluation.report_warning`. O protocolo completo de aceite está em [`agents/VALIDAÇÃO.md`](agents/VALIDAÇÃO.md).

## Configuração

| Chave | Padrão | Uso |
|---|---|---|
| `seed` | `42` | Reprodutibilidade da divisão e do treino. |
| `splits` | `0.7 / 0.15 / 0.15` | Proporção por cluster visual. |
| `data.manifest` | `data/dedup/manifest.json` | Manifesto oficial por cluster. |
| `data.dedup_manifest` | `data/dedup/MANIFEST.YAML` | Hashes, métricas e validação do dataset. |
| `data.yolo_dir` | `data/dedup` | Dataset YOLO-cls oficial. |
| `model.imgsz` | `1280` | Lado do canvas quadrado. |
| `training.epochs` / `batch_size` | `50` / `8` | Parâmetros do treino externo. |
| `inference.threshold` | `0.5` | Limiar aplicado ao escore de `Contaminated`; escolher em validação. |
| `inference.aggregation` | `mean` | Agregação dos frames da sequência; escolher em validação. |
| `inference.preprocessing` | `letterbox` | Geometria registrada no relatório de avaliação. |
| `inference.max_frames` | `null` | Sem truncamento: avalia todos os frames do cluster. |
| `evaluation.report_name` | `test_1280.json` | Nome do relatório lido pela interface. |
| `evaluation.report_warning` | texto | Aviso exibido junto das métricas (vazamento do split antigo). |
| `app.samples_dir` | `data_samples` | Sequências de demonstração listadas na interface. |
| `vlm.enabled` | `false` | Estado inicial da chave **Habilitar relatório com VLM**; nenhuma chamada de API sem clique. |
| `vlm.provider` | `openrouter` | Único adaptador implementado. |
| `vlm.model` | `nvidia/nemotron-3.5-super-vl:free` | Modelo multimodal no OpenRouter. |
| `vlm.api_key_env` | `OPENROUTER_API_KEY` | Variável de ambiente que guarda a chave. |
| `vlm.base_url` | `https://openrouter.ai/api/v1` | API compatível com a OpenAI. |
| `vlm.timeout_s` | `60` | Tempo limite por requisição, em segundos. |
| `vlm.share_yolo_result` | `true` | Estado inicial da chave que envia o resultado do YOLO como hipótese a verificar (item 6 do relatório); `false` = análise sem contexto. |

## Pré-processamento

Implementado em `src/pharma_inspect/yolo/inference.py` (`letterbox_preview`, `predict_probs`):

1. **Decodificação e conversão de cor**: cada arquivo é aberto com Pillow e convertido para RGB; arquivos que não decodificam geram erro por arquivo, sem derrubar a aplicação.
2. **Redimensionamento com proporção**: escala `s = min(1280/1600, 1280/768) = 0,8`, bilinear, para 1280×614. Nada é cortado nem distorcido.
3. **Letterbox**: a imagem é centralizada num canvas 1280×1280 cinza (114,114,114), com deslocamento vertical de 333 px. Sem isso, o transform padrão do Ultralytics (`Resize` + `CenterCrop`) cortaria as laterais do frasco.
4. **Normalização**: o Ultralytics converte o canvas em tensor CHW com intensidades em [0, 1].

## Representação gráfica e Computação Gráfica

- **Comparação original × entrada do modelo**, lado a lado, preservando a proporção dos dois painéis.
- **Mapeamento de coordenadas**: o mapa de ativação (grade 40×40 do último bloco) é recortado à região útil do canvas (descarta o padding) e remapeado por interpolação bilinear para 1600×768.
- **Mapa de calor** com paleta *jet* (azul = baixa ativação, vermelho = alta) e **composição por transparência** sobre a imagem (`alpha = 0,45`).
- **Gráficos e tabelas** do escore de `Contaminated` por frame, barra de confiança e matriz de confusão.

Equações e figuras estão no [relatório técnico](docs/relatorio_tecnico/relatorio.pdf).

## Tratamento de falhas

| Situação | Comportamento |
|---|---|
| Nenhuma imagem | Mensagem informativa; nada é executado. |
| Arquivo inválido ou corrompido | Erro por arquivo; os válidos seguem. Se nenhum for válido, para com mensagem. |
| Formato incompatível | O seletor aceita só PNG, JPG, JPEG, BMP, TIF e TIFF. |
| Checkpoint ou relatório ausente | Mensagem com a instrução para gerá-lo. |
| Falha na inferência ou no mapa de ativação | Exceção capturada e exibida; a aplicação continua. |
| VLM sem chave, 429, timeout ou resposta vazia | Erro no bloco do VLM; a decisão do YOLO permanece. |

Câmera não se aplica (a entrada é por arquivo). "Ausência de detecções" também não: é classificação, e toda sequência válida recebe uma classe.

## Resultados nas amostras de demonstração

`python scripts/run_demo.py` (8 frames por sequência, `mean`, limiar 0,5, CPU i7-1355U):

| Sequência | Esperado | Previsto | Escore `Contaminated` |
|---|---|---|---:|
| `Clean_002` | Clean | Clean | 0,427 |
| `Clean_065` | Clean | **Contaminated** (falso positivo) | 0,544 |
| `Glass_023` | Contaminated | Contaminated | 1,000 |
| `Plastic_005` | Contaminated | Contaminated | 1,000 |

3/4 corretas; latência média de ~200 ms por frame (~5 FPS). Os frascos contaminados saturam em 1,0, e os limpos ficam perto do limiar: o erro dominante é o falso alarme em frasco limpo. Use `python scripts/run_demo.py --figures docs/figures` para regenerar as figuras de comparação e ativação.

## Resultados no conjunto de teste (split antigo, com vazamento)

> **Não use como evidência de generalização.** Estes números foram medidos no split por diretório, em que 41 das 112 sequências de teste tinham frames quase idênticos a frames de treino/validação (ver [`agents/VALIDAÇÃO.md`](agents/VALIDAÇÃO.md)). O protocolo oficial é o dataset deduplicado em `data/dedup/`.

Checkpoint treinado em GPU externa e avaliado em CPU com `scripts/evaluate_yolo.py` (112 sequências de teste, 1.344 frames, `mean`, limiar 0,5, `imgsz` 1280). Os pesos e o relatório JSON não são versionados.

| Nível | Acurácia | Recall `Clean` | Recall `Contaminated` | Matriz `[[TN,FP],[FN,TP]]` |
|---|---|---|---|---|
| Sequência (n=112) | 100% (IC95% 96,7–100) | 100% (IC95% 86,2–100) | 100% (IC95% 95,8–100) | `[[24,0],[0,88]]` |
| Frame (n=1.344) | 98,5% (IC95% 97,7–99,2) | 93,1% (IC95% 90,6–95,6) | 100% | `[[268,20],[0,1056]]` |

- IC por sequência: Wilson. IC por frame: bootstrap reamostrando sequências inteiras (1.000 repetições, seed 42).
- Só há 24 sequências `Clean` no teste: "nenhum erro observado" não equivale a 100% de generalização.
- Em `imgsz` 512 a inferência piora (92,0% por sequência; recall `Clean` 62,5%), então 1280 é o tamanho correto. O `train_args` do checkpoint registra 512, divergência ainda não explicada.
- A latência foi medida com duas avaliações concorrentes em CPU e é apenas indicativa.

## Estrutura

```text
app.py                         interface Streamlit
configs/default.yaml           configuração do pipeline
requirements.txt               dependências com versões fixadas
artifacts/yolo/                checkpoint provisório (yolo11n-cls.pt)
artifacts/yolo_reports/        relatórios de teste em 1280 e 512 (split antigo)
data_samples/                  4 sequências de demonstração do ResiDual (8 frames cada)
docs/
├── relatorio_tecnico/         relatório técnico em LaTeX e PDF
├── figures/                   figuras geradas por scripts/run_demo.py
└── results/                   resultado da demonstração (JSON)
scripts/
├── run_demo.py                pipeline completo nas amostras de demonstração
├── build_manifest.py          manifesto por sequência a partir do dataset
├── build_dedup_dataset.py     dedup visual, split por cluster e MANIFEST.YAML
├── export_yolo_dataset.py     manifesto -> dataset YOLO-cls
├── train_yolo.py              treino Ultralytics (GPU externa)
├── run_official_pipeline.py   verifica, treina 512/1280, varre, congela e avalia
├── tune_validation.py         varredura de limiar/agregação no split de validação
├── evaluate_yolo.py           avaliação por frame e por sequência
└── verify_dataset.py          checagem de hashes e links do dataset oficial
src/pharma_inspect/
├── data.py                    manifesto, rótulos e divisão por sequência
├── evaluation.py              agregação, métricas e matriz de confusão
├── pipeline.py                contexto a partir de config + manifesto
├── visualization.py           composição e mapa de calor
├── yolo/                      dataset, inferência, explicação e treino
└── vlm/                       cliente OpenRouter, prompts e estado do relatório
tests/                         testes do fluxo
agents/                        escopo, decisões e auditoria do dataset
```

## Documentação

- [Relatório técnico (PDF)](docs/relatorio_tecnico/relatorio.pdf), com fonte em [`relatorio.tex`](docs/relatorio_tecnico/relatorio.tex) (`pdflatex relatorio.tex`, duas vezes)
- [Escopo do projeto](agents/ESCOPO.md)
- [Decisões de arquitetura](agents/DECISOES_ARQUITETURA.md)
- [Auditoria do dataset](agents/AUDITORIA_DATASET.md)
- [Validação e protocolo oficial](agents/VALIDAÇÃO.md)
- [Handoff para a equipe de treino](agents/TREINO_HANDOFF.md)

## Limitações

- O checkpoint versionado é provisório e foi avaliado no dataset vazado; não é evidência de generalização.
- O VLM ainda não passou pelo protocolo de casos (respostas corretas, incompletas, incorretas ou alucinadas); os testes atuais usam SDK simulado.
- O dataset deduplicado tem só 6 clusters `Clean` no teste: o baseline majoritário é 92,1% e o recall de `Clean` terá incerteza alta.
- O agrupamento é visual e heurístico (RMS<2 em miniatura), não uma identidade física de frasco.
- Treino e inferência usam geometrias diferentes (CenterCrop vs. letterbox); a diferença está declarada e deve ser tratada em experimento futuro.
- Escores softmax não são probabilidades calibradas. Limiar e agregação devem ser escolhidos em validação, nunca no teste.
- A decisão é binária: o projeto não identifica o material contaminante, não localiza partículas, não gera bounding boxes e não declara conformidade farmacêutica.
- O mapa de ativação é uma visualização associada: não usa gradientes, não é anotação de partícula e não prova causalidade.
- O VLM analisa só o primeiro frame, não a sequência inteira; o texto é gerado por modelo de linguagem, pode conter erros e não tem valor de decisão. O modelo gratuito do OpenRouter tem limite de requisições e disponibilidade variáveis, e a imagem é enviada a um serviço externo.

## Créditos

- **Dataset e artigo:** ResiDual, AImageLab/Unimore (ICPR 2024), licença CC BY-NC-SA 4.0. As imagens de `data_samples/` são do ResiDual, redistribuídas sem alteração para uso acadêmico não comercial, com esta atribuição.
- **Modelo:** Ultralytics YOLO11n-cls (AGPL-3.0), pesos iniciais pré-treinados em ImageNet.
- **VLM:** NVIDIA Nemotron 3.5 Super VL via OpenRouter.
- **Bibliotecas:** PyTorch, torchvision, NumPy, Pillow, PyYAML, Streamlit, `openai`, pytest.

## Uso de ferramentas de IA

Claude Code (Anthropic) foi usado como assistente de programação, revisão e documentação: módulos, scripts de avaliação e deduplicação, interface, testes, este README e o relatório técnico. O código foi executado e verificado com a suíte de testes, a interface e `scripts/run_demo.py`; os números citados vêm dos relatórios JSON gerados pelos scripts.

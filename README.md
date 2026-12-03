# Assistente de Campanhas Bancárias — Agente com RAG + modelo de ML (IA · UNOESC 2026/2)

**Grupo:** Alexsandro Krzjzaniack e Guilherme Amaral
**Dataset:** [Bank Marketing](https://www.kaggle.com/datasets/janiobachmann/bank-marketing-dataset) (o mesmo do Trabalho Prático anterior): 11.162 clientes de um banco português contatados por telefone; o alvo é se o cliente **aderiu ao depósito a prazo** (classificação binária).
**Motor de linguagem:** `gemini-3.5-flash-lite` (plano gratuito), em chamadas diretas `generate_content`, sem function calling automático e sem API de agentes.

O agente conversa sobre o dataset com números reais (calculados com pandas), faz previsões com o MLP treinado pelo grupo (classe + probabilidade), confere cada previsão contra clientes reais semelhantes e verifica, no código, se todo número da resposta está no contexto recuperado.

```
usuário → página de chat (static/index.html) → Flask (app.py) → agente.py
   ├─1─ INTERPRETAR  (Gemini → JSON)  intenção + atributos citados + consulta (coluna, grupo, filtro) + busca reescrita
   ├─2─ RECUPERAR    (código)         RAG TF-IDF em conhecimento/ + fatos gerados do CSV + estatísticas exatas (pandas)
   ├─3─ PREVER       (código)         falta algum dado? → valida (erro/alerta) → para_o_modelo() → MLP .joblib
   │                                  → probabilidade → 15 clientes reais semelhantes
   ├─4─ GERAR        (Gemini)         resposta usando SÓ o CONTEXTO das etapas 2 e 3
   └─5─ VERIFICAR    (código)         todo número da resposta está no CONTEXTO? se não, refaz 1 vez ou avisa
```

## Arquivos

| Arquivo | Papel |
|---|---|
| `treinar.py` | gera `dados/dataset_legivel.csv` a partir do CSV do Kaggle e treina o modelo (GridSearchCV) |
| `dados/bank_original.csv` | CSV original do Kaggle (o mesmo do trabalho anterior) |
| `dados/dataset_legivel.csv` | dataset limpo e legível, em português (usado pelas estatísticas, RAG e casos semelhantes) |
| `modelo/modelo.joblib` | Pipeline completo: `ColumnTransformer` (StandardScaler + OneHotEncoder) + `MLPClassifier` |
| `modelo/metricas.json` | métricas reais de teste (acurácia, F1, AUC, precisão, sensibilidade, especificidade, matriz de confusão) |
| `modelo/amostra_conferencia.json` | 5 entradas legíveis + classe e probabilidade do treino, para conferir a ponte |
| `ferramentas.py` | dados e modelo: validação, ponte `para_o_modelo()`, previsão, casos semelhantes, estatísticas, fatos |
| `agente.py` | o pipeline de 5 etapas |
| `recuperacao.py` | busca TF-IDF (unigramas + bigramas, sem acento) na base de conhecimento |
| `conhecimento/analise_bank_marketing.md` | análise do trabalho anterior, dividida em trechos curtos |
| `prompts/` | instruções da interpretação (JSON) e da resposta |
| `static/index.html` | página de chat (mostra 🔧 as etapas de cada resposta) |
| `testar_sem_api.py` | testes automáticos sem gastar cota do Gemini |
| `conferir.py` | gabarito (estatísticas e previsões) a partir do CSV e do modelo do repositório |
| `comparar_sem_rag.py` | as mesmas 5 perguntas com e sem RAG (relatório e demonstração) |
| `Dockerfile` | imagem do app (gunicorn + Flask) |
| `deploy/instalar_vm.sh`, `deploy/Caddyfile` | publicação na VM do Google Compute Engine, com HTTPS no domínio próprio |

## O modelo

- **Algoritmo:** MLP (o mesmo escolhido no trabalho anterior), com a **mesma grade** do GridSearchCV (48 combinações: camadas ocultas, ativação, alpha), validação cruzada estratificada de 5 dobras, AUC como métrica de seleção, split 80/20 estratificado, `random_state=42`.
- **Melhor configuração:** 1 camada oculta de 100 neurônios, `relu`, `alpha=0.001`.
- **8 atributos** (o enunciado permite até 8 quando o dataset tem mais): `idade`, `saldo`, `contatos_campanha`, `dia_contato`, `financiamento_imobiliario`, `tipo_contato`, `mes_contato`, `resultado_campanha_anterior`. O subconjunto foi escolhido **só por validação cruzada** (sem olhar o teste), comparando cinco combinações a partir da importância por permutação do modelo com todos os atributos. `duration` continua fora (vazamento de dados, como no trabalho anterior).
- **Resultados no teste (2.233 clientes):**

| Modelo | AUC | Acurácia | Precisão | Sensibilidade | Especificidade | F1 |
|---|---|---|---|---|---|---|
| **MLP, 8 atributos (este agente)** | **0,7854** | 0,7331 | 0,7895 | 0,5955 | 0,8570 | 0,6789 |
| Regressão logística, mesmos 8 atributos | 0,7513 | 0,6928 | 0,7422 | 0,5388 | 0,8315 | 0,6243 |
| MLP do trabalho anterior, 16 atributos | 0,7710 | 0,7143 | 0,7414 | 0,6096 | 0,8085 | 0,6691 |

## Como rodar localmente

Python 3.13 (o mesmo do treino; o `.python-version` fixa a versão).

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python treinar.py            # opcional: regenera dataset legível, modelo e métricas (~1-2 min)
python testar_sem_api.py     # testes sem Gemini (termina com "TODOS OS TESTES PASSARAM")
python conferir.py           # gabarito
cp .env.example .env         # e coloque GEMINI_API_KEY=... (o .env não vai para o GitHub)
python app.py                # http://localhost:5000
```

## Publicação (VM no Google Compute Engine)

**Link:** https://ia.krzjzaniack.com.br (rota leve: `/saude`)

O app roda numa VM do Google Compute Engine com IP estático; o domínio `ia.krzjzaniack.com.br` aponta para esse IP (registro A no Registro.br). Na VM há dois contêineres Docker na mesma rede:

```
navegador ──HTTPS──▶ ia-caddy (Caddy: portas 80/443, certificado Let's Encrypt automático)
                         └──▶ ia-app (gunicorn + Flask, porta 8080, 1 worker e 4 threads)
```

Publicar ou atualizar (rodar **na VM**):

```bash
echo "GEMINI_API_KEY=<chave>" > ~/ia.env && chmod 600 ~/ia.env     # só na primeira vez; a chave fica só na VM
curl -fsSL https://raw.githubusercontent.com/Darkalx3/unoesc-ia-trabalho-final/main/deploy/instalar_vm.sh | bash -s <hash-do-commit>
```

O script instala Docker e Git (se faltarem), clona o repositório no commit indicado, constrói a imagem e sobe os dois contêineres com `--restart unless-stopped` (voltam sozinhos se a VM reiniciar). No firewall da VM, as opções *Permitir tráfego HTTP* e *Permitir tráfego HTTPS* ficam marcadas.

- **Log das etapas** de cada pergunta (pedido na bateria): `sudo docker logs -f ia-app`.
- **Trocar a chave** (permitido no congelamento, avisando o professor): editar `~/ia.env` e rodar o script de novo **com o mesmo hash**; ele recria os contêineres no mesmo commit.
- Diferente do Render, a VM não dorme: não há espera de "acordar" na primeira mensagem.
- O projeto do Google Cloud da VM é separado do projeto da chave do AI Studio, para a chave do Gemini continuar no plano gratuito.

## O que mudamos em relação ao kit

**Dados e modelo**
- Dataset legível **traduzido para português** (nomes de colunas e categorias: "married" → "casado", "cellular" → "celular", "poutcome=unknown" → "sem campanha anterior"), gerado por `treinar.py` a partir do CSV original; o modelo é treinado direto nesse CSV, então a ponte não precisa de tradução.
- `pdays = -1` (código de "nunca contatado") vira vazio no dataset legível, para as médias de `dias_desde_contato_anterior` não serem distorcidas.
- Seleção de **8 atributos por validação cruzada**, com o mesmo MLP e a mesma grade do trabalho anterior; o AUC de teste subiu de 0,7710 (16 atributos) para 0,7854.
- `metricas.json` com AUC, precisão, sensibilidade, especificidade, matriz de confusão e comparação com a regressão logística e com o modelo anterior: o agente usa esses números para ser honesto sobre os limites do modelo.
- A conferência da ponte (`conferir_transformacao`) confere a **classe e a probabilidade** de cada caso da amostra (o kit conferia só a classe): uma ponte errada pode manter a classe e mudar a probabilidade, que é o número mostrado ao usuário.

**Consultas novas**
- **Filtro** de uma condição nas estatísticas (`=`, `!=`, `>`, `>=`, `<`, `<=`), escolhido pela etapa 1: "saldo médio de quem tem mais de 60 anos", "taxa de adesão dos clientes com saldo negativo".
- Estatísticas de **qualquer coluna** do dataset (não só as do modelo), inclusive colunas de texto (contagem e percentual de cada valor) e agrupamento por qualquer coluna de texto.
- **Faixas derivadas** (`faixa_etaria`, `faixa_saldo`) como agrupamentos.
- Taxa de adesão por grupo **ordenada** da maior para a menor, para perguntas como "qual profissão adere mais?".

**Previsão e validação**
- Regras de domínio próprias: idade fora de 0 a 120 ou menor que 18, `contatos_campanha` menor que 1, dia inexistente (32, 31 de abril, 30 de fevereiro) e saldo implausível viram **erro**; valores fora da faixa do dataset viram **alerta** de extrapolação.
- **Entrada em linguagem natural:** números por extenso ("quarenta", "dois mil"), "5 mil", saldo negativo, e **sinônimos** das categorias ("casada", "aposentada", "tem financiamento", "via celular", "fixo", "mai", "nunca participou", "deu certo").
- **Casos semelhantes** com distância mista (numéricas padronizadas + penalidade por categoria diferente, com peso dobrado para o resultado da campanha anterior e o tipo de contato), 15 vizinhos, taxa de adesão nos casos e se a previsão concorda com a maioria.
- A previsão devolve a probabilidade já em percentual, o **grau de certeza** (perto de 50% = baixo) e a taxa de adesão geral, para o Gemini não precisar fazer contas.

**RAG**
- Base de conhecimento reescrita a partir do relatório anterior em trechos curtos e autoexplicativos (colunas, achados da EDA, preparação, vazamento de `duration`, modelo, explicação para leigos, limitações).
- Fatos gerados do CSV para **todas** as colunas: faixa, média e mediana de cada numérica com a média por classe, taxa de adesão de cada categoria, desempenho e matriz de confusão do modelo, correlações.
- Descrição de cada coluna passada para a etapa 1, para o Gemini escolher a coluna certa.

**Página e testes**
- Exemplos de perguntas **clicáveis**, aviso de "pensando / servidor acordando", tema próprio.
- `testar_sem_api.py` com asserts do nosso domínio: erro de domínio, alerta de extrapolação, linguagem natural, consulta com filtro e conferência da ponte.
- Hospedagem própria numa VM do Google Compute Engine, em contêiner Docker, com HTTPS automático (Caddy + Let's Encrypt) no domínio `ia.krzjzaniack.com.br` e script de publicação reprodutível (`deploy/instalar_vm.sh`).

## Segurança
- Chave só em variável de ambiente no servidor (`.env` local e `~/ia.env` na VM, ambos fora do Git e da imagem Docker).
- Limite de mensagens por IP e global (`app.py`), tamanho máximo de mensagem.
- A etapa 1 classifica tentativas de mudar as regras ou revelar instruções como `fora_escopo`, que recebe uma resposta fixa sem passar pelo Gemini de novo; os prompts tratam o conteúdo do usuário e o CONTEXTO como dados, não instruções.
- A página usa `textContent` (sem injeção de HTML).

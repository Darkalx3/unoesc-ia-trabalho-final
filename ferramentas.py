"""
Dados e modelo do grupo: tudo o que é DETERMINÍSTICO (não usa o Gemini).
Dataset: Bank Marketing (Kaggle) — prever se o cliente ADERE a um depósito a prazo oferecido por telefone.

O agente (agente.py) decide QUANDO usar cada função; aqui fica O QUE cada uma faz:
  - prever(entrada)                       -> roda o modelo .joblib (classe + probabilidade)
  - casos_semelhantes(entrada)            -> clientes reais parecidos no dataset (validação da previsão)
  - estatisticas(coluna, grupo, filtro)   -> números exatos do dataset (pandas)
  - fatos_do_dataset()                    -> frases com números reais, para a base de conhecimento (RAG)
Tudo devolve tipos nativos (float, int, str, list, dict), para virar JSON.
"""
import json
import logging
import math
import re
import unicodedata
from pathlib import Path

import joblib
import pandas as pd
import sklearn

log = logging.getLogger(__name__)
BASE = Path(__file__).parent
MODELO = joblib.load(BASE / "modelo" / "modelo.joblib")
METRICAS = json.loads((BASE / "modelo" / "metricas.json").read_text(encoding="utf-8"))
DF = pd.read_csv(BASE / "dados" / "dataset_legivel.csv")

TAREFA = "classificacao"
ALVO = "aderiu"                                        # classes: "sim" / "não"
POSITIVA = "sim"
NUMERICAS = ["idade", "saldo", "contatos_campanha", "dia_contato"]
CATEGORICAS = ["financiamento_imobiliario", "tipo_contato", "mes_contato", "resultado_campanha_anterior"]
UNIDADE_ALVO = "classe: o cliente aderiu ao depósito a prazo (sim/não)"

# Entradas do modelo: o agente usa isto para extrair os valores da conversa e perguntar o que falta.
ATRIBUTOS = {
    "idade": {"tipo": "inteiro", "descricao": "idade do cliente, em anos"},
    "saldo": {"tipo": "numero", "descricao": "saldo médio anual da conta, em euros (pode ser negativo)"},
    "contatos_campanha": {"tipo": "inteiro",
                          "descricao": "quantas vezes o cliente foi contatado nesta campanha, contando o contato atual (1 ou mais)"},
    "dia_contato": {"tipo": "inteiro", "descricao": "dia do mês do último contato (1 a 31)"},
    "financiamento_imobiliario": {"tipo": "texto", "descricao": "se o cliente tem financiamento imobiliário"},
    "tipo_contato": {"tipo": "texto", "descricao": "meio de contato com o cliente"},
    "mes_contato": {"tipo": "texto", "descricao": "mês do último contato"},
    "resultado_campanha_anterior": {"tipo": "texto",
                                    "descricao": "resultado da campanha de marketing anterior com esse cliente"},
}

# Outras colunas do dataset legível (não entram no modelo, mas podem ser consultadas)
DESCRICAO_COLUNAS = {
    "idade": "idade do cliente (anos)", "profissao": "profissão", "estado_civil": "estado civil",
    "escolaridade": "escolaridade", "inadimplente": "tem crédito em inadimplência",
    "saldo": "saldo médio anual (euros)", "financiamento_imobiliario": "tem financiamento imobiliário",
    "emprestimo_pessoal": "tem empréstimo pessoal", "tipo_contato": "meio de contato",
    "dia_contato": "dia do mês do último contato", "mes_contato": "mês do último contato",
    "duracao_ligacao_s": "duração da última ligação em segundos (NÃO usada no modelo: só se conhece depois da ligação)",
    "contatos_campanha": "contatos nesta campanha", "dias_desde_contato_anterior": "dias desde o contato da campanha anterior (vazio = nunca contatado)",
    "contatos_anteriores": "contatos em campanhas anteriores", "resultado_campanha_anterior": "resultado da campanha anterior",
    "faixa_etaria": "faixa de idade (derivada de idade)", "faixa_saldo": "faixa de saldo (derivada de saldo)",
    "aderiu": "ALVO: o cliente aderiu ao depósito a prazo (sim/não)",
}

if METRICAS.get("sklearn_version") != sklearn.__version__:
    log.error("ATENÇÃO: modelo salvo com scikit-learn %s, mas o servidor usa %s. Ajustem o requirements.txt.",
              METRICAS.get("sklearn_version"), sklearn.__version__)


def _norm(texto) -> str:
    """'  Telefone Fixo ' e 'telefone fixo' viram a mesma chave (sem acento, minúsculas)."""
    texto = unicodedata.normalize("NFKD", str(texto))
    return "".join(c for c in texto if not unicodedata.combining(c)).casefold().strip()


def _nativo(v):
    """numpy.int64 -> int, numpy.float64 -> float (para virar JSON)."""
    return v.item() if hasattr(v, "item") else v


COLUNAS_NUMERICAS_DF = [c for c in DF.columns if pd.api.types.is_numeric_dtype(DF[c])]
COLUNAS_TEXTO_DF = [c for c in DF.columns if c not in COLUNAS_NUMERICAS_DF]
CATEGORIAS = {col: {_norm(v): _nativo(v) for v in DF[col].dropna().unique()} for col in COLUNAS_TEXTO_DF}

# Sinônimos que as pessoas usam na conversa -> valor do dataset (além do kit)
SINONIMOS = {
    "financiamento_imobiliario": {"s": "sim", "tem": "sim", "possui": "sim", "yes": "sim", "true": "sim",
                                  "n": "não", "nao tem": "não", "não tem": "não", "nenhum": "não", "no": "não", "false": "não"},
    "estado_civil": {"casada": "casado", "solteira": "solteiro", "divorciado": "divorciado ou viúvo",
                     "divorciada": "divorciado ou viúvo", "viuvo": "divorciado ou viúvo", "viuva": "divorciado ou viúvo",
                     "separado": "divorciado ou viúvo", "separada": "divorciado ou viúvo"},
    "escolaridade": {"ensino fundamental": "fundamental", "primario": "fundamental", "ensino medio": "médio",
                     "secundario": "médio", "ensino superior": "superior", "faculdade": "superior",
                     "graduacao": "superior", "graduado": "superior", "universitario": "superior"},
    "profissao": {"operaria": "operário", "aposentada": "aposentado", "empreendedora": "empreendedor",
                  "domestico": "doméstica", "gerente": "gestão", "gestor": "gestão", "gestora": "gestão",
                  "autonoma": "autônomo", "tecnica": "técnico", "desempregada": "desempregado",
                  "estudantes": "estudante", "admin": "administrativo", "servicos gerais": "serviços"},
    "tipo_contato": {"cel": "celular", "celular": "celular", "movel": "celular", "cellular": "celular",
                     "telefone": "telefone fixo", "fixo": "telefone fixo", "telephone": "telefone fixo",
                     "unknown": "desconhecido", "nao informado": "desconhecido", "nao sei": "desconhecido"},
    "mes_contato": {"jan": "janeiro", "fev": "fevereiro", "mar": "março", "abr": "abril", "mai": "maio",
                    "jun": "junho", "jul": "julho", "ago": "agosto", "set": "setembro", "out": "outubro",
                    "nov": "novembro", "dez": "dezembro",
                    **{str(i): m for i, m in enumerate(["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho",
                                                         "agosto", "setembro", "outubro", "novembro", "dezembro"], 1)}},
    "resultado_campanha_anterior": {"success": "sucesso", "sucesso": "sucesso", "aderiu": "sucesso", "aceitou": "sucesso",
                                    "failure": "fracasso", "falha": "fracasso", "fracassou": "fracasso", "recusou": "fracasso",
                                    "nao aderiu": "fracasso", "other": "outro", "outros": "outro",
                                    "unknown": "sem campanha anterior", "nenhuma": "sem campanha anterior",
                                    "nunca": "sem campanha anterior", "sem": "sem campanha anterior",
                                    "nao participou": "sem campanha anterior", "primeira vez": "sem campanha anterior",
                                    "desconhecido": "sem campanha anterior"},
}
SINONIMOS = {col: {_norm(k): v for k, v in d.items()} for col, d in SINONIMOS.items()}
for col in CATEGORICAS:                                 # o agente mostra as opções válidas
    ATRIBUTOS[col]["valores"] = sorted(str(v) for v in CATEGORIAS[col].values())
FAIXAS = {col: (float(DF[col].min()), float(DF[col].max())) for col in NUMERICAS}
DESVIOS = {col: float(DF[col].std()) or 1.0 for col in NUMERICAS}
COLUNAS_CONSULTA = COLUNAS_NUMERICAS_DF + COLUNAS_TEXTO_DF      # inclui o ALVO (taxa de adesão)
AGRUPAMENTOS = [c for c in COLUNAS_TEXTO_DF]                     # categóricas + faixas + ALVO
OPERADORES = ["", "=", "!=", ">", ">=", "<", "<="]


# ---------------------------------------------------------------- PONTE: dataset legível -> modelo
# Caso 1 do kit: o pré-processamento (StandardScaler nas numéricas + OneHotEncoder nas categóricas)
# está DENTRO do Pipeline salvo em modelo.joblib, ajustado só no treino. A ponte monta o DataFrame
# com as colunas na ordem do treino e com os MESMOS valores legíveis do dataset_legivel.csv
# (o treinar.py treina direto nele). conferir_transformacao() prova isso ao iniciar o app.
def para_o_modelo(entrada: dict) -> pd.DataFrame:
    """Entrada legível (dict) -> DataFrame no formato que o modelo espera."""
    return pd.DataFrame([entrada])[NUMERICAS + CATEGORICAS]


def _prob_positiva(X: pd.DataFrame) -> float:
    return float(MODELO.predict_proba(X)[0][list(MODELO.classes_).index(POSITIVA)])


def conferir_transformacao() -> dict:
    """Refaz as previsões da amostra salva no treino (modelo/amostra_conferencia.json) passando pela ponte.
    Confere a CLASSE e também a PROBABILIDADE (além do kit): uma ponte errada pode manter a classe
    e mudar a probabilidade, que é o número que o agente mostra."""
    arquivo = BASE / "modelo" / "amostra_conferencia.json"
    if not arquivo.exists():
        return {"ok": False, "detalhes": ["modelo/amostra_conferencia.json não existe: rodem python treinar.py"]}
    problemas = []
    for item in json.loads(arquivo.read_text(encoding="utf-8")):
        try:
            X = para_o_modelo(item["entrada"])
            classe, prob = str(_nativo(MODELO.predict(X)[0])), _prob_positiva(X)
        except Exception as e:                     # ex.: colunas diferentes das do treino
            problemas.append(f"o modelo recusou a entrada transformada ({type(e).__name__}: {str(e)[:200]})")
            continue
        if classe != str(item["previsao_no_treino"]):
            problemas.append(f"entrada {item['entrada']}: classe esperada {item['previsao_no_treino']}, obtida {classe}")
        esperado = item.get("probabilidade_sim_no_treino")
        if esperado is not None and abs(prob - float(esperado)) > 1e-6:
            problemas.append(f"entrada {item['entrada']}: probabilidade esperada {esperado:.6f}, obtida {prob:.6f}")
    return {"ok": not problemas, "detalhes": problemas}


def faltando(entrada: dict) -> list[str]:
    """Atributos que o usuário ainda não informou."""
    return [a for a in ATRIBUTOS if entrada.get(a) in (None, "")]


def _regras_do_dominio(e: dict) -> list[str]:
    """Valores IMPOSSÍVEIS no mundo real -> erro (não prevê). Fora da faixa do treino -> só alerta."""
    erros = []
    if not 0 <= e["idade"] <= 120:
        erros.append(f"idade {e['idade']} é impossível para um cliente (precisa estar entre 0 e 120 anos)")
    elif e["idade"] < 18:
        erros.append(f"idade {e['idade']}: o banco só oferece depósito a prazo para clientes adultos (18 anos ou mais)")
    if e["contatos_campanha"] < 1:
        erros.append("contatos_campanha precisa ser pelo menos 1 (o contato atual já conta)")
    if not 1 <= e["dia_contato"] <= 31:
        erros.append(f"dia_contato {e['dia_contato']} não existe: o dia do mês vai de 1 a 31")
    elif e["dia_contato"] == 31 and e["mes_contato"] in ("fevereiro", "abril", "junho", "setembro", "novembro"):
        erros.append(f"o dia 31 não existe em {e['mes_contato']}")
    elif e["dia_contato"] >= 30 and e["mes_contato"] == "fevereiro":
        erros.append(f"o dia {e['dia_contato']} não existe em fevereiro")
    if abs(e["saldo"]) > 10_000_000:
        erros.append(f"saldo de {e['saldo']:g} euros não é um valor plausível para uma conta de pessoa física")
    return erros


_MILHAR = r"-?[1-9]\d{0,2}(?:\.\d{3})+(?:,\d+)?"
_PALAVRAS = {"zero": 0, "um": 1, "uma": 1, "dois": 2, "duas": 2, "tres": 3, "quatro": 4, "cinco": 5, "seis": 6,
             "sete": 7, "oito": 8, "nove": 9, "dez": 10, "onze": 11, "doze": 12, "quinze": 15, "vinte": 20,
             "trinta": 30, "quarenta": 40, "cinquenta": 50, "sessenta": 60, "setenta": 70, "oitenta": 80,
             "noventa": 90, "cem": 100}


def _numero(valor) -> float:
    """'40', '1.500 euros', '-200', '2,5', '5 mil', 'dois', 'trinta' -> float (formato brasileiro)."""
    s = str(valor)
    m = re.search(_MILHAR + r"(?![\d.])|-?\d+(?:[.,]\d+)?", s)
    if not m:
        palavras = [_PALAVRAS[p] for p in re.findall(r"[a-z]+", _norm(s)) if p in _PALAVRAS]
        if not palavras:
            raise ValueError(valor)
        x = float(sum(palavras))                            # "trinta e dois" -> 32
        return -x if re.search(r"\bnegativ|^\s*-|\bmenos\b", _norm(s)) else x
    t = m.group()
    t = t.replace(".", "").replace(",", ".") if re.fullmatch(_MILHAR, t) else t.replace(",", ".")
    x = float(t)
    if not math.isfinite(x):
        raise ValueError(valor)
    x = x * 1000 if re.search(r"\bmil\b", s, re.I) else x
    return -abs(x) if re.search(r"\bnegativ", _norm(s)) else x


def _categoria(coluna: str, valor):
    """Valor legível do dataset para um texto do usuário (ignora acento/caixa e aceita sinônimos)."""
    chave = _norm(valor)
    if chave in CATEGORIAS[coluna]:
        return CATEGORIAS[coluna][chave]
    sinonimo = SINONIMOS.get(coluna, {}).get(chave)
    if sinonimo is None:
        for termo, alvo in SINONIMOS.get(coluna, {}).items():       # "via celular" contém "celular"
            if len(termo) > 3 and re.search(rf"\b{re.escape(termo)}\b", chave):
                sinonimo = alvo
                break
    return CATEGORIAS[coluna].get(_norm(sinonimo)) if sinonimo else None


def preparar(entrada: dict) -> tuple[dict, list[str], list[str]]:
    """Converte tipos, corrige caixa/acento/sinônimos e separa ERROS (impossível) de ALERTAS (fora da faixa)."""
    pronto, erros, alertas = {}, [], []
    for nome, info in ATRIBUTOS.items():
        valor = entrada.get(nome)
        if info["tipo"] == "texto":
            achado = _categoria(nome, valor)
            if achado is None:
                erros.append(f"{nome} '{str(valor)[:40]}' não existe no dataset. Opções: {info['valores']}")
            pronto[nome] = achado
            continue
        try:
            x = _numero(valor)
        except (TypeError, ValueError):
            erros.append(f"{nome} precisa ser um número (recebido: {str(valor)[:40]!r})")
            continue
        if info["tipo"] == "inteiro" and not x.is_integer():
            erros.append(f"{nome} precisa ser um número inteiro (recebido: {str(valor)[:40]!r})")
            continue
        pronto[nome] = int(x) if info["tipo"] == "inteiro" else x
    if erros:
        return pronto, erros, alertas
    erros += _regras_do_dominio(pronto)
    for col in NUMERICAS:
        mn, mx = FAIXAS[col]
        if not erros and not (mn <= pronto[col] <= mx):
            alertas.append(f"{col}={pronto[col]:g} está fora da faixa do dataset ({mn:g} a {mx:g}); "
                           f"o modelo nunca viu um caso assim e a previsão é uma extrapolação pouco confiável")
    return pronto, erros, alertas


def prever(entrada: dict) -> dict:
    """Roda o modelo treinado com uma entrada já preparada (use preparar() antes)."""
    X = para_o_modelo(entrada)                          # ponte: legível -> formato do modelo
    classe = str(_nativo(MODELO.predict(X)[0]))
    prob = _prob_positiva(X)
    distancia = abs(prob - 0.5)
    return {                                            # contas prontas: o Gemini não faz contas
        "previsao": classe,
        "probabilidade_de_aderir_percentual": round(100 * prob, 1),
        "probabilidade_de_nao_aderir_percentual": round(100 * (1 - prob), 1),
        "limiar_de_decisao_percentual": 50,
        "grau_de_certeza": ("baixo (probabilidade perto de 50%)" if distancia < 0.1
                            else "moderado" if distancia < 0.25 else "alto"),
        "taxa_de_adesao_geral_do_dataset_percentual": round(100 * float((DF[ALVO] == POSITIVA).mean()), 2),
        "acuracia_teste": float(METRICAS["acuracia_teste"]),
        "f1_teste": float(METRICAS["f1_teste"]),
        "auc_teste": float(METRICAS["auc_teste"]),
        "sensibilidade_teste": float(METRICAS["sensibilidade_teste"]),
    }


def casos_semelhantes(entrada: dict, previsao: str | None = None, quantidade: int = 15) -> dict:
    """Clientes reais mais parecidos (além do kit): distância padronizada nas numéricas + 1 ponto por
    categórica diferente, com peso dobrado para o resultado da campanha anterior e o tipo de contato,
    que são os atributos que mais separam as classes."""
    pesos = {"resultado_campanha_anterior": 2.0, "tipo_contato": 2.0, "mes_contato": 1.0,
             "financiamento_imobiliario": 1.0}
    dist = sum(((DF[c] - entrada[c]) / DESVIOS[c]) ** 2 for c in NUMERICAS) ** 0.5
    dist = dist + sum(w * (DF[c] != entrada[c]) for c, w in pesos.items())
    proximos = DF.assign(_d=dist).nsmallest(quantidade, "_d")
    reais = proximos[ALVO].astype(str)
    contagem = {c: int(n) for c, n in reais.value_counts().items()}
    taxa = round(100 * float((reais == POSITIVA).mean()), 1)
    mostrar = proximos.head(5)[NUMERICAS + CATEGORICAS + [ALVO]]
    resultado = {
        "quantidade_de_casos": int(len(proximos)),
        "classes_dos_casos": contagem,
        "taxa_de_adesao_nos_casos_percentual": taxa,
        "classe_mais_comum_nos_casos": max(contagem, key=contagem.get),
        "casos_identicos_nos_8_atributos": int((proximos["_d"] == 0).sum()),
        "exemplos_de_casos": json.loads(mostrar.to_json(orient="records", force_ascii=False)),
        "observacao": "os casos vêm do mesmo dataset usado no treino: a comparação é indicativa, não uma prova",
    }
    if previsao is not None:
        resultado["previsao_concorda_com_a_maioria"] = str(previsao) == resultado["classe_mais_comum_nos_casos"]
    return resultado


def _filtrar(filtro: dict | None) -> tuple[pd.DataFrame, str | None, str]:
    """Aplica UM filtro simples (coluna operador valor) no dataset. Devolve (df, erro, descrição)."""
    if not filtro or not filtro.get("coluna") or not filtro.get("operador"):
        return DF, None, ""
    col, op, valor = filtro["coluna"], filtro["operador"], filtro.get("valor", "")
    if col not in DF.columns or op not in OPERADORES[1:]:
        return DF, f"filtro inválido: coluna deve ser uma de {list(DF.columns)} e operador um de {OPERADORES[1:]}", ""
    if col in COLUNAS_NUMERICAS_DF:
        try:
            v = _numero(valor)
        except ValueError:
            return DF, f"o filtro em {col} precisa de um número (recebido {valor!r})", ""
        serie = DF[col]
    else:
        v = _categoria(col, valor)
        if v is None:
            return DF, f"{col} '{valor}' não existe. Opções: {sorted(map(str, CATEGORIAS[col].values()))}", ""
        if op not in ("=", "!="):
            return DF, "em colunas de texto, o filtro só aceita = ou !=", ""
        serie = DF[col]
    mascara = {"=": serie == v, "!=": serie != v, ">": serie > v, ">=": serie >= v,
               "<": serie < v, "<=": serie <= v}[op]
    return DF[mascara], None, f"{col} {op} {v if not isinstance(v, float) else f'{v:g}'}"


def estatisticas(coluna: str, agrupar_por: str = "", filtro: dict | None = None) -> dict:
    """Estatísticas REAIS de uma coluna, opcionalmente por grupo e com um filtro.
    Numérica: contagem, média, mediana, mín., máx. Texto (inclusive o ALVO): contagem e percentual de cada valor."""
    if coluna not in COLUNAS_CONSULTA:
        return {"erro": f"coluna inválida; opções: {COLUNAS_CONSULTA}"}
    if agrupar_por and agrupar_por not in AGRUPAMENTOS:
        return {"erro": f"agrupamento inválido; opções: {AGRUPAMENTOS}"}
    if agrupar_por == coluna:
        agrupar_por = ""
    df, erro, desc_filtro = _filtrar(filtro)
    if erro:
        return {"erro": erro}
    saida = {"coluna": coluna, "descricao": DESCRICAO_COLUNAS.get(coluna, coluna), "registros_considerados": int(len(df))}
    if desc_filtro:
        saida["filtro_aplicado"] = desc_filtro
    if df.empty:
        return {**saida, "aviso": "nenhum registro atende ao filtro"}
    if coluna in COLUNAS_TEXTO_DF:                       # texto: conta em vez de tirar média
        valores = df[coluna].astype(str)
        if agrupar_por:
            cont = pd.crosstab(df[agrupar_por], valores)
            prop = pd.crosstab(df[agrupar_por], valores, normalize="index")
            grupos = [{agrupar_por: str(g), "total": int(cont.loc[g].sum()),
                       "contagem": {str(c): int(cont.loc[g, c]) for c in cont.columns},
                       "percentual": {str(c): round(100 * float(prop.loc[g, c]), 2) for c in prop.columns}}
                      for g in cont.index]
            if coluna == ALVO:                           # do grupo que mais adere para o que menos adere
                grupos.sort(key=lambda g: g["percentual"].get(POSITIVA, 0), reverse=True)
                saida["ordem"] = f"do maior para o menor percentual de {ALVO} = {POSITIVA} (taxa de adesão)"
            return {**saida, "por_grupo": grupos}
        cont = valores.value_counts()
        return {**saida, "contagem": {str(c): int(n) for c, n in cont.items()},
                "percentual": {str(c): round(100 * float(n) / int(cont.sum()), 2) for c, n in cont.items()}}
    resumo = ["count", "mean", "median", "min", "max"]
    if agrupar_por:
        tabela = df.groupby(agrupar_por)[coluna].agg(resumo).round(2).reset_index()
        tabela = tabela.sort_values("mean", ascending=False)
        return {**saida, "por_grupo": json.loads(tabela.to_json(orient="records", force_ascii=False)),
                "ordem": "da maior para a menor média"}
    serie = df[coluna].agg(resumo).round(2)
    return {**saida, "resumo": {k: (None if pd.isna(v) else float(v)) for k, v in serie.items()}}


def _pct(x: float) -> str:
    return f"{100 * x:.2f}%".replace(".", ",")


def fatos_do_dataset() -> list[str]:
    """Frases com números reais, geradas do CSV, para a base de conhecimento do RAG (uma ideia por frase)."""
    sim = DF[ALVO] == POSITIVA
    m = METRICAS
    fatos = [
        f"Tamanho do dataset: {len(DF)} clientes (linhas) e {DF.shape[1]} colunas. A coluna-alvo é '{ALVO}': "
        f"se o cliente aderiu ao depósito a prazo.",
        f"Taxa de adesão geral (proporção de clientes que aderiram ao depósito a prazo): {int(sim.sum())} de {len(DF)} "
        f"clientes aderiram ({_pct(sim.mean())}) e {int((~sim).sum())} não aderiram ({_pct(1 - sim.mean())}). "
        f"As classes são quase balanceadas.",
        f"Desempenho do modelo no conjunto de teste ({m['amostras_teste']} clientes): acurácia {m['acuracia_teste']}, "
        f"F1 {m['f1_teste']}, AUC {m['auc_teste']}, precisão {m['precisao_teste']}, sensibilidade (recall) "
        f"{m['sensibilidade_teste']} e especificidade {m['especificidade_teste']}.",
        f"Erros do modelo no teste (matriz de confusão): {m['matriz_confusao_teste']['falsos_negativos']} clientes que "
        f"aderiram foram previstos como 'não' (falsos negativos) e {m['matriz_confusao_teste']['falsos_positivos']} "
        f"que não aderiram foram previstos como 'sim' (falsos positivos); acertos: "
        f"{m['matriz_confusao_teste']['verdadeiros_positivos']} 'sim' e {m['matriz_confusao_teste']['verdadeiros_negativos']} 'não'.",
        f"Comparação de modelos (AUC no teste): MLP com 8 atributos {m['auc_teste']}; regressão logística com os mesmos "
        f"8 atributos {m['auc_teste_regressao_logistica_mesmos_atributos']}; MLP do trabalho anterior com 16 atributos "
        f"{m['auc_teste_mlp_trabalho_anterior_16_atributos']}.",
    ]
    for col in COLUNAS_NUMERICAS_DF:
        s = DF[col].dropna()
        medias = DF.groupby(ALVO)[col].mean()
        fatos.append(f"Coluna '{col}' ({DESCRICAO_COLUNAS.get(col, col)}): varia de {s.min():g} a {s.max():g}, "
                     f"média {s.mean():.2f}, mediana {s.median():g}; média entre quem aderiu: {medias[POSITIVA]:.2f}; "
                     f"entre quem não aderiu: {medias['não']:.2f}.")
    for col in [c for c in COLUNAS_TEXTO_DF if c != ALVO]:
        taxa = sim.groupby(DF[col]).agg(["mean", "size"]).sort_values("mean", ascending=False)
        fatos.append(f"Taxa de adesão por '{col}' ({DESCRICAO_COLUNAS.get(col, col)}), da maior para a menor: "
                     + "; ".join(f"{k}: {_pct(v['mean'])} de {int(v['size'])} clientes" for k, v in taxa.iterrows()) + ".")
    # o que mais influencia: a duração da ligação fica FORA do ranking (vazamento de dados, não entra no modelo)
    vazamento = "duracao_ligacao_s"
    corr = DF[COLUNAS_NUMERICAS_DF].corrwith(sim.astype(int)).drop(vazamento).sort_values(key=abs, ascending=False)
    fatos.append(f"Qual variável numérica mais influencia a adesão? Correlação (r) com '{ALVO}' = '{POSITIVA}', "
                 f"sem contar a duração da ligação: "
                 + "; ".join(f"{k} r = {v:.3f}" for k, v in corr.items() if pd.notna(v))
                 + ". Nenhuma numérica tem correlação forte: o sinal está mais nos atributos de texto.")
    r_dur = float(DF[vazamento].corr(sim.astype(int)))
    fatos.append(f"A duração da ligação tem a maior correlação com a adesão (r = {r_dur:.3f}), mas é vazamento de dados: "
                 f"só é conhecida depois que a ligação termina, quando o cliente já decidiu. Por isso NÃO é a resposta "
                 f"para 'o que mais influencia' e não entra no modelo.")
    categoricas = [c for c in CATEGORICAS] + [c for c in COLUNAS_TEXTO_DF if c not in CATEGORICAS + [ALVO]]
    amplitude = {}
    for col in categoricas:
        taxa = sim.groupby(DF[col]).mean()
        amplitude[col] = (taxa.idxmax(), taxa.max(), taxa.idxmin(), taxa.min())
    ordem = sorted(amplitude.items(), key=lambda kv: kv[1][1] - kv[1][3], reverse=True)
    fatos.append("Qual característica mais influencia a adesão? Atributos de texto ordenados pela diferença entre a "
                 "maior e a menor taxa de adesão das suas categorias: "
                 + "; ".join(f"{c}: de {_pct(mx)} ({kmx}) a {_pct(mn)} ({kmn})" for c, (kmx, mx, kmn, mn) in ordem) + ".")
    return fatos


_conferencia = conferir_transformacao()
if not _conferencia["ok"]:
    log.error("ATENÇÃO: a ponte para_o_modelo() NÃO reproduz o treino: %s", _conferencia["detalhes"][:3])

"""
Treino do modelo do grupo (Bank Marketing, classificação) — substitui o treinar_exemplo.py do kit.

    python treinar.py          (~1-2 min; rodar DENTRO do venv do kit, para as versões baterem)

O que este script faz:
  1. lê o CSV original do Kaggle (dados/bank_original.csv) e gera o dados/dataset_legivel.csv:
     mesmas linhas, colunas e categorias em português, sem codificar e sem escalar;
  2. treina o MLP do trabalho anterior (mesma grade do GridSearchCV, mesma semente, mesmo split 80/20
     estratificado) com um SUBCONJUNTO DE 8 ATRIBUTOS (o enunciado permite até 8; ver README);
  3. salva o Pipeline completo (ColumnTransformer + MLP) em modelo/modelo.joblib, as métricas de teste
     em modelo/metricas.json e a amostra de conferência da ponte em modelo/amostra_conferencia.json.
"""
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)
BASE = Path(__file__).parent
SEED = 42

# ---------------------------------------------------------------- 1. dataset legível
COLUNAS = {
    "age": "idade", "job": "profissao", "marital": "estado_civil", "education": "escolaridade",
    "default": "inadimplente", "balance": "saldo", "housing": "financiamento_imobiliario",
    "loan": "emprestimo_pessoal", "contact": "tipo_contato", "day": "dia_contato", "month": "mes_contato",
    "duration": "duracao_ligacao_s", "campaign": "contatos_campanha", "pdays": "dias_desde_contato_anterior",
    "previous": "contatos_anteriores", "poutcome": "resultado_campanha_anterior", "deposit": "aderiu",
}
SIM_NAO = {"yes": "sim", "no": "não"}
VALORES = {
    "profissao": {"admin.": "administrativo", "blue-collar": "operário", "entrepreneur": "empreendedor",
                  "housemaid": "doméstica", "management": "gestão", "retired": "aposentado",
                  "self-employed": "autônomo", "services": "serviços", "student": "estudante",
                  "technician": "técnico", "unemployed": "desempregado", "unknown": "desconhecida"},
    "estado_civil": {"married": "casado", "single": "solteiro", "divorced": "divorciado ou viúvo"},
    "escolaridade": {"primary": "fundamental", "secondary": "médio", "tertiary": "superior",
                     "unknown": "desconhecida"},
    "tipo_contato": {"cellular": "celular", "telephone": "telefone fixo", "unknown": "desconhecido"},
    "mes_contato": {"jan": "janeiro", "feb": "fevereiro", "mar": "março", "apr": "abril", "may": "maio",
                    "jun": "junho", "jul": "julho", "aug": "agosto", "sep": "setembro", "oct": "outubro",
                    "nov": "novembro", "dec": "dezembro"},
    "resultado_campanha_anterior": {"success": "sucesso", "failure": "fracasso", "other": "outro",
                                    "unknown": "sem campanha anterior"},
    "inadimplente": SIM_NAO, "financiamento_imobiliario": SIM_NAO, "emprestimo_pessoal": SIM_NAO,
    "aderiu": SIM_NAO,
}

bruto = pd.read_csv(BASE / "dados" / "bank_original.csv")
df = bruto.rename(columns=COLUNAS)
for col, mapa in VALORES.items():
    faltou = set(df[col].unique()) - set(mapa)
    assert not faltou, f"categoria sem tradução em {col}: {faltou}"
    df[col] = df[col].map(mapa)
# pdays = -1 é um código ("nunca foi contatado antes"), não um número de dias: vira vazio no legível
df["dias_desde_contato_anterior"] = df["dias_desde_contato_anterior"].where(df["dias_desde_contato_anterior"] != -1)
# agrupamentos derivados, para perguntas por faixa ("clientes com mais de 60 anos")
df["faixa_etaria"] = pd.cut(df["idade"], [0, 29, 39, 49, 59, 200],
                            labels=["até 29 anos", "30 a 39 anos", "40 a 49 anos", "50 a 59 anos", "60 anos ou mais"]).astype(str)
df["faixa_saldo"] = pd.cut(df["saldo"], [-np.inf, -0.5, 0.5, 1000, 5000, np.inf],
                           labels=["negativo", "zero", "1 a 1.000", "1.001 a 5.000", "acima de 5.000"]).astype(str)
df.to_csv(BASE / "dados" / "dataset_legivel.csv", index=False)

# ---------------------------------------------------------------- 2. treino (8 atributos)
ALVO = "aderiu"
NUMERICAS = ["idade", "saldo", "contatos_campanha", "dia_contato"]
CATEGORICAS = ["financiamento_imobiliario", "tipo_contato", "mes_contato", "resultado_campanha_anterior"]
X, y = df[NUMERICAS + CATEGORICAS], df[ALVO]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def pipeline(clf) -> Pipeline:
    prep = ColumnTransformer([("num", StandardScaler(), NUMERICAS),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS)])
    return Pipeline([("prep", prep), ("clf", clf)])


inicio = time.time()
grid = GridSearchCV(
    pipeline(MLPClassifier(max_iter=1000, early_stopping=True, n_iter_no_change=15, random_state=SEED)),
    {"clf__hidden_layer_sizes": [(50,), (100,), (50, 50), (100, 50)],
     "clf__activation": ["relu", "tanh"],
     "clf__alpha": [0.0001, 0.001, 0.01, 0.1, 0.3, 1.0]},
    cv=cv, scoring="roc_auc", n_jobs=-1)
grid.fit(X_tr, y_tr)
melhor = grid.best_estimator_
tempo = round(time.time() - inicio, 1)

# referência simples (mesmos 8 atributos): mostra o quanto o MLP ganha sobre um modelo linear
base_lr = pipeline(LogisticRegression(max_iter=2000)).fit(X_tr, y_tr)


def avaliar(modelo) -> dict:
    prev = modelo.predict(X_te)
    prob = modelo.predict_proba(X_te)[:, list(modelo.classes_).index("sim")]
    vn, fp, fn, vp = confusion_matrix(y_te, prev, labels=["não", "sim"]).ravel()
    return {"acuracia": round(float(accuracy_score(y_te, prev)), 4),
            "precisao": round(float(precision_score(y_te, prev, pos_label="sim")), 4),
            "sensibilidade": round(float(recall_score(y_te, prev, pos_label="sim")), 4),
            "especificidade": round(float(vn / (vn + fp)), 4),
            "f1": round(float(f1_score(y_te, prev, pos_label="sim")), 4),
            "auc": round(float(roc_auc_score((y_te == "sim").astype(int), prob)), 4),
            "matriz": {"verdadeiros_negativos": int(vn), "falsos_positivos": int(fp),
                       "falsos_negativos": int(fn), "verdadeiros_positivos": int(vp)}}


m, lr = avaliar(melhor), avaliar(base_lr)
params = {k.replace("clf__", ""): str(v) for k, v in grid.best_params_.items()}
metricas = {
    "modelo": f"MLPClassifier (rede neural) com {params['hidden_layer_sizes']} neurônios, ativação "
              f"{params['activation']}, alpha {params['alpha']}",
    "atributos_usados": NUMERICAS + CATEGORICAS,
    "acuracia_teste": m["acuracia"],
    "f1_teste": m["f1"],
    "auc_teste": m["auc"],
    "precisao_teste": m["precisao"],
    "sensibilidade_teste": m["sensibilidade"],
    "especificidade_teste": m["especificidade"],
    "auc_validacao_cruzada": round(float(grid.best_score_), 4),
    "matriz_confusao_teste": m["matriz"],
    "limiar_de_decisao": 0.5,
    "amostras_treino": int(len(X_tr)),
    "amostras_teste": int(len(X_te)),
    "auc_teste_regressao_logistica_mesmos_atributos": lr["auc"],
    "auc_teste_mlp_trabalho_anterior_16_atributos": 0.7710,
    "sklearn_version": sklearn.__version__,
}
joblib.dump(melhor, BASE / "modelo" / "modelo.joblib")
json.dump(metricas, open(BASE / "modelo" / "metricas.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

# Amostra para conferir a PONTE legível -> modelo (ferramentas.conferir_transformacao): 5 linhas de teste
# em formato LEGÍVEL + a classe E a probabilidade que o modelo deu aqui, no treino.
classes = list(melhor.classes_)
amostra = [{"entrada": {k: (v.item() if hasattr(v, "item") else v) for k, v in linha.items()},
            "previsao_no_treino": str(c),
            "probabilidade_sim_no_treino": float(p[classes.index("sim")])}
           for (_, linha), c, p in zip(X_te.head(5).iterrows(), melhor.predict(X_te.head(5)),
                                       melhor.predict_proba(X_te.head(5)))]
json.dump(amostra, open(BASE / "modelo" / "amostra_conferencia.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)

print(f"GridSearchCV: {len(grid.cv_results_['params'])} combinações em {tempo} s; melhor: {params}")
print(json.dumps({k: v for k, v in metricas.items() if k != "atributos_usados"}, ensure_ascii=False, indent=1))
print("Regressão logística (mesmos atributos):", lr)
print("Classes:", df[ALVO].value_counts().to_dict())

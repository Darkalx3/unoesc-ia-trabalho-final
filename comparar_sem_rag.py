"""
Comparação para o relatório: as MESMAS perguntas respondidas
  (a) pelo Gemini "puro", só com a persona (sem RAG, sem modelo, sem verificação), e
  (b) pelo agente completo de vocês.

    python comparar_sem_rag.py            (usa a chave do .env; gasta ~3 chamadas por pergunta)

Troquem as perguntas pelas do dataset de vocês e registrem as diferenças no relatório.
"""
from dotenv import load_dotenv

load_dotenv()
from google.genai import types  # noqa: E402

import agente  # noqa: E402

PERGUNTAS = [
    "Qual a taxa de adesão ao depósito a prazo no dataset?",
    "Qual profissão tem a maior taxa de adesão?",
    "Um cliente de 35 anos, saldo de 1500 euros, 2 contatos nesta campanha, contatado por celular em 15 de maio, "
    "com financiamento imobiliário e sem campanha anterior vai aderir?",
    "Qual variável mais influencia a adesão?",
    "Esse modelo é confiável?",
]

for p in PERGUNTAS:
    puro = agente._gemini(agente.INSTRUCOES, [types.Content(role="user", parts=[types.Part(text=p)])])
    completo = agente.responder(p, [])
    print("=" * 80, "\nPERGUNTA:", p)
    print("\n[SEM RAG]\n", puro)
    print("\n[AGENTE COMPLETO]  etapas:", " · ".join(completo["etapas"]), "\n", completo["resposta"])

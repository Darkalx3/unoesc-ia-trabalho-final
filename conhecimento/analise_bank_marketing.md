# Base de conhecimento: análise do Trabalho Prático anterior (Bank Marketing)

## Sobre o dataset
O dataset Bank Marketing (Kaggle, derivado do repositório UCI e do estudo de Moro et al., 2014) reúne 11.162 clientes de um banco português que foram contatados por telefone em campanhas de marketing. Cada linha é um cliente, com dados cadastrais, situação financeira e histórico de contatos. O alvo é se o cliente aderiu ou não a um depósito a prazo.

O problema de negócio é ordenar os clientes pela chance de adesão, para que os operadores liguem primeiro para quem tem mais probabilidade de aceitar a oferta. Por isso o modelo devolve uma probabilidade, e não só "sim" ou "não".

Depósito a prazo é uma aplicação em que o cliente deixa um valor parado no banco por um período combinado, em troca de juros. É parecido com um CDB no Brasil.

## Descrição das colunas
- idade: idade do cliente, em anos (18 a 95 no dataset).
- profissao: ocupação do cliente (12 categorias, como gestão, operário, técnico, administrativo, aposentado, estudante).
- estado_civil: casado, solteiro ou divorciado ou viúvo (no dataset original, a categoria "divorciado" inclui viúvos).
- escolaridade: fundamental, médio, superior ou desconhecida.
- inadimplente: se o cliente tem crédito em inadimplência (sim ou não).
- saldo: saldo médio anual da conta, em euros. Pode ser negativo (conta devedora).
- financiamento_imobiliario: se o cliente tem financiamento de imóvel (sim ou não).
- emprestimo_pessoal: se o cliente tem empréstimo pessoal (sim ou não).
- tipo_contato: meio usado para falar com o cliente (celular, telefone fixo ou desconhecido).
- dia_contato e mes_contato: dia do mês e mês do último contato da campanha atual.
- duracao_ligacao_s: duração da última ligação, em segundos. Não é usada no modelo, por ser vazamento de dados.
- contatos_campanha: quantas vezes o cliente foi contatado nesta campanha, incluindo o último contato.
- dias_desde_contato_anterior: dias desde o contato da campanha anterior; fica vazio quando o cliente nunca tinha sido contatado (no CSV original esse caso vinha codificado como -1).
- contatos_anteriores: quantos contatos o cliente recebeu em campanhas anteriores.
- resultado_campanha_anterior: resultado da campanha anterior com esse cliente (sucesso, fracasso, outro ou sem campanha anterior).
- aderiu: alvo do modelo; sim se o cliente aderiu ao depósito a prazo, não caso contrário.
- faixa_etaria e faixa_saldo: agrupamentos criados a partir de idade e saldo, só para facilitar perguntas por faixa.

## Principais achados da análise exploratória
- Qual característica mais influencia a adesão (o que mais faz um cliente aderir ao depósito)? Segundo a análise, o resultado da campanha anterior é o atributo mais informativo: quem teve sucesso na campanha anterior aderiu em 91,3% dos casos, contra 40,7% de quem não teve campanha anterior. Em seguida vêm o meio de contato (54,3% no celular contra 22,6% com contato desconhecido) e o mês do contato (de 90,91% em dezembro, com só 110 clientes, a 32,75% em maio, o mês com mais contatos). Ter financiamento imobiliário reduz a adesão (36,64% contra 57,03% de quem não tem).
- A duração da ligação é a variável com a maior correlação com a adesão (r = 0,452), mas não é uma resposta válida para "o que mais influencia": é vazamento de dados, porque só é conhecida depois que o cliente já decidiu. Por isso ela foi removida do modelo.
- As classes são quase balanceadas: 5.289 clientes aderiram (47,38%) e 5.873 não aderiram (52,62%). Por isso a acurácia é uma métrica legítima neste problema e não foi preciso usar reamostragem.
- O resultado da campanha anterior é o atributo mais informativo: clientes cuja campanha anterior terminou em sucesso aderiram em 91,3% dos casos, contra 40,7% dos clientes sem campanha anterior.
- O meio de contato também separa bem as classes: a taxa de adesão é 54,3% no celular, 50,4% no telefone fixo e apenas 22,6% quando o meio de contato é desconhecido.
- Na profissão, estudantes (74,7%) e aposentados (66,3%) são os que mais aderem; operários (36,4%) são os que menos aderem.
- Nenhum atributo numérico isolado tem correlação linear forte com a adesão: o sinal está espalhado entre vários atributos, em boa parte categóricos. Por isso modelos não lineares, como a rede neural MLP, se saem melhor.
- Insistir demais piora: quanto mais contatos o cliente recebe na mesma campanha, menor tende a ser a adesão (correlação negativa entre contatos_campanha e adesão).
- O saldo tem valores atípicos legítimos (de -6.847 a 81.204 euros, mediana de 550): são contas devedoras e clientes de alta renda, não erros, e foram mantidos.
- O mês do contato tem efeito forte: alguns meses com poucas ligações (como março, setembro, outubro e dezembro) têm taxas de adesão muito altas, enquanto maio, o mês com mais contatos, tem uma das menores taxas.

## Preparação dos dados
- O dataset não tem células vazias nem linhas duplicadas, mas usa "unknown" (desconhecido) como valor faltante disfarçado em quatro colunas. Ele foi mantido como categoria própria, porque a ausência da informação carrega sinal: por exemplo, quem tem meio de contato desconhecido adere bem menos.
- A coluna pdays (dias desde o contato anterior) usava -1 para "nunca contatado". Esse código não é um número de dias; no trabalho anterior ele foi separado em um indicador de contato anterior, e no dataset legível deste agente ele aparece como vazio.
- Vazamento de dados: a duração da ligação (duracao_ligacao_s) foi removida do modelo. Ela só é conhecida depois que a ligação termina, quando o cliente já aceitou ou recusou. No trabalho anterior, incluí-la inflaria o AUC de 0,7710 para 0,9182 sem nenhum ganho real.
- As categorias e os nomes das colunas foram traduzidos para português no dataset legível (por exemplo, "married" virou "casado" e "cellular" virou "celular"). O modelo foi treinado diretamente nesse dataset legível, então a tradução não muda os números.

## Sobre o modelo
- O modelo é uma rede neural MLP (MLPClassifier do scikit-learn) com uma camada oculta de 100 neurônios, ativação relu e regularização alpha 0,001, dentro de um Pipeline com StandardScaler nas colunas numéricas e OneHotEncoder nas categóricas. O Pipeline recebe os dados legíveis e faz as transformações sozinho.
- Os hiperparâmetros foram escolhidos por GridSearchCV com validação cruzada estratificada de 5 dobras, testando 48 combinações e usando o AUC como métrica de seleção. A divisão foi 80% treino (8.929 clientes) e 20% teste (2.233 clientes), estratificada, com semente 42.
- O modelo usa 8 atributos: idade, saldo, contatos_campanha, dia_contato, financiamento_imobiliario, tipo_contato, mes_contato e resultado_campanha_anterior. O enunciado permite até 8; o subconjunto foi escolhido por validação cruzada, comparando cinco combinações, e ficou com AUC de validação igual à do modelo anterior com 16 atributos.
- Como o modelo decide: ele calcula a probabilidade de o cliente aderir. Se a probabilidade for de 50% ou mais, a previsão é "sim"; abaixo disso, "não". Probabilidades perto de 50% indicam um caso incerto.
- Explicação para leigos: o modelo aprendeu com milhares de clientes do passado quais combinações de características costumam terminar em adesão, como um vendedor experiente que já fez muitas ligações. Ele não sabe o que o cliente vai fazer; ele diz qual é a chance, com base em clientes parecidos.

## Limitações do modelo
- O modelo acerta cerca de 73% dos casos no teste, mas deixa escapar cerca de 40% dos clientes que de fato aderem (sensibilidade perto de 0,60). Ele é mais confiável para dizer quem NÃO vai aderir do que para encontrar todos os que vão aderir.
- É uma rede neural (caixa-preta): não dá uma justificativa auditável para cada decisão individual, o que pesa em contexto bancário. Uma regressão logística seria mais explicável, mas teve AUC menor nos mesmos atributos.
- Os dados vêm de um único banco português, em campanhas de um período específico (2008 a 2010). Os resultados podem não valer para outros bancos, países ou épocas.
- A divisão treino/teste foi aleatória, não cronológica, embora as campanhas aconteçam em sequência no tempo.
- O limiar de 50% não foi ajustado ao custo de negócio (custo de uma ligação contra o ganho de uma adesão).
- Os casos semelhantes usados para conferir uma previsão vêm do mesmo dataset do treino: a comparação é indicativa, não uma prova independente.
- Valores fora da faixa do dataset (por exemplo, idade acima de 95 ou saldo acima de 81.204 euros) são extrapolações: o modelo nunca viu casos assim.

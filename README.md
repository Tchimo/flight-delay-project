# Previsão de Atrasos e Cancelamentos de Voos — ANAC

Modelo de classificação multiclasse para prever a situação de um voo (Normal, Atrasado ou Cancelado) a partir de dados públicos de voos domésticos da ANAC (Agência Nacional de Aviação Civil), com mais de 1 milhão de registros analisados.

![Feature Importance](visuals/feature_importance_xgb.png)
![Matriz de Confusão](visuals/confusion_matrix_xgb.png)

## O problema

Companhias aéreas e aeroportos precisam antecipar riscos operacionais. Esse projeto responde: **dado o histórico de voos (companhia, rota, horário), é possível prever se um voo terá atraso ou será cancelado?**

## Pipeline de dados

**1. Ingestão e limpeza**
- Consolidação de múltiplos arquivos CSV públicos da ANAC (1.013.233 registros brutos)
- Renomeação e padronização de colunas
- Filtro para voos nacionais e companhias brasileiras (GOL, LATAM, Azul) — com **18,68% de perda de dados documentada e justificada** (voos internacionais/companhias estrangeiras fora do escopo)
- Tratamento de nulos em horários, com perda adicional de apenas 1,85%
- Cálculo de atraso em minutos a partir da diferença entre horário previsto e realizado

**2. Engenharia de features**
- Extração de hora, dia da semana, mês e ano a partir do horário previsto
- Criação de variável "rota" (origem + destino)
- Label encoding para companhia aérea, aeroporto origem e aeroporto destino
- Variável alvo com 3 classes: `NORMAL` (62,1%), `ATRASADO` (36,1%), `CANCELADO` (1,8%)

**3. Modelagem**
Comparação de 5 algoritmos: Random Forest, XGBoost, LightGBM, CatBoost, e Random Forest com balanceamento via SMOTE.

## Resultados

| Modelo | Accuracy | Macro F1 | Recall (Cancelado) |
|---|---|---|---|
| **XGBoost** | 69,2% | 0,476 | 6,3% |
| CatBoost | 68,6% | 0,465 | 5,5% |
| LightGBM | 68,7% | 0,464 | 5,3% |
| Random Forest | 62,8% | 0,464 | 22,1% |
| Random Forest + SMOTE | 64,6% | 0,468 | 11,6% |

XGBoost teve a melhor Accuracy e Macro F1 entre os modelos base, sendo escolhido para as análises seguintes (feature importance, matriz de confusão e validação cruzada).

**Validação cruzada (5-fold estratificado) do XGBoost:** Macro F1 médio de **0,4766 (± 0,0017)** — desvio padrão baixíssimo entre os folds confirma que o resultado é estável e não é fruto de uma divisão treino/teste favorável.

## Limitação honesta: o modelo não prevê bem cancelamentos

Esse é o ponto mais importante da análise, e prefiro ser direto sobre ele em vez de esconder atrás da métrica de accuracy geral.

**A classe `CANCELADO` representa só 1,8% dos voos** (7.936 de 386.909 no treino), e mesmo com class_weight balanceado e SMOTE, o recall dessa classe ficou entre **5,3% e 22,1%** dependendo do modelo — ou seja, o modelo deixa passar a grande maioria dos cancelamentos reais. Olhando a matriz de confusão do XGBoost: dos 1.965 voos realmente cancelados no teste, o modelo identificou corretamente apenas **124** — os outros 1.841 foram classificados como Normal (1.260) ou Atrasado (581).

**O Random Forest puro teve o melhor recall nessa classe (22,1%)**, mas à custa de accuracy geral bem mais baixa (62,8% vs. 69,2% do XGBoost). Curiosamente, ao combinar Random Forest com SMOTE o recall de Cancelado **caiu** para 11,6% (mesmo com o balanceamento sintético), enquanto a accuracy geral melhorou — o que reforça que balanceamento sintético sozinho não resolve o problema de fundo: falta de sinal preditivo real para cancelamento nas features disponíveis.

**Por que isso provavelmente acontece — e uma descoberta relevante:**
- A feature importance do XGBoost mostra que **`hora` (27,4%), `aeroporto origem` (24,4%) e `companhia aérea` (23,2%)** dominam a decisão do modelo — juntas somam quase 75% da importância total. Essas são features que capturam padrões operacionais recorrentes (ex: horário de pico gera mais atraso), mas cancelamento costuma estar associado a **eventos externos e não-recorrentes** (clima severo, greves, problemas técnicos pontuais) que não existem no dataset atual
- **A coluna `ano` teve importância zero** — no recorte de dados usado, ela não carrega nenhum sinal preditivo, o que sugere que os dados cobrem um período muito curto ou homogêneo; vale considerar removê-la em uma próxima iteração
- Ao investigar os nulos que impediam o SMOTE, encontrei algo relevante: **os 10.252 valores nulos em `X_train` se concentram inteiramente nas colunas de tempo (hora, dia_semana, mês, ano)** — não em companhia ou rota. Isso é consistente com a hipótese de que alguns registros têm horário previsto ausente por razões operacionais específicas, o que merece investigação mais profunda em uma próxima iteração (pode ser um sinal indireto de cancelamento, já perdido na imputação por mediana)

**Próximos passos que eu tentaria:**
1. Investigar a fundo os 10.252 registros com horário nulo — se houver relação com cancelamento, isso pode virar uma feature nova em vez de ser apenas imputado
2. Incorporar dados meteorológicos (INMET tem API pública) cruzados por aeroporto e data
3. Buscar dados de greves/eventos operacionais conhecidos no período
4. Testar um modelo binário separado (Cancelado vs. Não-Cancelado) em vez de multiclasse, que costuma lidar melhor com desbalanceamento extremo
5. Remover a feature `ano` (importância zero) e reavaliar se isso afeta o desempenho
6. Explorar features de idade/manutenção da aeronave, se disponíveis publicamente

## Validação cruzada

Para checar se os resultados do XGBoost não eram fruto de uma divisão de treino/teste favorável, validei com 5-fold cross-validation estratificado (mantendo a proporção das classes em cada fold), usando Macro F1 como métrica.

**Resultado:** Macro F1 por fold: [0,478 / 0,478 / 0,477 / 0,476 / 0,474] — **média de 0,4766 (± 0,0017)**. A baixíssima variação entre folds confirma que o desempenho do modelo é consistente e não depende de uma divisão específica dos dados.

## Ferramentas utilizadas

- **Python** — pandas, numpy
- **scikit-learn** — train_test_split, métricas, cross-validation, RandomForestClassifier
- **XGBoost, LightGBM, CatBoost** — modelos de gradient boosting
- **imbalanced-learn (SMOTE)** — balanceamento de classes
- **matplotlib** — visualizações

## Como rodar o projeto

1. Clone este repositório
2. Instale as dependências:
   ```
   pip install pandas numpy scikit-learn xgboost lightgbm catboost imbalanced-learn matplotlib
   ```
3. Os dados brutos da ANAC (CSVs públicos, disponíveis em [dados.gov.br](https://www.gov.br/anac/pt-br)) devem estar na pasta `data/anac/`
4. Abra `flight_delay_corrigido.ipynb` no Jupyter ou Google Colab e execute todas as células em ordem

---

📎 Dados públicos: ANAC (Agência Nacional de Aviação Civil)

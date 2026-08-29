# Previsão de Atrasos e Cancelamentos de Voos — ANAC

Modelo de classificação multiclasse para prever a situação de um voo (Normal, Atrasado ou Cancelado) a partir de dados públicos de voos domésticos da ANAC (Agência Nacional de Aviação Civil), com mais de 1 milhão de registros analisados.

![Feature Importance](visuals/feature_importance_xgb.png)
![Matriz de Confusão](visuals/confusion_matrix_xgb.png)
<!-- Gere essas imagens rodando o notebook corrigido — elas são salvas automaticamente nas células de Feature Importance e Matriz de Confusão -->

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
| **XGBoost** | 69,5% | 0,465 | 6% |
| CatBoost | 69,0% | 0,454 | — |
| LightGBM | 69,1% | 0,450 | 5% |
| Random Forest | 63,2% | 0,462 | 22% |

XGBoost teve a melhor Accuracy e Macro F1 entre os modelos base, sendo escolhido para as análises seguintes (feature importance, matriz de confusão e validação cruzada).

## Limitação honesta: o modelo não prevê bem cancelamentos

Esse é o ponto mais importante da análise, e prefiro ser direto sobre ele em vez de esconder atrás da métrica de accuracy geral.

**A classe `CANCELADO` representa só 1,8% dos voos**, e mesmo com class_weight balanceado e tentativa de SMOTE, o recall dessa classe ficou entre 5% e 22% dependendo do modelo — ou seja, **o modelo deixa passar a grande maioria dos cancelamentos reais**. O Random Forest puro teve o melhor recall nessa classe (22%), mas à custa de accuracy geral mais baixa, o que mostra o trade-off clássico entre sensibilidade à classe minoritária e desempenho médio.

**Por que isso provavelmente acontece:**
- As features disponíveis (companhia, rota, hora, dia, mês) capturam padrões operacionais recorrentes (ex: horários de pico geram mais atraso), mas cancelamento costuma estar associado a **eventos externos e não-recorrentes** — condições climáticas severas, greves, problemas técnicos de aeronave específica, decisões pontuais da companhia — que não existem no dataset atual
- Com apenas ~15 mil exemplos de cancelamento em mais de 800 mil voos, mesmo técnicas de balanceamento como SMOTE têm limite: elas replicam/interpolam padrões existentes, mas não inventam a informação causal que está faltando

**Próximos passos que eu tentaria:**
1. Incorporar dados meteorológicos (INMET tem API pública) cruzados por aeroporto e data
2. Buscar dados de greves/eventos operacionais conhecidos no período
3. Testar um modelo binário separado (Cancelado vs. Não-Cancelado) em vez de multiclasse, que costuma lidar melhor com desbalanceamento extremo
4. Explorar features de idade/manutenção da aeronave, se disponíveis publicamente

## Validação cruzada

Para checar se os resultados do XGBoost não eram fruto de uma divisão de treino/teste favorável, validei com 5-fold cross-validation estratificado (mantendo a proporção das classes em cada fold), usando Macro F1 como métrica.

<!-- Preencha com o resultado real após rodar a célula de cross_val_score no notebook -->
*Resultado: ver saída da célula "Validação Cruzada — XGBoost" no notebook (Macro F1 médio ± desvio padrão entre os 5 folds).*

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

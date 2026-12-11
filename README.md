# Previsão de Churn em Telefonia com Machine Learning

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/andrezzxp/previsao-churn-telecom/blob/main/notebooks/previsao_churn.ipynb)

Este é um modelo de classificação que identifica **quais clientes de uma operadora de telefonia vão cancelar o serviço** (churn) antes que isso aconteça. Com essa informação, a área de retenção consegue agir a tempo, com uma oferta, um desconto ou a migração para um contrato mais longo.

O modelo final encontra **cerca de 8 em cada 10 clientes que vão cancelar** (recall de 79%, AUC de 0,84).

## Resultados

| Modelo | Acurácia (treino) | Acurácia (teste) | Recall (churn) | Precisão (churn) | AUC |
|---|---|---|---|---|---|
| Dummy (referência) | 0,735 | 0,735 | 0,000 | 0,000 | 0,500 |
| Árvore de Decisão | 0,776 | 0,768 | 0,732 | 0,546 | 0,834 |
| Random Forest padrão | 0,997 | 0,784 | 0,493 | 0,615 | 0,823 |
| **Random Forest ajustada** | **0,786** | **0,764** | **0,790** | **0,538** | **0,844** |

- O **Dummy** tem 73,5% de acurácia sem identificar nenhum cliente que cancela. Por causa do desbalanceamento das classes (26,5% de churn), a acurácia não serve como métrica principal.
- A **Random Forest padrão** decorou o treino (*overfitting*): acerta 99,7% no treino e só encontra 49% dos clientes que cancelam no teste.
- A **Random Forest ajustada** (`max_depth=8`, `min_samples_leaf=5`, `class_weight='balanced'`) foi a escolhida. Ela não tem overfitting e tem o maior recall e a maior AUC.

**Métrica principal: recall da classe churn.** O erro mais caro para o negócio é o falso negativo, ou seja, deixar passar um cliente que vai cancelar. Dos 467 clientes que cancelaram no conjunto de teste, o modelo identificou 369.

![Matriz de confusão e curva ROC](imagens/matriz_confusao_roc.png)

## O que os dados mostram

O tipo de contrato é o fator mais forte: **42,7%** dos clientes com contrato mensal cancelam, contra 11,3% no contrato de um ano e 2,8% no de dois anos.

![Churn por tipo de contrato](imagens/churn_por_contrato.png)

O perfil de risco é o cliente **novo** (mediana de 10 meses de casa, contra 38 de quem fica), com **contrato mensal**, **internet por fibra óptica**, que paga por **cheque digital** e **não contrata suporte técnico nem segurança online**. As variáveis mais importantes do modelo confirmam essa análise:

![Importância das variáveis](imagens/importancia_variaveis.png)

## Recomendações para o negócio

- Incentivar a migração de clientes mensais para contratos de 1 ou 2 anos (por exemplo, com desconto na troca).
- Criar um acompanhamento especial nos primeiros 12 meses do cliente.
- Investigar a satisfação dos clientes de fibra óptica.
- Estimular formas de pagamento automáticas (cartão ou débito) no lugar do cheque digital.
- Oferecer suporte técnico e segurança online como benefícios de retenção.

## Etapas do projeto

1. **Dataset:** 7.043 clientes e 18 colunas, sem valores ausentes. As 58 linhas duplicadas foram mantidas, porque a base não tem ID de cliente e perfis idênticos podem ser pessoas diferentes.
2. **Análise exploratória:** distribuição do alvo, variáveis numéricas, taxa de churn por categoria e correlação.
3. **Pré-processamento:** alvo convertido para 0/1, *one-hot encoding* com `pd.get_dummies(drop_first=True)` (de 17 para 28 colunas) e divisão estratificada 75/25.
4. **Modelagem:** comparação de 4 modelos com `class_weight='balanced'` para lidar com o desbalanceamento.
5. **Avaliação:** recall, precisão, AUC, matriz de confusão, curva ROC e importância das variáveis.

## Tecnologias

Python · pandas · NumPy · scikit-learn · Matplotlib · seaborn · Google Colab

## Como executar

O jeito mais rápido é clicar em **Abrir no Colab**, no topo desta página, e rodar todas as células. O notebook baixa os dados sozinho.

Para rodar na sua máquina:

```bash
git clone https://github.com/andrezzxp/previsao-churn-telecom.git
cd previsao-churn-telecom
pip install -r requirements.txt
jupyter notebook notebooks/previsao_churn.ipynb
```

## Dados

Os dados são a base pública *Telco Customer Churn*, na versão traduzida para português pela Alura no curso *Classificação por trás dos panos*. O notebook lê o arquivo direto do [repositório da Alura](https://github.com/alura-cursos/ML_Classificacao_por_tras_dos_panos), por isso ele não está incluído aqui.

## Autor

**André Alisson** — [GitHub](https://github.com/andrezzxp) · [LinkedIn](https://www.linkedin.com/in/andrechalegre/)

Projeto desenvolvido na disciplina de Machine Learning do curso de Análise e Desenvolvimento de Sistemas (UNINASSAU).

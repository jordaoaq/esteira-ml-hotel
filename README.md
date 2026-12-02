# Esteira de ML — Previsão de cancelamento de reservas de hotel

Notebook que implementa uma esteira completa de aprendizado de máquina (da preparação dos dados à predição com o modelo implantado) para um problema de **classificação**: prever se uma reserva de hotel será cancelada.

- **Base:** [Hotel Booking Demand (Kaggle)](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) — 119.390 reservas de dois hotéis em Portugal (2015–2017).
- **Modelo:** Random Forest (scikit-learn) em um `Pipeline` com codificação one-hot.
- **Resultado:** acurácia de **83,7%** no conjunto de teste (linha de base: 72,2%).

## Etapas da esteira (`esteira_ml_cancelamento_hotel.ipynb`)

1. Carga dos dados
2. Estatísticas descritivas
3. Transformações em colunas (remoção de vazamento de dados, novas colunas, redução de cardinalidade)
4. Transformações em linhas (remoção de duplicatas e de registros inválidos)
5. Divisão em treino (70%), validação (15%) e teste (15%)
6. Treinamento e escolha de hiperparâmetro pela validação
7. Matriz de confusão e acurácia no teste
8. Predição de uma nova reserva com o modelo salvo e recarregado (`joblib`)

## Como reproduzir

Requisitos: Python 3.10+ e acesso à internet (o notebook baixa o CSV automaticamente, sem precisar de conta no Kaggle).

```bash
git clone https://github.com/jordaoaq/esteira-ml-hotel.git
cd esteira-ml-hotel
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook esteira_ml_cancelamento_hotel.ipynb
```

No Jupyter, use **Run → Run All Cells**. A execução leva cerca de 1 a 2 minutos.

Alternativa sem abrir o navegador:

```bash
jupyter nbconvert --to notebook --execute --inplace esteira_ml_cancelamento_hotel.ipynb
```

O arquivo `modelo_cancelamento.joblib` (~450 MB) é gerado na execução e não é versionado.

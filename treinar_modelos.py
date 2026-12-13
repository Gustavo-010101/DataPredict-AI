import os
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from database import carregar_vendas

from machine_learning import (
    FEATURES,
    preparar_dados,
    separar_dados,
    criar_modelos
)


os.makedirs("modelos", exist_ok=True)
os.makedirs("resultados", exist_ok=True)


def calcular_metricas(real, previsto):

    real = np.asarray(real)
    previsto = np.asarray(previsto)

    mae = mean_absolute_error(real, previsto)

    rmse = np.sqrt(
        mean_squared_error(real, previsto)
    )

    validos = real != 0

    mape = (
        np.mean(
            np.abs(
                (real[validos] - previsto[validos])
                / real[validos]
            )
        ) * 100
        if validos.any()
        else np.nan
    )

    r2 = r2_score(real, previsto)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape,
        "R2": r2
    }


print("=" * 60)
print("DATAPREDICT AI - TREINAMENTO DOS MODELOS")
print("=" * 60)

df = carregar_vendas()

diario = preparar_dados(df)

(
    X_treino,
    X_teste,
    y_treino,
    y_teste,
    treino,
    teste
) = separar_dados(diario)

modelos = criar_modelos()

resultados = []

previsoes = pd.DataFrame({
    "data": teste["data"].values,
    "real": y_teste.values
})


# Modelo de referência

baseline = X_teste["media_7"].values

metricas = calcular_metricas(
    y_teste,
    baseline
)

resultados.append({
    "Modelo": "Média dos últimos 7 dias",
    **metricas
})

previsoes["Média dos últimos 7 dias"] = baseline


# Treinamento dos modelos

for nome, modelo in modelos.items():

    print(f"\nTreinando: {nome}")

    modelo.fit(X_treino, y_treino)

    previsto = modelo.predict(X_teste)

    previsto = np.maximum(previsto, 0)

    metricas = calcular_metricas(
        y_teste,
        previsto
    )

    resultados.append({
        "Modelo": nome,
        **metricas
    })

    previsoes[nome] = previsto

    print(f"MAE: R$ {metricas['MAE']:,.2f}")
    print(f"RMSE: R$ {metricas['RMSE']:,.2f}")
    print(f"MAPE: {metricas['MAPE']:.2f}%")
    print(f"R²: {metricas['R2']:.4f}")


# Comparação dos resultados

ranking = pd.DataFrame(resultados)

ranking = ranking.sort_values(
    "MAE"
).reset_index(drop=True)

print("\n" + "=" * 60)
print("RANKING DOS MODELOS")
print("=" * 60)

print(ranking.round(4).to_string(index=False))

melhor_nome = ranking.iloc[0]["Modelo"]

print(f"\nMelhor método pelo MAE: {melhor_nome}")


# Salvar modelos treinados

for nome, modelo in modelos.items():

    nomes_arquivos = {
        "Random Forest": "random_forest.joblib",
        "Regressão Linear": "regressao_linear.joblib",
        "Gradient Boosting": "gradient_boosting.joblib",
        "Ridge": "ridge.joblib"
    }

    arquivo = nomes_arquivos[nome]

    joblib.dump(
        modelo,
        os.path.join("modelos", arquivo)
    )


# Salvar melhor modelo de Machine Learning

ranking_ml = ranking[
    ranking["Modelo"].isin(modelos.keys())
]

melhor_ml = ranking_ml.iloc[0]["Modelo"]

joblib.dump(
    modelos[melhor_ml],
    "modelos/melhor_modelo.joblib"
)

print(f"Melhor modelo de ML: {melhor_ml}")


# Salvar resultados

ranking.to_csv(
    "resultados/metricas_modelos.csv",
    index=False,
    encoding="utf-8-sig"
)

previsoes.to_csv(
    "resultados/previsoes_teste.csv",
    index=False,
    encoding="utf-8-sig"
)


# Gráfico de valores reais e previstos

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=previsoes["data"],
    y=previsoes["real"],
    name="Faturamento real",
    mode="lines",
    line=dict(color="#38BDF8", width=2)
))

fig.add_trace(go.Scatter(
    x=previsoes["data"],
    y=previsoes["Random Forest"],
    name="Random Forest",
    mode="lines",
    line=dict(color="#22C55E", width=2)
))

fig.add_trace(go.Scatter(
    x=previsoes["data"],
    y=previsoes["Regressão Linear"],
    name="Regressão Linear",
    mode="lines",
    line=dict(color="#F59E0B", width=2)
))

fig.add_trace(go.Scatter(
    x=previsoes["data"],
    y=previsoes["Média dos últimos 7 dias"],
    name="Modelo de referência",
    mode="lines",
    line=dict(
        color="#94A3B8",
        width=2,
        dash="dot"
    )
))

fig.add_trace(go.Scatter(
    x=previsoes["data"],
    y=previsoes["Gradient Boosting"],
    name="Gradient Boosting",
    mode="lines",
    line=dict(color="#A855F7", width=2)
))

fig.add_trace(go.Scatter(
    x=previsoes["data"],
    y=previsoes["Ridge"],
    name="Ridge",
    mode="lines",
    line=dict(color="#EC4899", width=2)
))

fig.update_layout(
    title="DataPredict AI - Real x Previsto",
    template="plotly_dark",
    xaxis_title="Período",
    yaxis_title="Faturamento (R$)",
    hovermode="x unified"
)

fig.write_html(
    "resultados/comparacao_modelos.html"
)

print("\nModelos salvos com sucesso!")
print("Resultados exportados com sucesso!")
print("Treinamento concluído!")

fig.show()
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.dummy import DummyRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def treinar_modelos_personalizados(
    df,
    alvo,
    variaveis,
    percentual_teste=0.2
):

    if not variaveis:
        raise ValueError(
            "Selecione pelo menos uma variável."
        )

    if alvo in variaveis:
        raise ValueError(
            "A variável alvo não pode ser utilizada "
            "como variável explicativa."
        )

    dados = df[variaveis + [alvo]].copy()

    dados[alvo] = pd.to_numeric(
        dados[alvo],
        errors="coerce"
    )

    dados = dados.replace(
        [np.inf, -np.inf],
        np.nan
    )

    dados = dados.dropna(subset=[alvo])

    if len(dados) < 100:
        raise ValueError(
            "São necessários pelo menos "
            "100 registros válidos."
        )


    if dados[alvo].nunique() < 2:
        raise ValueError(
            "A variável alvo precisa apresentar variação."
        )

    if len(dados) > 20000:
        dados = dados.sample(
            20000,
            random_state=42
        )

    X = dados[variaveis].copy()
    y = dados[alvo]

    numericas = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categoricas = [
        coluna for coluna in X.columns
        if coluna not in numericas
    ]

    for coluna in categoricas:

        if X[coluna].nunique() > 100:
            raise ValueError(
                f"A coluna {coluna} possui muitas "
                "categorias distintas. Remova-a."
            )

        X[coluna] = (
            X[coluna]
            .astype("string")
            .fillna("Não informado")
            .astype(str)
        )

    X_treino, X_teste, y_treino, y_teste = (
        train_test_split(
            X,
            y,
            test_size=percentual_teste,
            random_state=42
        )
    )

    resultados = []
    modelos_treinados = {}
    previsoes = {}

    modelos = {
        "Modelo de referência": DummyRegressor(
            strategy="mean"
        ),

        "Regressão Linear": LinearRegression(),

        "Ridge": Ridge(alpha=1.0),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=12,
            random_state=42,
            n_jobs=2
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            random_state=42
        )
    }

    for nome, modelo in modelos.items():

        preprocessador = ColumnTransformer([
            (
                "numericas",
                Pipeline([
                    (
                        "preenchimento",
                        SimpleImputer(strategy="median")
                    ),
                    ("escala", StandardScaler())
                ]),
                numericas
            ),
            (
                "categoricas",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                categoricas
            )
        ])

        pipeline = Pipeline([
            ("preprocessamento", preprocessador),
            ("modelo", modelo)
        ])

        pipeline.fit(X_treino, y_treino)

        previsto = pipeline.predict(X_teste)

        mae = mean_absolute_error(
            y_teste, previsto
        )

        rmse = np.sqrt(
            mean_squared_error(y_teste, previsto)
        )

        r2 = r2_score(y_teste, previsto)

        resultados.append({
            "Modelo": nome,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

        modelos_treinados[nome] = pipeline

        previsoes[nome] = pd.DataFrame({
            "Real": y_teste.to_numpy(),
            "Previsto": previsto
        })

    ranking = pd.DataFrame(
        resultados
    ).sort_values("MAE").reset_index(drop=True)

    melhor_modelo = ranking.iloc[0]["Modelo"]

    return {
        "ranking": ranking,
        "melhor_modelo": melhor_modelo,
        "modelo": modelos_treinados[melhor_modelo],
        "previsoes": previsoes[melhor_modelo],
        "total_treino": len(X_treino),
        "total_teste": len(X_teste)
    }
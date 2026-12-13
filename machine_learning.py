import numpy as np
import pandas as pd
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from database import carregar_vendas


FEATURES = [
    "tendencia",
    "mes",
    "dia_semana",
    "fim_semana",
    "black_friday",
    "natal",
    "dia_das_maes",
    "seno_anual",
    "cosseno_anual",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_30",
    "media_7",
    "media_30"
]


def preparar_dados(df):

    diario = (
        df.set_index("data_venda")["valor_total"]
        .resample("D")
        .sum()
        .reset_index()
    )

    diario.columns = ["data", "faturamento"]

    diario["tendencia"] = (
        diario["data"] - diario["data"].min()
    ).dt.days

    diario["mes"] = diario["data"].dt.month

    diario["dia_semana"] = (
        diario["data"].dt.dayofweek
    )

    diario["fim_semana"] = (
        diario["dia_semana"] >= 5
    ).astype(int)

    diario["black_friday"] = (
        diario["mes"] == 11
    ).astype(int)

    diario["natal"] = (
        diario["mes"] == 12
    ).astype(int)

    diario["dia_das_maes"] = (
        diario["mes"] == 5
    ).astype(int)

    diario["seno_anual"] = np.sin(
        2 * np.pi * diario["tendencia"] / 365.25
    )

    diario["cosseno_anual"] = np.cos(
        2 * np.pi * diario["tendencia"] / 365.25
    )

    for dias in [1, 7, 14, 30]:

        diario[f"lag_{dias}"] = (
            diario["faturamento"].shift(dias)
        )

    diario["media_7"] = (
        diario["faturamento"]
        .shift(1)
        .rolling(7)
        .mean()
    )

    diario["media_30"] = (
        diario["faturamento"]
        .shift(1)
        .rolling(30)
        .mean()
    )

    diario = diario.dropna().reset_index(drop=True)

    return diario


def separar_dados(diario):

    limite = int(len(diario) * 0.80)

    treino = diario.iloc[:limite].copy()

    teste = diario.iloc[limite:].copy()

    X_treino = treino[FEATURES]

    y_treino = treino["faturamento"]

    X_teste = teste[FEATURES]

    y_teste = teste["faturamento"]

    return (
        X_treino,
        X_teste,
        y_treino,
        y_teste,
        treino,
        teste
    )


def criar_modelos():

    modelos = {
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1
        ),

        "Regressão Linear": LinearRegression(),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.03,
            max_depth=3,
            min_samples_leaf=5,
            subsample=0.8,
            random_state=42
        ),

        "Ridge": make_pipeline(
            StandardScaler(),
            Ridge(alpha=10.0)
        )
    }

    return modelos
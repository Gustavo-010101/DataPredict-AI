import pandas as pd
import numpy as np

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def preparar_serie(
    df,
    coluna_data,
    coluna_valor,
    agregacao="Soma",
    preencher_zero=False
):

    dados = df[
        [coluna_data, coluna_valor]
    ].copy()

    dados[coluna_data] = pd.to_datetime(
        dados[coluna_data],
        errors="coerce"
    )

    dados[coluna_valor] = pd.to_numeric(
        dados[coluna_valor],
        errors="coerce"
    )

    dados = dados.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    if dados.empty:
        raise ValueError(
            "Nenhum registro válido encontrado."
        )

    dados[coluna_data] = (
        dados[coluna_data].dt.normalize()
    )

    agrupado = dados.groupby(
        coluna_data
    )[coluna_valor]

    if agregacao == "Média":

        serie = agrupado.mean()

    else:

        serie = agrupado.sum()

    serie = serie.sort_index().asfreq("D")

    if len(serie) > 10000:

        raise ValueError(
            "O período histórico é muito extenso."
        )

    if serie.isna().any():

        if preencher_zero and agregacao == "Soma":

            serie = serie.fillna(0)

        else:

            raise ValueError(
                "Existem dias sem registros. "
                "Verifique a continuidade da série."
            )

    return serie


def criar_variaveis(datas, inicio):

    datas = pd.DatetimeIndex(datas)

    return pd.DataFrame({

        "tendencia": (datas - inicio).days,

        "mes_seno": np.sin(
            2 * np.pi * datas.month / 12
        ),

        "mes_cosseno": np.cos(
            2 * np.pi * datas.month / 12
        ),

        "semana_seno": np.sin(
            2 * np.pi * datas.dayofweek / 7
        ),

        "semana_cosseno": np.cos(
            2 * np.pi * datas.dayofweek / 7
        ),

        "dia_mes": datas.day,

        "fim_semana": (
            datas.dayofweek >= 5
        ).astype(int)

    })


def gerar_previsao_temporal(
    df,
    coluna_data,
    coluna_valor,
    horizonte=30,
    agregacao="Soma",
    preencher_zero=False
):

    if horizonte not in [30, 60, 90]:

        raise ValueError(
            "Selecione 30, 60 ou 90 dias."
        )

    serie = preparar_serie(
        df,
        coluna_data,
        coluna_valor,
        agregacao,
        preencher_zero
    )

    if len(serie) < 90 + horizonte:

        raise ValueError(
            f"São necessários pelo menos "
            f"{90 + horizonte} dias de histórico."
        )

    inicio = serie.index.min()

    treino = serie.iloc[:-horizonte]

    teste = serie.iloc[-horizonte:]

    X_treino = criar_variaveis(
        treino.index,
        inicio
    )

    X_teste = criar_variaveis(
        teste.index,
        inicio
    )

    modelos = {

        "Ridge": make_pipeline(
            StandardScaler(),
            Ridge(alpha=1.0)
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=2
        )

    }

    resultados = []

    def avaliar(nome, previsto):

        resultados.append({

            "Modelo": nome,

            "MAE": mean_absolute_error(
                teste, previsto
            ),

            "RMSE": np.sqrt(
                mean_squared_error(
                    teste, previsto
                )
            ),

            "R2": r2_score(
                teste, previsto
            )

        })

    referencia = np.repeat(
        treino.tail(7).mean(),
        len(teste)
    )

    avaliar(
        "Média dos últimos 7 dias",
        referencia
    )

    for nome, modelo in modelos.items():

        modelo.fit(X_treino, treino)

        previsto = modelo.predict(X_teste)

        avaliar(nome, previsto)

    ranking = pd.DataFrame(
        resultados
    ).sort_values(
        "MAE"
    ).reset_index(drop=True)

    melhor = ranking.iloc[0]["Modelo"]

    datas_futuras = pd.date_range(
        start=serie.index.max()
        + pd.Timedelta(days=1),
        periods=horizonte,
        freq="D"
    )

    if melhor == "Média dos últimos 7 dias":

        previsao = np.repeat(
            serie.tail(7).mean(),
            horizonte
        )

    else:

        modelo = modelos[melhor]

        X_completo = criar_variaveis(
            serie.index,
            inicio
        )

        modelo.fit(X_completo, serie)

        X_futuro = criar_variaveis(
            datas_futuras,
            inicio
        )

        previsao = modelo.predict(X_futuro)

    historico = pd.DataFrame({

        "Data": serie.index,

        "Valor": serie.values

    })

    futuro = pd.DataFrame({

        "Data": datas_futuras,

        "Previsão": previsao

    })

    return {

        "historico": historico,

        "previsoes": futuro,

        "ranking": ranking,

        "melhor_modelo": melhor,

        "total_previsto": float(
            previsao.sum()
        ),

        "media_prevista": float(
            previsao.mean()
        ),

        "maior_valor_previsto": float(
            previsao.max()
        ),

        "dias_historicos": len(serie),

        "horizonte": horizonte,

        "agregacao": agregacao

    }
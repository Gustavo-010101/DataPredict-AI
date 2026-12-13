import numpy as np
import pandas as pd

from database import carregar_vendas

from machine_learning import (
    FEATURES,
    preparar_dados,
    criar_modelos
)


def gerar_previsao(modelo, historico, dias):

    historico = historico.sort_index()

    valores = historico.tolist()

    data_inicial = historico.index.min()
    ultima_data = historico.index.max()

    resultados = []

    for i in range(1, dias + 1):

        data = ultima_data + pd.Timedelta(days=i)

        tendencia = (data - data_inicial).days

        atributos = {
            "tendencia": tendencia,
            "mes": data.month,
            "dia_semana": data.dayofweek,
            "fim_semana": int(data.dayofweek >= 5),
            "black_friday": int(data.month == 11),
            "natal": int(data.month == 12),
            "dia_das_maes": int(data.month == 5),

            "seno_anual": np.sin(
                2 * np.pi * tendencia / 365.25
            ),

            "cosseno_anual": np.cos(
                2 * np.pi * tendencia / 365.25
            ),

            "lag_1": valores[-1],
            "lag_7": valores[-7],
            "lag_14": valores[-14],
            "lag_30": valores[-30],

            "media_7": np.mean(valores[-7:]),
            "media_30": np.mean(valores[-30:])
        }

        X = pd.DataFrame(
            [atributos],
            columns=FEATURES
        )

        if modelo is None:
            previsto = float(atributos["media_7"])
        else:
            previsto = float(modelo.predict(X)[0])

        previsto = max(0, previsto)

        valores.append(previsto)

        resultados.append({
            "data": data,
            "faturamento_previsto": round(previsto, 2)
        })

    return pd.DataFrame(resultados)


def obter_historico(df):

    return (
        df.set_index("data_venda")["valor_total"]
        .resample("D")
        .sum()
    )


if __name__ == "__main__":

    print("=" * 60)
    print("DATAPREDICT AI - PREVISÕES FUTURAS")
    print("=" * 60)

    df = carregar_vendas()

    diario = preparar_dados(df)

    historico = obter_historico(df)

    modelo = criar_modelos()["Ridge"]
    modelo.fit(
        diario[FEATURES],
        diario["faturamento"]
    )

    previsao = gerar_previsao(
        modelo,
        historico,
        90
    )

    for dias in [30, 60, 90]:

        periodo = previsao.head(dias)

        total = periodo["faturamento_previsto"].sum()

        media = periodo["faturamento_previsto"].mean()

        print(f"\nPREVISÃO PARA {dias} DIAS")

        print(f"Faturamento previsto: R$ {total:,.2f}")

        print(f"Média diária: R$ {media:,.2f}")

        print(
            "Período:",
            periodo["data"].min().strftime("%d/%m/%Y"),
            "até",
            periodo["data"].max().strftime("%d/%m/%Y")
        )

    previsao.to_csv(
        "resultados/previsao_futura.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nPrevisões geradas com sucesso!")
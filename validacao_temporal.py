import os
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from database import carregar_vendas

from machine_learning import (
    FEATURES,
    preparar_dados,
    criar_modelos
)

from previsao import (
    gerar_previsao,
    obter_historico
)


os.makedirs("resultados", exist_ok=True)

df = carregar_vendas()

historico = obter_historico(df)

horizontes = [30, 60, 90]

resultados = []

# Seis datas de corte para validação temporal

datas_corte = pd.to_datetime([
    "2024-06-30",
    "2024-09-30",
    "2024-12-31",
    "2025-03-31",
    "2025-06-30",
    "2025-09-30"
])

print("=" * 60)
print("DATAPREDICT AI - VALIDAÇÃO TEMPORAL")
print("=" * 60)

for corte in datas_corte:

    print(f"\nValidando data de corte: {corte.date()}")

    df_treino = df[
        df["data_venda"] <= corte
    ].copy()

    diario_treino = preparar_dados(df_treino)

    historico_treino = historico.loc[:corte]

    modelos = criar_modelos()

    modelos["Média dos últimos 7 dias"] = None

    for nome, modelo in modelos.items():

        if modelo is not None:

            modelo.fit(
                diario_treino[FEATURES],
                diario_treino["faturamento"]
            )

        previsao = gerar_previsao(
            modelo,
            historico_treino,
            90
        )

        for dias in horizontes:

            periodo = previsao.head(dias).copy()

            real = historico.reindex(
                periodo["data"]
            ).to_numpy()

            previsto = periodo[
                "faturamento_previsto"
            ].to_numpy()

            if np.isnan(real).any():
                continue

            mae = mean_absolute_error(
                real, previsto
            )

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

            total_real = real.sum()

            total_previsto = previsto.sum()

            erro_total = (
                abs(total_real - total_previsto)
                / total_real * 100
                if total_real != 0
                else np.nan
            )

            resultados.append({
                "Data_corte": corte.date(),
                "Modelo": nome,
                "Horizonte": dias,
                "MAE": mae,
                "RMSE": rmse,
                "MAPE": mape,
                "R2": r2,
                "Total_real": total_real,
                "Total_previsto": total_previsto,
                "Erro_total_percentual": erro_total
            })

        print(f"Concluído: {nome}")


detalhes = pd.DataFrame(resultados)

resumo = (
    detalhes.groupby(
        ["Modelo", "Horizonte"],
        as_index=False
    )[
        [
            "MAE",
            "RMSE",
            "MAPE",
            "R2",
            "Erro_total_percentual"
        ]
    ]
    .mean()
    .sort_values(["Horizonte", "MAE"])
)

print("\n" + "=" * 60)
print("RESULTADOS DA VALIDAÇÃO TEMPORAL")
print("=" * 60)

for dias in horizontes:

    tabela = resumo[
        resumo["Horizonte"] == dias
    ]

    print(f"\nPREVISÃO DE {dias} DIAS")

    print(
        tabela.round(2).to_string(index=False)
    )

    melhor = tabela.iloc[0]["Modelo"]

    print(f"\nMelhor método pelo MAE: {melhor}")


detalhes.to_csv(
    "resultados/backtesting_detalhado.csv",
    index=False,
    encoding="utf-8-sig"
)

resumo.to_csv(
    "resultados/backtesting_resumo.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nValidação temporal concluída com sucesso!")
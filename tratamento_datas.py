import pandas as pd
import re


def converter_datas(serie):

    texto = serie.astype("string").str.strip()

    datas = pd.to_datetime(
        texto,
        format="mixed",
        dayfirst=True,
        errors="coerce"
    )

    formato_iso = texto.str.match(
        r"^\d{4}[-/]\d{2}[-/]\d{2}",
        na=False
    )

    if formato_iso.any():

        datas.loc[formato_iso] = pd.to_datetime(
            texto.loc[formato_iso],
            format="mixed",
            dayfirst=False,
            yearfirst=True,
            errors="coerce"
        )

    return datas


def detectar_colunas_data(df):

    df = df.copy()

    for coluna in df.columns:

        if pd.api.types.is_datetime64_any_dtype(
            df[coluna]
        ):
            continue

        if pd.api.types.is_numeric_dtype(
            df[coluna]
        ):
            continue

        valores = df[coluna].dropna()

        if valores.empty:
            continue

        texto = valores.astype("string").str.strip()

        nome = coluna.lower()

        nome_sugere_data = bool(
            re.search(
                r"data|date|nascimento|timestamp",
                nome
            )
        )

        formato_data = texto.str.match(
            r"^\d{1,4}[-/]\d{1,2}[-/]\d{1,4}",
            na=False
        ).mean()

        if nome_sugere_data or formato_data >= 0.9:

            datas = converter_datas(df[coluna])

            taxa = (
                datas.notna().sum()
                / len(valores)
            )

            if taxa == 1.0:

                df[coluna] = datas

    return df


def extrair_caracteristicas_temporais(
    df,
    coluna_data
):

    df = df.copy()

    datas = converter_datas(df[coluna_data])

    df[f"{coluna_data}_ano"] = datas.dt.year

    df[f"{coluna_data}_mes"] = datas.dt.month

    df[f"{coluna_data}_dia"] = datas.dt.day

    df[f"{coluna_data}_dia_semana"] = (
        datas.dt.dayofweek
    )

    df[f"{coluna_data}_trimestre"] = (
        datas.dt.quarter
    )

    df[f"{coluna_data}_semana"] = (
        datas.dt.isocalendar().week
    )

    df[f"{coluna_data}_fim_semana"] = (
        (datas.dt.dayofweek >= 5)
        .where(datas.notna())
        .astype("Int64")
    )

    return df
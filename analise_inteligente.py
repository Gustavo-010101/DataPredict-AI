import pandas as pd
import numpy as np
from io import BytesIO
from tratamento_datas import detectar_colunas_data

def carregar_csv_generico(arquivo):

    conteudo = arquivo.getvalue()

    if len(conteudo) > 20 * 1024 * 1024:
        raise ValueError(
            "O tamanho máximo permitido é de 20 MB."
        )

    df = None

    for encoding in ["utf-8-sig", "cp1252", "latin1"]:

        try:

            df = pd.read_csv(
                BytesIO(conteudo),
                sep=None,
                engine="python",
                encoding=encoding
            )

            break

        except UnicodeDecodeError:
            continue

    if df is None:
        raise ValueError(
            "Não foi possível interpretar o arquivo."
        )

    if df.empty:
        raise ValueError("O arquivo está vazio.")

    df.columns = df.columns.str.strip()

    for coluna in df.columns:

        if pd.api.types.is_object_dtype(df[coluna]):

            valores = df[coluna].dropna()

            if valores.empty:
                continue

            # Identificação de colunas numéricas

            numericos = pd.to_numeric(
                valores,
                errors="coerce"
            )

            if numericos.notna().all():

                df[coluna] = pd.to_numeric(
                    df[coluna],
                    errors="coerce"
                )

                continue

            # Identificação de datas

            nome = coluna.lower()

            if any(
                termo in nome
                for termo in ["data", "date", "nascimento"]
            ):

                datas = pd.to_datetime(
                    valores,
                    format="mixed",
                    dayfirst=True,
                    errors="coerce"
                )

                if datas.notna().all():

                    df[coluna] = pd.to_datetime(
                        df[coluna],
                        format="mixed",
                        dayfirst=True,
                        errors="coerce"
                    )

    df = detectar_colunas_data(df)

    return df


def analisar_qualidade(df):

    total_celulas = df.shape[0] * df.shape[1]

    ausentes = int(df.isnull().sum().sum())

    qualidade = (
        (1 - ausentes / total_celulas) * 100
        if total_celulas > 0
        else 0
    )

    return {
        "registros": len(df),
        "colunas": len(df.columns),
        "ausentes": ausentes,
        "duplicados": int(df.duplicated().sum()),
        "completude": qualidade
    }


def identificar_colunas(df):

    numericas = df.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categoricas = df.select_dtypes(
        include=["object", "category", "string", "bool"]
    ).columns.tolist()

    datas = df.select_dtypes(
        include=["datetime"]
    ).columns.tolist()

    return numericas, categoricas, datas


def gerar_resumo_colunas(df):

    resumo = []

    for coluna in df.columns:

        resumo.append({
            "Coluna": coluna,
            "Tipo": str(df[coluna].dtype),
            "Valores únicos": df[coluna].nunique(),
            "Valores ausentes": df[coluna].isnull().sum(),
            "Preenchimento (%)": round(
                df[coluna].notna().mean() * 100,
                2
            )
        })

    return pd.DataFrame(resumo)


def gerar_estatisticas(df):

    numericas = df.select_dtypes(
        include=["number"]
    )

    if numericas.empty:
        return pd.DataFrame()

    return numericas.describe().T.round(2)
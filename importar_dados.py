import pandas as pd


def importar_csv(arquivo):

    df = pd.read_csv(
        arquivo,
        sep=None,
        engine="python",
        encoding="utf-8-sig"
    )

    df.columns = df.columns.str.strip().str.lower()

    colunas_obrigatorias = [
        "id_venda",
        "data_venda",
        "produto",
        "categoria",
        "regiao",
        "canal_venda",
        "quantidade",
        "preco_unitario",
        "valor_total",
        "custo_total",
        "promocao"
    ]

    faltantes = [
        coluna
        for coluna in colunas_obrigatorias
        if coluna not in df.columns
    ]

    if faltantes:
        raise ValueError(
            "Colunas obrigatórias ausentes: "
            + ", ".join(faltantes)
        )

    df = df[colunas_obrigatorias].copy()

    df["data_venda"] = pd.to_datetime(
        df["data_venda"],
        format="mixed",
        dayfirst=True,
        errors="coerce"
    )

    colunas_numericas = [
        "quantidade",
        "preco_unitario",
        "valor_total",
        "custo_total",
        "promocao"
    ]

    for coluna in colunas_numericas:

        df[coluna] = pd.to_numeric(
            df[coluna],
            errors="coerce"
        )

    if df.empty:
        raise ValueError("O arquivo está vazio.")

    if df.isnull().any().any():
        raise ValueError(
            "O arquivo contém dados vazios ou inválidos."
        )

    if df["id_venda"].duplicated().any():
        raise ValueError(
            "O arquivo contém IDs de vendas duplicados."
        )

    if (df[colunas_numericas] < 0).any().any():
        raise ValueError(
            "O arquivo contém valores negativos."
        )

    if not df["promocao"].isin([0, 1]).all():
        raise ValueError(
            "A coluna promocao deve conter 0 ou 1."
        )

    return df.sort_values(
        "data_venda"
    ).reset_index(drop=True)
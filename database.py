import os
import mysql.connector
from dotenv import load_dotenv
import pandas as pd

load_dotenv()


def conectar():
    return mysql.connector.connect(
        host=os.getenv("CLOUD_HOST"),
        user=os.getenv("CLOUD_USER"),
        password=os.getenv("CLOUD_PASSWORD"),
        database=os.getenv("CLOUD_DATABASE"),
        port=int(os.getenv("CLOUD_PORT", "4000")),
        ssl_ca=os.getenv("CLOUD_SSL_CA"),
        ssl_verify_cert=True,
        ssl_verify_identity=True,
        connection_timeout=30
    )


def verificar_conexao():
    try:
        conexao = conectar()
        conexao.close()
        return True
    except mysql.connector.Error:
        return False


def carregar_vendas():

    conexao = conectar()
    cursor = conexao.cursor(dictionary=True)

    try:

        cursor.execute("""
            SELECT *
            FROM vendas
            ORDER BY data_venda, id_venda
        """)

        registros = cursor.fetchall()

        df = pd.DataFrame(registros)

        df["data_venda"] = pd.to_datetime(
            df["data_venda"]
        )

        colunas_numericas = [
            "quantidade",
            "preco_unitario",
            "valor_total",
            "custo_total"
        ]

        for coluna in colunas_numericas:
            df[coluna] = pd.to_numeric(df[coluna])

        return df

    finally:
        cursor.close()
        conexao.close()


if __name__ == "__main__":

    try:
        df = carregar_vendas()

        print("TiDB Cloud conectado com sucesso!")
        print(f"Registros carregados: {len(df)}")

    except Exception as erro:
        print(f"Erro ao conectar: {erro}")

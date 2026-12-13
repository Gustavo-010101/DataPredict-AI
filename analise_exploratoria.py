import pandas as pd
import plotly.express as px
from database import carregar_vendas

df = carregar_vendas()

df["lucro"] = df["valor_total"] - df["custo_total"]
df["ano"] = df["data_venda"].dt.year
df["mes"] = df["data_venda"].dt.month

print("=" * 60)
print("DATAPREDICT AI - ANÁLISE EXPLORATÓRIA")
print("=" * 60)

print("\nRESUMO DA BASE")
print(f"Total de registros: {len(df)}")
print(f"Produtos: {df['produto'].nunique()}")
print(f"Categorias: {df['categoria'].nunique()}")
print(f"Regiões: {df['regiao'].nunique()}")
print(f"Canais: {df['canal_venda'].nunique()}")

print("\nQUALIDADE DOS DADOS")
print(df.isnull().sum())

print("\nIDs duplicados:")
print(df["id_venda"].duplicated().sum())

faturamento = df["valor_total"].sum()
lucro = df["lucro"].sum()
ticket_medio = df["valor_total"].mean()

print("\nINDICADORES FINANCEIROS")
print(f"Faturamento: R$ {faturamento:,.2f}")
print(f"Lucro bruto: R$ {lucro:,.2f}")
print(f"Ticket médio: R$ {ticket_medio:,.2f}")

print("\nVENDAS POR ANO")
print(df.groupby("ano")["valor_total"].agg(
    ["count", "sum", "mean"]
))

print("\nFATURAMENTO POR CATEGORIA")
print(
    df.groupby("categoria")["valor_total"]
    .sum()
    .sort_values(ascending=False)
)

print("\nTOP 10 PRODUTOS")
print(
    df.groupby("produto")["valor_total"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print("\nFATURAMENTO POR REGIÃO")
print(
    df.groupby("regiao")["valor_total"]
    .sum()
    .sort_values(ascending=False)
)

print("\nFATURAMENTO POR CANAL")
print(
    df.groupby("canal_venda")["valor_total"]
    .sum()
    .sort_values(ascending=False)
)

# Agregação mensal

mensal = (
    df.set_index("data_venda")
    .resample("MS")["valor_total"]
    .sum()
    .reset_index()
)

fig = px.line(
    mensal,
    x="data_venda",
    y="valor_total",
    markers=True,
    title="DataPredict AI - Faturamento Mensal",
    template="plotly_dark",
    labels={
        "data_venda": "Período",
        "valor_total": "Faturamento (R$)"
    }
)

fig.update_traces(
    line=dict(color="#38BDF8", width=3)
)

fig.write_html("analise_vendas.html")

print("\nGráfico salvo em analise_vendas.html")
print("Análise exploratória concluída!")

fig.show()
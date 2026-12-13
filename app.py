import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from importar_dados import importar_csv
from database import carregar_vendas
from machine_learning import (
    FEATURES,
    preparar_dados,
    criar_modelos
)
from previsao import gerar_previsao, obter_historico
from analise_inteligente import carregar_csv_generico
from dashboard_csv import exibir_dashboard_csv

st.set_page_config(
    page_title="DataPredict AI",
    page_icon="📈",
    layout="wide"
)


def moeda(valor):
    return (
        f"R$ {valor:,.2f}"
        .replace(",", "X")
        .replace(".", ",")
        .replace("X", ".")
    )


@st.cache_data(ttl=300)
def carregar_dados():
    return carregar_vendas()


@st.cache_resource
def treinar_modelo(df, nome):
    diario = preparar_dados(df)

    modelo = criar_modelos()[nome]

    modelo.fit(
        diario[FEATURES],
        diario["faturamento"]
    )

    return modelo


st.markdown("""
<style>

[data-testid="stMetric"] {
    background-color: #172235;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #263449;
}

[data-testid="stMetricValue"] {
    color: #38BDF8;
    font-size: 27px;
}

.stButton > button {
    border-radius: 8px;
    width: 100%;
}

</style>
""", unsafe_allow_html=True)


st.title("📈 DataPredict AI")

st.caption(
    "Intelligent Sales Forecasting | "
    "Machine Learning & Business Intelligence"
)

with st.sidebar:

    st.subheader("Fonte de dados")

    fonte = st.radio(
        "Selecione a origem",
        [
            "Banco de dados MySQL",
            "Importar arquivo CSV"
        ]
    )

    arquivo = None

    if fonte == "Importar arquivo CSV":

        arquivo = st.file_uploader(
            "Selecione seu arquivo",
            type=["csv"]
        )


try:

    if fonte == "Banco de dados MySQL":

        df = carregar_dados()

    else:

        if arquivo is None:

            st.info(
                "Importe um arquivo CSV para continuar."
            )

            st.stop()

        df = carregar_csv_generico(arquivo)

        st.success(
            f"Arquivo importado: {len(df)} registros."
        )

except Exception as erro:

    st.error(f"Erro ao carregar os dados: {erro}")

    st.stop()

if fonte == "Importar arquivo CSV":

    with st.sidebar:
        st.success("🟢 Arquivo CSV carregado")
        st.caption("Modo de análise personalizada")

    exibir_dashboard_csv(df)

    st.stop()

df["lucro"] = (
    df["valor_total"] - df["custo_total"]
)


with st.sidebar:

    st.title("📈 DataPredict AI")

    st.caption("Painel de inteligência preditiva")

    pagina = st.radio(
        "Navegação",
        [
            "Visão Geral",
            "Previsão de Vendas",
            "Desempenho dos Modelos",
            "Base de Dados"
        ]
    )

    st.divider()

    if fonte == "Banco de dados MySQL":
        st.success("🟢 Banco de dados conectado")
    else:
        st.success("🟢 Arquivo CSV carregado")

    st.caption("Modelo recomendado")

    st.info("Ridge Regression")

    st.divider()

    st.write("**Tecnologias**")

    st.write("🐍 Python")
    st.write("🧠 Scikit-learn")
    st.write("🗄️ MySQL")
    st.write("📊 Plotly")
    st.write("🌐 Streamlit")

    st.divider()

    st.caption("Base de demonstração fictícia")


if pagina == "Visão Geral":

    st.header("Visão Geral de Vendas")

    with st.expander("🔎 Filtros avançados", expanded=True):

        c1, c2, c3 = st.columns(3)

        periodo = c1.date_input(
            "Período",
            value=(
                df["data_venda"].min().date(),
                df["data_venda"].max().date()
            ),
            min_value=df["data_venda"].min().date(),
            max_value=df["data_venda"].max().date(),
            format="DD/MM/YYYY"
        )

        categorias = c2.multiselect(
            "Categorias",
            sorted(df["categoria"].unique())
        )

        produtos_disponiveis = df

        if categorias:
            produtos_disponiveis = df[
                df["categoria"].isin(categorias)
            ]

        produtos = c3.multiselect(
            "Produtos",
            sorted(
                produtos_disponiveis["produto"].unique()
            )
        )

        c4, c5, c6 = st.columns(3)

        regioes = c4.multiselect(
            "Regiões",
            sorted(df["regiao"].unique())
        )

        canais = c5.multiselect(
            "Canais de venda",
            sorted(df["canal_venda"].unique())
        )

        promocao = c6.selectbox(
            "Tipo de venda",
            [
                "Todas",
                "Com promoção",
                "Sem promoção"
            ]
        )

    df = df.copy()

    if len(periodo) == 2:

        inicio = pd.Timestamp(periodo[0])
        fim = pd.Timestamp(periodo[1])

        df = df[
            df["data_venda"].between(inicio, fim)
        ]

    if categorias:
        df = df[df["categoria"].isin(categorias)]

    if produtos:
        df = df[df["produto"].isin(produtos)]

    if regioes:
        df = df[df["regiao"].isin(regioes)]

    if canais:
        df = df[df["canal_venda"].isin(canais)]

    if promocao == "Com promoção":
        df = df[df["promocao"] == 1]

    elif promocao == "Sem promoção":
        df = df[df["promocao"] == 0]

    if df.empty:
        st.warning(
            "Nenhuma venda encontrada para os filtros."
        )
        st.stop()

    st.caption(
        f"Exibindo {len(df):,} registros"
        .replace(",", ".")
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Faturamento total",
        moeda(df["valor_total"].sum())
    )

    c2.metric(
        "Lucro bruto",
        moeda(df["lucro"].sum())
    )

    c3.metric(
        "Registros de vendas",
        f"{len(df):,}".replace(",", ".")
    )

    c4.metric(
        "Ticket médio",
        moeda(df["valor_total"].mean())
    )
    c5, c6, c7, c8 = st.columns(4)

    receita = df["valor_total"].sum()

    margem = (
        df["lucro"].sum() / receita * 100
        if receita > 0
        else 0
    )

    c5.metric(
        "Margem bruta",
        f"{margem:.2f}%".replace(".", ",")
    )

    c6.metric(
        "Unidades vendidas",
        f"{df['quantidade'].sum():,}".replace(",", ".")
    )

    c7.metric(
        "Produtos distintos",
        df["produto"].nunique()
    )

    c8.metric(
        "Vendas promocionais",
        f"{df['promocao'].mean() * 100:.2f}%"
        .replace(".", ",")
    )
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
        title="Evolução do faturamento mensal",
        template="plotly_dark"
    )

    fig.update_traces(
        line=dict(color="#38BDF8", width=3)
    )

    fig.update_layout(
        xaxis_title="Período",
        yaxis_title="Faturamento (R$)"
    )

    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)

    categorias = (
        df.groupby("categoria")["valor_total"]
        .sum()
        .reset_index()
    )

    fig_categoria = px.bar(
        categorias,
        x="categoria",
        y="valor_total",
        title="Faturamento por categoria",
        template="plotly_dark",
        color_discrete_sequence=["#38BDF8"]
    )

    c1.plotly_chart(
        fig_categoria,
        use_container_width=True
    )

    regioes = (
        df.groupby("regiao")["valor_total"]
        .sum()
        .reset_index()
    )

    fig_regiao = px.pie(
        regioes,
        names="regiao",
        values="valor_total",
        title="Faturamento por região",
        hole=0.55,
        template="plotly_dark"
    )

    c2.plotly_chart(
        fig_regiao,
        use_container_width=True
    )


elif pagina == "Previsão de Vendas":

    st.header("Inteligência Preditiva")

    c1, c2 = st.columns(2)

    dias = c1.selectbox(
        "Horizonte de previsão",
        [30, 60, 90]
    )

    nome = c2.selectbox(
        "Modelo de Machine Learning",
        [
            "Ridge",
            "Regressão Linear",
            "Random Forest",
            "Gradient Boosting"
        ]
    )

    if st.button("Gerar previsão", type="primary"):

        with st.spinner("Processando previsões..."):

            modelo = treinar_modelo(df, nome)

            historico = obter_historico(df)

            previsao = gerar_previsao(
                modelo,
                historico,
                dias
            )

            st.session_state["previsao"] = previsao
            st.session_state["modelo_previsao"] = nome

    if "previsao" in st.session_state:

        previsao = st.session_state["previsao"]

        historico = obter_historico(df)

        valores = previsao["faturamento_previsto"]
        
        total_anterior = historico.tail(
            len(previsao)
        ).sum()

        crescimento = (
            (valores.sum() / total_anterior - 1) * 100
            if total_anterior > 0
            else 0
        )
        st.caption(
            f"Modelo utilizado: "
            f"{st.session_state['modelo_previsao']} | "
            f"Horizonte gerado: {len(previsao)} dias"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Faturamento previsto",
            moeda(valores.sum()),
            delta=f"{crescimento:+.2f}%",
            help="Comparação com o período histórico "
                 "imediatamente anterior de mesma duração."
        )

        c2.metric(
            "Média diária prevista",
            moeda(valores.mean())
        )

        c3.metric(
            "Maior faturamento diário previsto",
            moeda(valores.max())
        )

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=historico.tail(90).index,
            y=historico.tail(90).values,
            name="Histórico",
            line=dict(
                color="#38BDF8",
                width=2
            )
        ))

        fig.add_trace(go.Scatter(
            x=previsao["data"],
            y=valores,
            name="Previsão",
            line=dict(
                color="#22C55E",
                width=3,
                dash="dash"
            )
        ))

        fig.update_layout(
            title="Faturamento histórico e previsto",
            template="plotly_dark",
            hovermode="x unified",
            xaxis_title="Período",
            yaxis_title="Faturamento (R$)",
            separators=",.",
            height=450,
            xaxis=dict(
                tickformat="%m/%Y",
                hoverformat="%d/%m/%Y",
                showgrid=False
            ),
            yaxis=dict(
                tickprefix="R$ ",
                tickformat=",.0f",
                gridcolor="#263449"
            ),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            ),
            paper_bgcolor="#0B1120",
            plot_bgcolor="#0B1120"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        tabela = previsao.copy()

        tabela["data"] = (
            tabela["data"].dt.strftime("%d/%m/%Y")
        )

        tabela["faturamento_previsto"] = (
            tabela["faturamento_previsto"].apply(moeda)
        )

        tabela = tabela.rename(columns={
            "data": "Data",
            "faturamento_previsto": "Faturamento previsto"
        })

        st.subheader("Detalhamento das previsões")

        st.dataframe(
            tabela,
            use_container_width=True,
            hide_index=True,
            height=350
        )

        st.download_button(
            "📥 Exportar previsão em CSV",
            previsao.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="previsao_vendas.csv",
            mime="text/csv"
        )

        st.caption(
            "Previsões demonstrativas a partir "
            "do último dia da base histórica."
        )

    if fonte == "Importar arquivo CSV":
        st.info(
            "As previsões para arquivos personalizados "
            "serão disponibilizadas em uma próxima versão."
        )
        st.stop()

elif pagina == "Desempenho dos Modelos":

    st.header("Avaliação de Machine Learning")

    explicacoes = {
        "MAE": (
            "Erro Absoluto Médio. Indica a diferença "
            "absoluta média entre os valores reais e "
            "previstos. Quanto menor, melhor."
        ),

        "RMSE": (
            "Raiz do Erro Quadrático Médio. Penaliza "
            "erros maiores nas previsões. "
            "Quanto menor, melhor."
        ),

        "MAPE": (
            "Erro Percentual Absoluto Médio. "
            "Representa o erro médio em porcentagem. "
            "Quanto menor, melhor. Pode ser distorcido "
            "por valores reais iguais ou próximos de zero."
        ),

        "R2": (
            "Coeficiente de determinação. Mede a "
            "capacidade explicativa do modelo. "
            "Quanto mais próximo de 1, melhor. "
            "Valores negativos indicam desempenho "
            "inferior à referência da média."
        ),

        "Regressão Linear": (
            "Modelo estatístico que identifica relações "
            "lineares entre variáveis para realizar "
            "previsões."
        ),

        "Ridge": (
            "Regressão linear com regularização L2, "
            "que ajuda a reduzir o sobreajuste e "
            "melhorar a estabilidade do modelo."
        ),

        "Random Forest": (
            "Combina diversas árvores de decisão "
            "para produzir previsões mais estáveis."
        ),

        "Gradient Boosting": (
            "Combina modelos sequencialmente, buscando "
            "corrigir os erros das previsões anteriores."
        ),

        "Média dos últimos 7 dias": (
            "Método de referência que utiliza a média "
            "dos últimos sete dias como previsão."
        ),

        "Modelo de referência": (
            "Modelo simples utilizado como base "
            "para comparar o desempenho dos demais."
        ),

        "Erro_total_percentual": (
            "Erro percentual relacionado ao valor "
            "acumulado previsto no período avaliado."
        ),

        "Horizonte": (
            "Quantidade de dias considerados "
            "no período de previsão."
        )
    }

    configuracao_colunas = {

        "Modelo": st.column_config.TextColumn(
            "Modelo",
            help="Algoritmo utilizado para gerar previsões."
        ),

        "MAE": st.column_config.NumberColumn(
            "MAE",
            help=explicacoes["MAE"],
            format="%.2f"
        ),

        "RMSE": st.column_config.NumberColumn(
            "RMSE",
            help=explicacoes["RMSE"],
            format="%.2f"
        ),

        "MAPE": st.column_config.NumberColumn(
            "MAPE",
            help=explicacoes["MAPE"],
            format="%.2f"
        ),

        "R2": st.column_config.NumberColumn(
            "R²",
            help=explicacoes["R2"],
            format="%.4f"
        ),

        "Horizonte": st.column_config.NumberColumn(
            "Horizonte",
            help=explicacoes["Horizonte"]
        ),

        "Erro_total_percentual":
            st.column_config.NumberColumn(
                "Erro total (%)",
                help=explicacoes["Erro_total_percentual"],
                format="%.2f"
            )
    }

    metricas = pd.read_csv(
        "resultados/metricas_modelos.csv"
    )

    backtesting = pd.read_csv(
        "resultados/backtesting_resumo.csv"
    )

    st.caption(
        "Passe o mouse sobre os ícones de informação "
        "para conhecer as métricas e os modelos."
    )

    st.subheader("Entenda as métricas")

    c1, c2, c3, c4 = st.columns(4)

    c1.markdown(
        "MAE",
        help=explicacoes["MAE"]
    )

    c2.markdown(
        "RMSE",
        help=explicacoes["RMSE"]
    )

    c3.markdown(
        "MAPE",
        help=explicacoes["MAPE"]
    )

    c4.markdown(
        "R²",
        help=explicacoes["R2"]
    )

    st.subheader("Conheça os modelos")

    c1, c2, c3, c4 = st.columns(4)

    c1.markdown(
        "Regressão Linear",
        help=explicacoes["Regressão Linear"]
    )

    c2.markdown(
        "Ridge",
        help=explicacoes["Ridge"]
    )

    c3.markdown(
        "Random Forest",
        help=explicacoes["Random Forest"]
    )

    c4.markdown(
        "Gradient Boosting",
        help=explicacoes["Gradient Boosting"]
    )

    st.divider()

    st.subheader("Avaliação de um dia à frente")

    st.dataframe(
        metricas,
        column_config=configuracao_colunas,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Validação temporal")

    horizonte = st.selectbox(
        "Horizonte",
        [30, 60, 90],
        help=explicacoes["Horizonte"]
    )

    dados = backtesting[
        backtesting["Horizonte"] == horizonte
    ].sort_values("MAE").copy()

    if dados.empty:

        st.warning(
            "Nenhum resultado encontrado "
            "para esse horizonte."
        )

        st.stop()

    melhor = dados.iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Melhor método pelo MAE",
        melhor["Modelo"],
        help=explicacoes.get(
            melhor["Modelo"],
            "Método com menor erro absoluto médio."
        )
    )

    c2.metric(
        "Erro absoluto médio",
        moeda(melhor["MAE"]),
        help=explicacoes["MAE"]
    )

    c3.metric(
        "Erro acumulado médio",
        f"{melhor['Erro_total_percentual']:.2f}%",
        help=explicacoes["Erro_total_percentual"]
    )

    dados["Explicação"] = dados["Modelo"].map(
        explicacoes
    ).fillna(
        "Método utilizado para realizar previsões."
    )

    fig = px.bar(
        dados,
        x="Modelo",
        y="MAE",
        color="Modelo",
        custom_data=["Explicação"],
        title="Comparação de erros dos modelos",
        template="plotly_dark"
    )

    fig.update_traces(
        hovertemplate=(
            "<b>%{x}</b><br><br>"
            "MAE: %{y:,.2f}<br><br>"
            "%{customdata[0]}"
            "<extra></extra>"
        )
    )

    fig.update_layout(
        showlegend=False,
        hoverlabel=dict(
            bgcolor="#172235",
            font_size=13,
            font_color="#FFFFFF",
            align="left"
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        dados.drop(columns=["Explicação"]),
        column_config=configuracao_colunas,
        use_container_width=True,
        hide_index=True
    )

    if fonte == "Importar arquivo CSV":

        st.info(
            "Para treinar modelos com arquivos "
            "personalizados, utilize as abas "
            "Machine Learning e Previsão Temporal."
        )

        st.stop()

elif pagina == "Base de Dados":

    st.header("Exploração dos Dados")

    c1, c2 = st.columns(2)

    categorias = c1.multiselect(
        "Categorias",
        sorted(df["categoria"].unique())
    )

    regioes = c2.multiselect(
        "Regiões",
        sorted(df["regiao"].unique())
    )

    filtrado = df.copy()

    if categorias:
        filtrado = filtrado[
            filtrado["categoria"].isin(categorias)
        ]

    if regioes:
        filtrado = filtrado[
            filtrado["regiao"].isin(regioes)
        ]

    st.metric(
        "Registros encontrados",
        len(filtrado)
    )

    st.dataframe(
        filtrado,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "📥 Exportar dados em CSV",
        filtrado.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="vendas.csv",
        mime="text/csv"
    )


st.divider()

st.caption(
    "DataPredict AI | Machine Learning "
    "& Business Intelligence | Projeto de Portfólio"
)
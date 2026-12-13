import streamlit as st
import pandas as pd
import plotly.express as px
from ml_personalizado import treinar_modelos_personalizados
from analise_inteligente import (
    analisar_qualidade,
    identificar_colunas,
    gerar_resumo_colunas,
    gerar_estatisticas
)
import hashlib
from previsao_temporal import gerar_previsao_temporal
import plotly.graph_objects as go

def exibir_dashboard_csv(df):

    assinatura = hashlib.sha256(
        pd.util.hash_pandas_object(
            df, index=True
        ).values.tobytes()
        + str(df.columns.tolist()).encode()
    ).hexdigest()
    st.header("🔎 Análise Inteligente de Dados")

    st.caption(
        "Explore seus próprios dados com "
        "estatísticas e visualizações interativas."
    )

    qualidade = analisar_qualidade(df)

    numericas, categoricas, datas = identificar_colunas(df)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total de registros",
        f"{qualidade['registros']:,}".replace(",", ".")
    )

    c2.metric(
        "Total de colunas",
        qualidade["colunas"]
    )

    c3.metric(
        "Completude",
        f"{qualidade['completude']:.2f}%"
    )

    c4.metric(
        "Linhas duplicadas",
        qualidade["duplicados"]
    )

    aba1, aba2, aba3, aba4, aba5, aba6 = st.tabs([
        "📋 Explorar dados",
        "📊 Criar gráficos",
        "🔍 Qualidade dos dados",
        "📈 Estatísticas",
        "🧠 Machine Learning",
        "📅 Previsão Temporal"
    ])

    with aba1:

        st.subheader("Exploração dos dados")

        colunas = st.multiselect(
            "Colunas para visualizar",
            df.columns.tolist(),
            default=df.columns.tolist()
        )

        if colunas:

            st.dataframe(
                df[colunas],
                use_container_width=True,
                hide_index=True,
                height=450
            )

        st.download_button(
            "📥 Exportar dados em CSV",
            df.to_csv(index=False).encode("utf-8-sig"),
            file_name="dados_analisados.csv",
            mime="text/csv"
        )

    with aba2:

        st.subheader("Visualizações personalizadas")

        tipo = st.selectbox(
            "Tipo de gráfico",
            [
                "Barras",
                "Linhas",
                "Pizza",
                "Histograma",
                "Dispersão",
                "Boxplot",
                "Correlação"
            ]
        )

        fig = None

        if not numericas:

            st.warning(
                "Nenhuma coluna numérica identificada."
            )

        elif tipo in ["Barras", "Linhas", "Pizza"]:

            opcoes = categoricas + datas

            if not opcoes:

                st.info(
                    "É necessária uma coluna "
                    "categórica ou de data."
                )

            else:

                c1, c2 = st.columns(2)

                eixo_x = c1.selectbox(
                    "Agrupar por",
                    opcoes
                )

                eixo_y = c2.selectbox(
                    "Valor numérico",
                    numericas
                )

                agregacao = st.selectbox(
                    "Tipo de cálculo",
                    ["Soma", "Média", "Contagem"]
                )

                metodos = {
                    "Soma": "sum",
                    "Média": "mean",
                    "Contagem": "count"
                }

                dados = (
                    df.groupby(eixo_x)[eixo_y]
                    .agg(metodos[agregacao])
                    .reset_index()
                )

                if tipo == "Linhas":

                    dados = dados.sort_values(eixo_x)

                    fig = px.line(
                        dados,
                        x=eixo_x,
                        y=eixo_y,
                        markers=True
                    )

                else:

                    dados = dados.sort_values(
                        eixo_y,
                        ascending=False
                    ).head(20)

                    st.caption(
                        "Exibindo até 20 grupos."
                    )

                    if tipo == "Barras":

                        fig = px.bar(
                            dados,
                            x=eixo_x,
                            y=eixo_y,
                            color_discrete_sequence=[
                                "#38BDF8"
                            ]
                        )

                    elif tipo == "Pizza":

                        if (
                            (dados[eixo_y] < 0).any()
                            or dados[eixo_y].sum() <= 0
                        ):

                            st.warning(
                                "O gráfico de pizza exige "
                                "valores não negativos "
                                "e total positivo."
                            )

                        else:

                            fig = px.pie(
                                dados,
                                names=eixo_x,
                                values=eixo_y,
                                hole=0.45
                            )

        elif tipo == "Histograma":

            coluna = st.selectbox(
                "Coluna numérica",
                numericas
            )

            fig = px.histogram(
                df,
                x=coluna,
                nbins=30
            )

        elif tipo == "Dispersão":

            if len(numericas) < 2:

                st.warning(
                    "São necessárias duas colunas numéricas."
                )

            else:

                c1, c2 = st.columns(2)

                x = c1.selectbox("Eixo X", numericas)

                y = c2.selectbox(
                    "Eixo Y",
                    numericas,
                    index=1
                )

                fig = px.scatter(
                    df.head(10000),
                    x=x,
                    y=y,
                    opacity=0.6
                )

                st.caption(
                    "Exibindo até 10.000 registros."
                )

        elif tipo == "Boxplot":

            coluna = st.selectbox(
                "Coluna numérica",
                numericas
            )

            fig = px.box(df, y=coluna)

        elif tipo == "Correlação":

            if len(numericas) < 2:

                st.warning(
                    "São necessárias duas colunas numéricas."
                )

            else:

                selecionadas = st.multiselect(
                    "Colunas para comparação",
                    numericas,
                    default=numericas[:10],
                    max_selections=20
                )

                if len(selecionadas) >= 2:

                    correlacao = df[selecionadas].corr()

                    fig = px.imshow(
                        correlacao,
                        text_auto=".2f",
                        color_continuous_scale="RdBu_r",
                        zmin=-1,
                        zmax=1
                    )

        if fig is not None:

            fig.update_layout(
                template="plotly_dark",
                height=500,
                paper_bgcolor="#0B1120",
                plot_bgcolor="#0B1120"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    with aba3:

        st.subheader("Qualidade dos dados")

        c1, c2, c3 = st.columns(3)

        c1.metric("Colunas numéricas", len(numericas))
        c2.metric("Colunas categóricas", len(categoricas))
        c3.metric("Colunas de datas", len(datas))

        st.metric(
            "Valores ausentes",
            qualidade["ausentes"]
        )

        resumo = gerar_resumo_colunas(df)

        st.dataframe(
            resumo,
            use_container_width=True,
            hide_index=True
        )

        ausentes = df.isnull().sum()

        ausentes = ausentes[ausentes > 0]

        if not ausentes.empty:

            fig = px.bar(
                x=ausentes.index,
                y=ausentes.values,
                title="Valores ausentes por coluna",
                labels={
                    "x": "Coluna",
                    "y": "Valores ausentes"
                },
                template="plotly_dark"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.success(
                "Nenhum valor ausente identificado."
            )

    with aba4:

        st.subheader("Estatísticas descritivas")

        estatisticas = gerar_estatisticas(df)

        if estatisticas.empty:

            st.info(
                "Nenhuma coluna numérica disponível."
            )

        else:

            estatisticas = estatisticas.rename(columns={
                "count": "Quantidade",
                "mean": "Média",
                "std": "Desvio padrão",
                "min": "Mínimo",
                "25%": "1º quartil",
                "50%": "Mediana",
                "75%": "3º quartil",
                "max": "Máximo"
            })

            st.dataframe(
                estatisticas,
                use_container_width=True
            )

            st.download_button(
                "📥 Exportar estatísticas",
                estatisticas.to_csv().encode("utf-8-sig"),
                file_name="estatisticas.csv",
                mime="text/csv"
            )

    with aba5:

        st.subheader("🧠 Machine Learning personalizado")

        st.caption(
            "Treine modelos de inteligência artificial "
            "utilizando seus próprios dados."
        )

        st.info(
            "Selecione uma coluna numérica para prever "
            "e as variáveis que poderão explicar seu valor."
        )

        if len(numericas) == 0 or len(df.columns) < 2:

            st.warning(
                "O arquivo precisa conter uma coluna "
                "numérica e pelo menos outra variável."
            )

        elif len(df) < 100:

            st.warning(
                "São necessários pelo menos 100 registros."
            )

        else:

            alvo = st.selectbox(
                "Variável que deseja prever",
                numericas,
                key="ml_alvo"
            )

            opcoes = [
                coluna for coluna in df.columns
                if coluna != alvo and coluna not in datas
            ]

            variaveis = st.multiselect(
                "Variáveis explicativas",
                opcoes,
                key="ml_variaveis",
                help="Evite IDs, códigos únicos e colunas "
                     "que revelem diretamente a resposta."
            )

            percentual = st.slider(
                "Percentual dos dados para teste",
                min_value=10,
                max_value=40,
                value=20,
                step=5
            )

            c1, c2 = st.columns(2)

            c1.metric(
                "Dados para treinamento",
                f"{100 - percentual}%"
            )

            c2.metric(
                "Dados para teste",
                f"{percentual}%"
            )

            st.progress((100 - percentual) / 100)

            st.caption(
                "Modelos disponíveis: Regressão Linear, "
                "Ridge, Random Forest, Gradient Boosting "
                "e modelo de referência."
            )

            if st.button(
                "🚀 Treinar modelos",
                type="primary",
                key="treinar_ml_csv"
            ):

                if not variaveis:

                    st.warning(
                        "Selecione pelo menos uma variável."
                    )

                else:

                    try:

                        with st.spinner(
                            "Treinando e avaliando modelos..."
                        ):

                            resultado = (
                                treinar_modelos_personalizados(
                                    df,
                                    alvo,
                                    variaveis,
                                    percentual / 100
                                )
                            )
                        st.session_state["ml_resultado"] = {
                            "resultado": resultado,
                            "alvo": alvo,
                            "variaveis": variaveis.copy(),
                            "percentual": percentual
                        }
                        ranking = resultado["ranking"]

                        melhor = ranking.iloc[0]

                        st.success(
                            "Treinamento concluído com sucesso!"
                        )

                        st.subheader(
                            "Resultados do treinamento"
                        )

                        c1, c2, c3, c4 = st.columns(4)

                        c1.metric(
                            "Melhor modelo",
                            resultado["melhor_modelo"]
                        )

                        c2.metric(
                            "MAE",
                            f"{melhor['MAE']:.4f}"
                        )

                        c3.metric(
                            "RMSE",
                            f"{melhor['RMSE']:.4f}"
                        )

                        c4.metric(
                            "R²",
                            f"{melhor['R2']:.4f}"
                        )

                        st.caption(
                            f"Registros de treinamento: "
                            f"{resultado['total_treino']} | "
                            f"Registros de teste: "
                            f"{resultado['total_teste']}"
                        )

                        fig = px.bar(
                            ranking,
                            x="Modelo",
                            y="MAE",
                            color="Modelo",
                            title="Comparação dos modelos",
                            template="plotly_dark"
                        )

                        fig.update_layout(
                            showlegend=False,
                            height=450,
                            paper_bgcolor="#0B1120",
                            plot_bgcolor="#0B1120"
                        )

                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

                        st.dataframe(
                            ranking.round(4),
                            use_container_width=True,
                            hide_index=True
                        )

                        st.subheader(
                            "Valores reais versus previstos"
                        )

                        previsoes = resultado["previsoes"]

                        fig_real = px.scatter(
                            previsoes,
                            x="Real",
                            y="Previsto",
                            title="Desempenho das previsões",
                            template="plotly_dark",
                            opacity=0.6
                        )

                        minimo = min(
                            previsoes["Real"].min(),
                            previsoes["Previsto"].min()
                        )

                        maximo = max(
                            previsoes["Real"].max(),
                            previsoes["Previsto"].max()
                        )

                        fig_real.add_shape(
                            type="line",
                            x0=minimo,
                            y0=minimo,
                            x1=maximo,
                            y1=maximo,
                            line=dict(
                                color="#22C55E",
                                dash="dash"
                            )
                        )

                        fig_real.update_layout(
                            height=450,
                            paper_bgcolor="#0B1120",
                            plot_bgcolor="#0B1120"
                        )

                        st.plotly_chart(
                            fig_real,
                            use_container_width=True
                        )

                        st.dataframe(
                            previsoes.round(4),
                            use_container_width=True,
                            hide_index=True
                        )

                        c1, c2 = st.columns(2)

                        c1.download_button(
                            "📥 Exportar métricas",
                            ranking.to_csv(
                                index=False
                            ).encode("utf-8-sig"),
                            file_name="metricas_ml.csv",
                            mime="text/csv"
                        )

                        c2.download_button(
                            "📥 Exportar previsões",
                            previsoes.to_csv(
                                index=False
                            ).encode("utf-8-sig"),
                            file_name="previsoes_ml.csv",
                            mime="text/csv"
                        )

                    except Exception as erro:

                        st.error(
                            f"Erro no treinamento: {erro}"
                        )
    with aba5:

        if "ml_resultado" in st.session_state:

            salvo = st.session_state["ml_resultado"]

            resultado_salvo = salvo["resultado"]
            melhor = resultado_salvo["ranking"].iloc[0]

            r2 = float(melhor["R2"])

            st.subheader("📊 Diagnóstico do modelo")

            if r2 >= 0.8:

                st.success(
                    "O modelo apresentou alto poder "
                    "explicativo nos dados de teste."
                )

            elif r2 >= 0.5:

                st.info(
                    "O modelo apresentou desempenho "
                    "moderado nos dados de teste."
                )

            elif r2 > 0:

                st.warning(
                    "O modelo apresentou baixa capacidade "
                    "explicativa. Considere outras variáveis."
                )

            else:

                st.error(
                    "O modelo apresentou desempenho "
                    "insatisfatório. Utilize outras "
                    "variáveis explicativas antes de "
                    "confiar nas previsões."
                )

            st.caption(
                "O diagnóstico considera o R² obtido "
                "nos dados de teste."
            )
            st.divider()

            st.subheader("🎯 Simulador de previsões")

            st.caption(
                f"Modelo utilizado: "
                f"{resultado_salvo['melhor_modelo']}"
            )

            st.write(
                f"Variável prevista: **{salvo['alvo']}**"
            )

            st.dataframe(
                resultado_salvo["ranking"].round(4),
                use_container_width=True,
                hide_index=True
            )

            entradas = {}

            with st.form("simulador_ml"):

                colunas = st.columns(2)

                for i, coluna in enumerate(
                    salvo["variaveis"]
                ):

                    with colunas[i % 2]:

                        if pd.api.types.is_numeric_dtype(
                            df[coluna]
                        ):

                            valores = df[coluna].replace(
                                [float("inf"), float("-inf")],
                                float("nan")
                            ).dropna()

                            mediana = (
                                float(valores.median())
                                if not valores.empty
                                else 0.0
                            )

                            entradas[coluna] = st.number_input(
                                coluna,
                                value=mediana,
                                key=f"sim_{coluna}"
                            )

                        else:

                            opcoes = sorted(
                                df[coluna]
                                .astype("string")
                                .fillna("Não informado")
                                .unique()
                                .tolist()
                            )

                            entradas[coluna] = st.selectbox(
                                coluna,
                                opcoes,
                                key=f"sim_{coluna}"
                            )

                gerar = st.form_submit_button(
                    "🔮 Gerar previsão",
                    type="primary"
                )

            if gerar:

                try:

                    novos_dados = pd.DataFrame(
                        [entradas]
                    )

                    modelo = resultado_salvo["modelo"]

                    previsao = modelo.predict(
                        novos_dados
                    )[0]

                    st.success(
                        "Previsão gerada com sucesso!"
                    )

                    st.metric(
                        f"Previsão de {salvo['alvo']}",
                        f"{previsao:,.4f}"
                    )

                    st.caption(
                        "Estimativa baseada no modelo "
                        "treinado. Não representa "
                        "um resultado garantido."
                    )

                except Exception as erro:

                    st.error(
                        f"Erro na previsão: {erro}"
                    )

            st.download_button(
                "📥 Exportar resultados salvos",
                resultado_salvo["ranking"].to_csv(
                    index=False
                ).encode("utf-8-sig"),
                file_name="ranking_modelos.csv",
                mime="text/csv",
                key="exportar_ranking_salvo"
            )
    with aba6:

        st.subheader("📅 Previsão Temporal Inteligente")

        st.caption(
            "Realize previsões futuras utilizando "
            "seus próprios dados históricos."
        )

        if not datas or not numericas:

            st.warning(
                "O arquivo precisa conter pelo menos "
                "uma coluna de data e uma coluna numérica."
            )

        else:

            c1, c2 = st.columns(2)

            coluna_data = c1.selectbox(
                "Coluna de data",
                datas,
                key="temporal_data"
            )

            coluna_valor = c2.selectbox(
                "Variável que deseja prever",
                numericas,
                key="temporal_valor"
            )

            c3, c4 = st.columns(2)

            agregacao = c3.selectbox(
                "Agrupamento diário",
                ["Soma", "Média"],
                key="temporal_agregacao"
            )

            horizonte = c4.selectbox(
                "Horizonte de previsão",
                [30, 60, 90],
                format_func=lambda x: f"{x} dias",
                key="temporal_horizonte"
            )

            preencher_zero = st.checkbox(
                "Considerar dias sem registros como zero",
                value=False,
                disabled=agregacao == "Média",
                help="Ative somente se dias sem registros "
                     "realmente representarem valor zero."
            )

            st.info(
                f"São necessários pelo menos "
                f"{90 + horizonte} dias de histórico."
            )

            configuracao = (
                assinatura,
                coluna_data,
                coluna_valor,
                agregacao,
                horizonte,
                preencher_zero
            )

            if st.button(
                "🔮 Gerar previsão temporal",
                type="primary",
                key="gerar_temporal"
            ):

                st.session_state.pop(
                    "resultado_temporal", None
                )

                try:

                    with st.spinner(
                        "Analisando dados e treinando modelos..."
                    ):

                        resultado = gerar_previsao_temporal(
                            df,
                            coluna_data,
                            coluna_valor,
                            horizonte,
                            agregacao,
                            preencher_zero
                        )

                    st.session_state["resultado_temporal"] = {
                        "configuracao": configuracao,
                        "resultado": resultado
                    }

                except Exception as erro:

                    st.error(
                        f"Erro na previsão temporal: {erro}"
                    )

            salvo_temporal = st.session_state.get(
                "resultado_temporal"
            )

            if (
                salvo_temporal
                and salvo_temporal["configuracao"]
                == configuracao
            ):

                resultado = salvo_temporal["resultado"]

                st.success(
                    "Previsão temporal gerada com sucesso!"
                )

                c1, c2, c3, c4 = st.columns(4)

                c1.metric(
                    "Melhor método",
                    resultado["melhor_modelo"]
                )

                if agregacao == "Soma":

                    c2.metric(
                        "Total previsto",
                        f"{resultado['total_previsto']:,.2f}"
                    )

                else:

                    c2.metric(
                        "Dias previstos",
                        horizonte
                    )

                c3.metric(
                    "Média diária prevista",
                    f"{resultado['media_prevista']:,.2f}"
                )

                c4.metric(
                    "Maior valor diário previsto",
                    f"{resultado['maior_valor_previsto']:,.2f}"
                )

                historico = resultado["historico"]

                futuro = resultado["previsoes"]

                st.caption(
                    f"Histórico utilizado: "
                    f"{resultado['dias_historicos']} dias"
                )

                st.caption(
                    f"Período previsto: "
                    f"{futuro['Data'].min():%d/%m/%Y} "
                    f"até "
                    f"{futuro['Data'].max():%d/%m/%Y}"
                )

                st.subheader(
                    "Histórico e previsão futura"
                )

                historico_recente = historico.tail(120)

                fig = go.Figure()

                fig.add_trace(
                    go.Scatter(
                        x=historico_recente["Data"],
                        y=historico_recente["Valor"],
                        mode="lines",
                        name="Histórico",
                        line=dict(
                            color="#38BDF8",
                            width=2
                        )
                    )
                )

                fig.add_trace(
                    go.Scatter(
                        x=futuro["Data"],
                        y=futuro["Previsão"],
                        mode="lines",
                        name="Previsão",
                        line=dict(
                            color="#22C55E",
                            width=2,
                            dash="dash"
                        )
                    )
                )

                fig.update_layout(
                    template="plotly_dark",
                    height=500,
                    paper_bgcolor="#0B1120",
                    plot_bgcolor="#0B1120",
                    xaxis_title="Período",
                    yaxis_title=coluna_valor,
                    hovermode="x unified"
                )

                fig.update_xaxes(
                    tickformat="%d/%m/%Y"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.subheader(
                    "Desempenho dos modelos"
                )

                ranking = resultado["ranking"]

                st.dataframe(
                    ranking.round(4),
                    use_container_width=True,
                    hide_index=True
                )

                fig_ranking = px.bar(
                    ranking,
                    x="Modelo",
                    y="MAE",
                    color="Modelo",
                    template="plotly_dark",
                    title="Comparação pelo erro absoluto médio"
                )

                fig_ranking.update_layout(
                    showlegend=False,
                    height=400,
                    paper_bgcolor="#0B1120",
                    plot_bgcolor="#0B1120"
                )

                st.plotly_chart(
                    fig_ranking,
                    use_container_width=True
                )

                if ranking.iloc[0]["R2"] <= 0:

                    st.warning(
                        "O método selecionado apresentou "
                        "baixo desempenho na validação "
                        "temporal. Interprete as previsões "
                        "com cautela."
                    )

                st.subheader(
                    "Detalhamento das previsões"
                )

                tabela = futuro.copy()

                tabela["Data"] = (
                    tabela["Data"].dt.strftime("%d/%m/%Y")
                )

                tabela["Previsão"] = (
                    tabela["Previsão"].round(2)
                )

                st.dataframe(
                    tabela,
                    use_container_width=True,
                    hide_index=True,
                    height=350
                )

                c1, c2 = st.columns(2)

                c1.download_button(
                    "📥 Exportar previsões temporais",
                    futuro.to_csv(
                        index=False
                    ).encode("utf-8-sig"),
                    file_name="previsoes_temporais.csv",
                    mime="text/csv",
                    key="exportar_temporal"
                )

                c2.download_button(
                    "📥 Exportar métricas temporais",
                    ranking.to_csv(
                        index=False
                    ).encode("utf-8-sig"),
                    file_name="metricas_temporais.csv",
                    mime="text/csv",
                    key="exportar_metricas_temporais"
                )

                st.caption(
                    "As previsões são estimativas "
                    "estatísticas e não representam "
                    "resultados garantidos."
                )
    st.divider()

    st.caption(
        "DataPredict AI | Análise Inteligente de Dados"
    )

    assinatura = hashlib.sha256(
        pd.util.hash_pandas_object(
            df, index=True
        ).values.tobytes()
        + str(df.columns.tolist()).encode()
    ).hexdigest()

    if st.session_state.get("ml_arquivo") != assinatura:

        st.session_state.pop("ml_resultado", None)

        st.session_state["ml_arquivo"] = assinatura
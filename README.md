# 📊 DataPredict AI

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)
![Database](https://img.shields.io/badge/Database-TiDB%20Cloud-blue)
![Status](https://img.shields.io/badge/Status-Funcional-brightgreen)

## 🚀 Sobre o projeto

O DataPredict AI é uma plataforma inteligente de análise de dados,
Business Intelligence e Machine Learning, desenvolvida para transformar
dados em informações estratégicas e previsões que auxiliam na tomada
de decisões.

O sistema integra dashboards interativos, análise exploratória,
modelos preditivos, previsão temporal e importação de bases de dados
personalizadas.

## 🎯 Objetivos

- Transformar dados em insights estratégicos.
- Automatizar análises de indicadores comerciais.
- Identificar tendências e padrões de comportamento.
- Realizar previsões de vendas.
- Comparar modelos de Machine Learning.
- Democratizar o acesso à análise de dados.

## 📊 Funcionalidades

### Dashboard interativo

- Indicadores de faturamento, custos e lucro.
- Análise de produtos e categorias.
- Desempenho por região e canal de venda.
- Filtros dinâmicos.
- Visualizações interativas.
- Análise de promoções.

### 🤖 Machine Learning

Treinamento e comparação de modelos:

- Regressão Linear.
- Ridge Regression.
- Random Forest.
- Gradient Boosting.
- Modelos de referência (baseline).

### 📈 Previsão temporal

- Previsões para 30, 60 e 90 dias.
- Identificação de tendências temporais.
- Reconhecimento de colunas de datas.
- Validação temporal e backtesting.
- Comparação de desempenho dos modelos.

### 📐 Avaliação dos modelos

- MAE — Mean Absolute Error.
- RMSE — Root Mean Squared Error.
- MAPE — Mean Absolute Percentage Error.
- R² — Coeficiente de determinação.
- Tooltips explicativos.
- Comparação com modelos de referência.

### 📂 Importação de CSV personalizado

O usuário pode importar seus próprios arquivos CSV compatíveis
para realizar análises independentes da base de vendas original.

- Reconhecimento de tipos de dados.
- Análise exploratória automatizada.
- Identificação de valores ausentes.
- Estatísticas descritivas.
- Gráficos interativos.
- Seleção de variáveis para treinamento.
- Machine Learning personalizado.
- Simulação de resultados.
- Previsões temporais personalizadas.

## 🗄️ Base de dados demonstrativa

| Indicador | Informação |
|---|---:|
| Registros de vendas | 30.000 |
| Período | 2023 a 2025 |
| Dias de histórico | 1.096 |
| Faturamento total | R$ 35,99 milhões |
| Lucro total | R$ 15,39 milhões |

Os dados utilizados na base demonstrativa são fictícios,
criados exclusivamente para fins educacionais e de portfólio.

## 🛠️ Tecnologias utilizadas

| Tecnologia | Aplicação |
|---|---|
| Python | Desenvolvimento |
| Streamlit | Interface web |
| Pandas | Manipulação de dados |
| NumPy | Processamento numérico |
| Plotly | Visualização interativa |
| Scikit-learn | Machine Learning |
| Joblib | Persistência de modelos |
| MySQL | Banco de dados relacional |
| TiDB Cloud | Banco de dados na nuvem |
| Git e GitHub | Controle de versão |

## 🏗️ Arquitetura

```mermaid
flowchart TD
    A[Usuário] --> B[Streamlit]
    B --> C[Dashboard Interativo]
    B --> D[Importação CSV]
    B --> E[Machine Learning]
    C --> F[TiDB Cloud]
    D --> G[Análise Exploratória]
    G --> E
    E --> H[Previsões]
    E --> I[Avaliação dos Modelos]
    H --> J[Insights Estratégicos]
    I --> J
```

## 🔐 Segurança

- Conexão criptografada via SSL/TLS.
- Verificação do certificado e da identidade do servidor.
- Usuário de banco de dados exclusivo para leitura.
- Credenciais armazenadas em variáveis de ambiente.
- Arquivos confidenciais protegidos pelo .gitignore.
- Processamento de bases personalizadas por sessão.

## 📁 Estrutura do projeto

```text
DataPredict-AI/
├── .streamlit/
├── certificados/
├── modelos/
├── resultados/
├── app.py
├── database.py
├── database.sql
├── analise_exploratoria.py
├── analise_inteligente.py
├── dashboard_csv.py
├── generate_data.py
├── importar_dados.py
├── machine_learning.py
├── ml_personalizado.py
├── previsao.py
├── previsao_temporal.py
├── tratamento_datas.py
├── treinar_modelos.py
├── validacao_temporal.py
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Como executar localmente

### 1. Clone o repositório

```bash
git clone https://github.com/Gustavo-010101/DataPredict-AI.git
cd DataPredict-AI
```

### 2. Crie um ambiente virtual

```bash
python -m venv .venv
```

### 3. Ative o ambiente virtual no Windows

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Instale as dependências

```bash
pip install -r requirements.txt
```

### 5. Configure as variáveis de ambiente

Crie um arquivo .env com as credenciais do seu próprio
banco de dados compatível, contendo a tabela vendas.

```env
CLOUD_HOST=seu_host
CLOUD_PORT=4000
CLOUD_USER=seu_usuario
CLOUD_PASSWORD=sua_senha
CLOUD_DATABASE=datapredict_ai
CLOUD_SSL_CA=certificados/tidb-ca.pem
```

### 6. Execute a aplicação

```bash
python -m streamlit run app.py
```

## 🌐 Demonstração online

[![Acessar aplicação](https://img.shields.io/badge/Acessar-DataPredict%20AI-brightgreen?style=for-the-badge&logo=streamlit)](https://datapredict-ai.streamlit.app)

🔗 **Aplicação online:** https://datapredict-ai.streamlit.app

Explore os dashboards interativos, modelos de Machine Learning,
previsões de vendas e análises de arquivos CSV personalizados
diretamente pelo navegador, sem necessidade de instalação.


## 📸 Demonstração do sistema

Capturas de tela serão adicionadas após a publicação.

## 💡 Diferenciais do projeto

- Integração entre Business Intelligence e Machine Learning.
- Análise de bases de dados personalizadas.
- Banco de dados hospedado na nuvem.
- Previsões em diferentes horizontes temporais.
- Comparação de algoritmos preditivos.
- Interface interativa.
- Arquitetura modular.

## ⚠️ Limitações

As previsões possuem caráter estimativo e dependem da qualidade
dos dados, da capacidade de generalização dos modelos e das
condições observadas durante o treinamento.

## 👨‍💻 Desenvolvedor

**Gustavo Alves Favoreto**

Estudante de Gestão da Tecnologia da Informação.

Áreas de interesse:

- Análise de Dados
- Ciência de Dados
- Inteligência Artificial
- Machine Learning
- Business Intelligence
- Automação de Processos
- Banco de Dados

GitHub: https://github.com/Gustavo-010101

---

⭐ Se você gostou do projeto, considere deixar uma estrela no repositório.

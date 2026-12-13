import random
import math
from datetime import date, timedelta
from database import conectar

random.seed(42)

TOTAL_VENDAS = 30000

DATA_INICIAL = date(2023, 1, 1)
DATA_FINAL = date(2025, 12, 31)

PRODUTOS = {
    "Eletrônicos": [
        ("Smartphone", 1500),
        ("Notebook", 3500),
        ("Tablet", 1200),
        ("Smart TV", 2500),
        ("Fone Bluetooth", 180),
        ("Smartwatch", 450)
    ],
    "Informática": [
        ("Mouse", 80),
        ("Teclado", 150),
        ("Monitor", 900),
        ("Impressora", 750),
        ("SSD", 350),
        ("Webcam", 200)
    ],
    "Eletrodomésticos": [
        ("Geladeira", 2800),
        ("Micro-ondas", 650),
        ("Air Fryer", 500),
        ("Liquidificador", 180),
        ("Máquina de Lavar", 2200),
        ("Cafeteira", 250)
    ],
    "Moda": [
        ("Camiseta", 70),
        ("Calça Jeans", 150),
        ("Tênis", 250),
        ("Jaqueta", 300),
        ("Mochila", 120),
        ("Boné", 60)
    ],
    "Casa e Decoração": [
        ("Cadeira", 350),
        ("Mesa", 600),
        ("Luminária", 120),
        ("Tapete", 200),
        ("Cortina", 150),
        ("Estante", 450)
    ]
}

REGIOES = [
    "Sudeste",
    "Sul",
    "Nordeste",
    "Centro-Oeste",
    "Norte"
]

CANAIS = [
    "E-commerce",
    "Loja Física",
    "Marketplace"
]

total_dias = (DATA_FINAL - DATA_INICIAL).days + 1

datas = [
    DATA_INICIAL + timedelta(days=i)
    for i in range(total_dias)
]

pesos = []

for i, dia in enumerate(datas):

    tendencia = 1 + (i / total_dias) * 0.40

    sazonalidade = 1 + 0.15 * math.sin(
        2 * math.pi * i / 365.25
    )

    fator_mes = 1.0

    if dia.month == 11:
        fator_mes = 1.8

    elif dia.month == 12:
        fator_mes = 1.6

    elif dia.month == 5:
        fator_mes = 1.2

    fator_semana = (
        1.15 if dia.weekday() in [4, 5] else 1.0
    )

    peso = (
        tendencia
        * sazonalidade
        * fator_mes
        * fator_semana
    )

    pesos.append(peso)

datas_vendas = random.choices(
    datas,
    weights=pesos,
    k=TOTAL_VENDAS
)

datas_vendas.sort()

registros = []

for data_venda in datas_vendas:

    categoria = random.choice(list(PRODUTOS.keys()))

    produto, preco_base = random.choice(
        PRODUTOS[categoria]
    )

    promocao = random.random() < (
        0.50 if data_venda.month == 11 else 0.20
    )

    preco_unitario = preco_base * random.uniform(
        0.95, 1.05
    )

    if promocao:
        preco_unitario *= random.uniform(0.75, 0.90)

    preco_unitario = round(preco_unitario, 2)

    quantidade = random.choices(
        [1, 2, 3, 4, 5],
        weights=[55, 25, 12, 5, 3],
        k=1
    )[0]

    valor_total = round(
        quantidade * preco_unitario, 2
    )

    custo_total = round(
        quantidade * preco_base
        * random.uniform(0.45, 0.65),
        2
    )

    regiao = random.choices(
        REGIOES,
        weights=[40, 20, 20, 12, 8],
        k=1
    )[0]

    canal = random.choices(
        CANAIS,
        weights=[50, 30, 20],
        k=1
    )[0]

    registros.append((
        data_venda,
        produto,
        categoria,
        quantidade,
        preco_unitario,
        valor_total,
        custo_total,
        regiao,
        canal,
        promocao
    ))

conexao = conectar()
cursor = conexao.cursor()

try:
    cursor.execute("SELECT COUNT(*) FROM vendas")
    total_existente = cursor.fetchone()[0]

    if total_existente > 0:
        print("A tabela já possui registros.")
        print("Nenhuma venda foi adicionada.")

    else:
        sql = """
        INSERT INTO vendas (
            data_venda,
            produto,
            categoria,
            quantidade,
            preco_unitario,
            valor_total,
            custo_total,
            regiao,
            canal_venda,
            promocao
        )
        VALUES (%s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s)
        """

        for inicio in range(0, len(registros), 1000):

            lote = registros[inicio:inicio + 1000]

            cursor.executemany(sql, lote)

            print(
                f"Processados: "
                f"{inicio + len(lote)}/{TOTAL_VENDAS}"
            )

        conexao.commit()

        print("\n30.000 vendas inseridas com sucesso!")

except Exception:
    conexao.rollback()
    raise

finally:
    cursor.close()
    conexao.close()
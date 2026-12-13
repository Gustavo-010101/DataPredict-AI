CREATE DATABASE IF NOT EXISTS datapredict_ai
CHARACTER SET utf8mb4
COLLATE utf8mb4_unicode_ci;

USE datapredict_ai;

CREATE TABLE IF NOT EXISTS vendas (
    id_venda INT AUTO_INCREMENT PRIMARY KEY,
    data_venda DATE NOT NULL,
    produto VARCHAR(100) NOT NULL,
    categoria VARCHAR(100) NOT NULL,
    quantidade INT NOT NULL,
    preco_unitario DECIMAL(10,2) NOT NULL,
    valor_total DECIMAL(12,2) NOT NULL,
    custo_total DECIMAL(12,2) NOT NULL,
    regiao VARCHAR(50) NOT NULL,
    canal_venda VARCHAR(50) NOT NULL,
    promocao BOOLEAN DEFAULT FALSE,
    INDEX idx_data_venda (data_venda)
);
#pragma once

#include "Matriz.h"

#include <string>
#include <vector>
#include <cstddef>

namespace neural
{

class Dataset
{
private:

    std::vector<Matriz> entradas_;
    std::vector<Matriz> saidas_;
    std::string trim(const std::string& texto);

public:

    void dividir(Dataset& treino, Dataset& teste, double proporcao_teste = 0.2);
    void adicionar(const Matriz& entrada, const Matriz& saida);
    std::size_t tamanho() const;
    const Matriz& entrada(std::size_t indice) const;
    const Matriz& saida(std::size_t indice) const;
    void limpar();

    void carregar_csv(const std::string& caminho,
                      std::size_t num_entradas,
                      std::size_t num_saidas,
                      bool pular_cabecalho = true);

    // =========================================================
    struct Normalizador {
        std::vector<double> medias;
        std::vector<double> desvios;
    };

    // Calcula a média e desvio das colunas de entrada e retorna o normalizador
    Normalizador fit_normalizador() const;

    // Aplica a normalização usando os dados calculados (se vazio, calcula internamente)
    void normalizar(const Normalizador& norm = {});
    // =========================================================

};//Dataset

}//neural

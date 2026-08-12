#include <fstream>
#include <sstream>
#include <stdexcept>
#include <algorithm>
#include <random>
#include <cctype>
#include <cmath>

#include "../include/Dataset.h"

namespace neural
{
//---------------------------------------------------------------------------
void Dataset::dividir(Dataset& treino, Dataset& teste, double proporcao_teste)
{
    // Limpa os datasets de destino
    treino.limpar();
    teste.limpar();

    // Cria uma lista de índices (0, 1, 2, ... tamanho-1)
    std::vector<std::size_t> indices(tamanho());
    for (std::size_t i = 0; i < tamanho(); ++i)
    {
        indices[i] = i;
    }

    // Embaralha os índices
    std::random_device rd;
    std::mt19937 g(rd());
    std::shuffle(indices.begin(), indices.end(), g);

    // Calcula quantas amostras vão para o teste
    std::size_t tamanho_teste = static_cast<std::size_t>(tamanho() * proporcao_teste);

    // Distribui as amostras baseado nos índices embaralhados
    for (std::size_t i = 0; i < tamanho(); ++i)
    {
        if (i < tamanho_teste)
        {
            teste.adicionar(entradas_[indices[i]], saidas_[indices[i]]);
        }
        else
        {
            treino.adicionar(entradas_[indices[i]], saidas_[indices[i]]);
        }
    }
}
//---------------------------------------------------------------------------
 std::string Dataset::trim(const std::string& texto)
{
    std::size_t inicio = 0;
    std::size_t fim = texto.size();

    while (inicio < fim &&
           std::isspace(static_cast<unsigned char>(texto[inicio])))
    {
        inicio++;
    }

    while (fim > inicio &&
           std::isspace(static_cast<unsigned char>(texto[fim - 1])))
    {
        fim--;
    }

    return texto.substr(inicio, fim - inicio);
}
//-----------------------------------------------------
void Dataset::adicionar(const Matriz& entrada,
                        const Matriz& saida)
{
    entradas_.push_back(entrada);
    saidas_.push_back(saida);
}

std::size_t Dataset::tamanho() const
{
    return entradas_.size();
}

const Matriz& Dataset::entrada(std::size_t indice) const
{
    return entradas_.at(indice);
}

const Matriz& Dataset::saida(std::size_t indice) const
{
    return saidas_.at(indice);
}

void Dataset::limpar()
{
    entradas_.clear();
    saidas_.clear();
}
//=======================================================================
void Dataset::carregar_csv(const std::string& caminho,
                           std::size_t num_entradas,
                           std::size_t num_saidas,
                           bool pular_cabecalho)
{
    std::ifstream arquivo(caminho);

    if (!arquivo.is_open())
    {
        throw std::runtime_error("Nao foi possivel abrir o arquivo: " + caminho);
    }

    std::string linha;
    bool primeira_linha = true;

    while (std::getline(arquivo, linha))
    {
        if (linha.empty()) continue;

        // Pula o cabeçalho se necessário
        if (primeira_linha && pular_cabecalho)
        {
            primeira_linha = false;
            continue;
        }
        primeira_linha = false;

        std::vector<double> valores;
        std::stringstream ss(linha);
        std::string valor_str;

        // Quebra a string a cada vírgula ','
        while (std::getline(ss, valor_str, ','))
        {
            std::string valor_limpo = trim(valor_str);
            if (!valor_limpo.empty())
            {
                try
                {
                    valores.push_back(std::stod(valor_limpo));
                }
                catch (const std::exception& e)
                {
                    // Ignora valores que não são números (ex: texto solto)
                }
            }
        }

        // Se a linha não teve colunas suficientes, ignora
        if (valores.size() != (num_entradas + num_saidas))
        {
            continue;
        }

        // Separa os valores em Matriz de Entrada e Matriz de Saída
        Matriz entrada(1, num_entradas);
        for (std::size_t i = 0; i < num_entradas; ++i)
        {
            entrada(0, i) = valores[i];
        }

        Matriz saida(1, num_saidas);
        for (std::size_t i = 0; i < num_saidas; ++i)
        {
            saida(0, i) = valores[num_entradas + i];
        }

        adicionar(entrada, saida);
    }

    arquivo.close();
}
// =========================================================
// Implementação do StandardScaler
// =========================================================
Dataset::Normalizador Dataset::fit_normalizador() const
{
    Normalizador norm;
    if (entradas_.empty()) return norm;

    std::size_t n_entradas = entradas_[0].colunas();
    std::size_t n_amostras = entradas_.size();

    norm.medias.assign(n_entradas, 0.0);
    norm.desvios.assign(n_entradas, 0.0);

    // 1. Calcular a Média de cada coluna
    for (std::size_t i = 0; i < n_amostras; ++i)
    {
        for (std::size_t j = 0; j < n_entradas; ++j)
        {
            norm.medias[j] += entradas_[i](0, j);
        }
    }
    for (std::size_t j = 0; j < n_entradas; ++j)
    {
        norm.medias[j] /= n_amostras;
    }

    // 2. Calcular o Desvio Padrão de cada coluna
    for (std::size_t i = 0; i < n_amostras; ++i)
    {
        for (std::size_t j = 0; j < n_entradas; ++j)
        {
            double diff = entradas_[i](0, j) - norm.medias[j];
            norm.desvios[j] += diff * diff;
        }
    }
    for (std::size_t j = 0; j < n_entradas; ++j)
    {
        norm.desvios[j] = std::sqrt(norm.desvios[j] / n_amostras);
        if (norm.desvios[j] == 0.0) norm.desvios[j] = 1.0; // Evita divisão por zero
    }

    return norm;
}

void Dataset::normalizar(const Normalizador& norm)
{
    if (entradas_.empty()) return;

    std::size_t n_entradas = entradas_[0].colunas();

    // Se o norm passado estiver vazio, calculamos a partir dos dados atuais
    Normalizador usar = norm.medias.empty() ? fit_normalizador() : norm;

    // 3. Aplicar a fórmula: Z = (X - Media) / Desvio
    for (std::size_t i = 0; i < entradas_.size(); ++i)
    {
        for (std::size_t j = 0; j < n_entradas; ++j)
        {
            entradas_[i](0, j) = (entradas_[i](0, j) - usar.medias[j]) / usar.desvios[j];
        }
    }
}
//========================================================================
}//neural

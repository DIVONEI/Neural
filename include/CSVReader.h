#pragma once

/**
 * ------------------------------------------------------------
 * NeuralCPP
 * ------------------------------------------------------------
 * Arquivo.....: CSVReader.h
 * Descrição...: Leitor de arquivos CSV
 * Versão......: 0.4.0-dev
 * ------------------------------------------------------------
 */

#include "Dataset.h"

#include <string>
#include <vector>

namespace neural
{

class CSVReader
{
public:

    static void carregar(
        const std::string& arquivo,
        Dataset& dataset,
        std::size_t entradas,
        std::size_t saidas);

private:

    static std::string trim(
        const std::string& texto);

    static bool vazia(
        const std::string& linha);

    static bool comentario(
        const std::string& linha);

    static std::vector<std::string> separar(
        const std::string& linha,
        char separador = ',');

};//CSVReader

}//namespace neural

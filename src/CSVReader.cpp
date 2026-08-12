#include "../include/CSVReader.h"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <algorithm>
#include <cctype>

namespace neural
{

void CSVReader::carregar(
    const std::string& arquivo,
    Dataset& dataset,
    std::size_t entradas,
    std::size_t saidas)
{
    (void)entradas;
    (void)saidas;

    dataset.limpar();

    std::ifstream csv(arquivo);

    if (!csv.is_open())
    {
        throw std::runtime_error(
            "Nao foi possivel abrir o arquivo.");
    }

    std::string linha;

    while (std::getline(csv, linha))
    {
        if (vazia(linha))
            continue;

        if (comentario(linha))
            continue;

        std::cout << linha << std::endl;
    }
}
// trim()
std::string CSVReader::trim(const std::string& texto)
{
    std::size_t inicio = 0;
    std::size_t fim = texto.size();

    while (inicio < fim &&
           std::isspace(
               static_cast<unsigned char>(texto[inicio])))
    {
        inicio++;
    }

    while (fim > inicio &&
           std::isspace(
               static_cast<unsigned char>(texto[fim - 1])))
    {
        fim--;
    }

    return texto.substr(inicio, fim - inicio);
}
//Vazia()
bool CSVReader::vazia(const std::string& linha)
{
    return trim(linha).empty();
}
//Comentario()
bool CSVReader::comentario(const std::string& linha)
{
    std::string texto = trim(linha);

    if (texto.empty())
        return false;

    return texto[0] == '#';
}

}//neural

#include "../include/BinaryReader.h"
#include "../include/Matriz.h"

namespace neural
{

BinaryReader::BinaryReader(const std::string& nome)
    : arquivo_(nome, std::ios::binary)
{
}

BinaryReader::~BinaryReader()
{
    if (arquivo_.is_open())
    {
        arquivo_.close();
    }
}

bool BinaryReader::aberto() const
{
    return arquivo_.is_open();
}

void BinaryReader::read(std::string& texto)
{
    std::size_t tamanho;

    read(tamanho);

    texto.resize(tamanho);

    arquivo_.read(&texto[0], tamanho);
}

void BinaryReader::read(Matriz& matriz)
{
    std::size_t linhas;
    std::size_t colunas;

    read(linhas);
    read(colunas);

    matriz.resize(linhas, colunas);

    read(matriz.dados());

}

}

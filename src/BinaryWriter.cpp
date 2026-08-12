#include "../include/BinaryWriter.h"
#include "../include/Matriz.h"

namespace neural
{

BinaryWriter::BinaryWriter(const std::string& nome)
    : arquivo_(nome, std::ios::binary)
{
}

BinaryWriter::~BinaryWriter()
{
    if (arquivo_.is_open())
    {
        arquivo_.close();
    }
}

bool BinaryWriter::aberto() const
{
    return arquivo_.is_open();
}

void BinaryWriter::write(const std::string& texto)
{
    std::size_t tamanho = texto.size();

    write(tamanho);

    arquivo_.write(texto.data(), tamanho);
}

void BinaryWriter::write(const Matriz& matriz)
{
    // Dimensões
    write(matriz.linhas());
    write(matriz.colunas());

    // Dados
    write(matriz.dados());

}

}//neural

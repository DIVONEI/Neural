#pragma once

/**
 * ------------------------------------------------------------
 * NeuralCPP
 * ------------------------------------------------------------
 * Arquivo.....: BinaryWriter.h
 * Descrição...: Escrita binária para arquivos NeuralCPP
 * Versão......: 0.4.0-dev
 * ------------------------------------------------------------
 */

#include <fstream>
#include <string>
#include <type_traits>
#include <vector>

namespace neural
{

class Matriz;

class BinaryWriter
{
private:

    std::ofstream arquivo_;

public:

    explicit BinaryWriter(const std::string& nome);

    ~BinaryWriter();

    bool aberto() const;

    template<typename T>
    void write(const T& valor)
    {
        static_assert(std::is_trivially_copyable<T>::value,
                      "Tipo nao suportado.");

        arquivo_.write(
            reinterpret_cast<const char*>(&valor),
            sizeof(T));
    }

    void write(const std::string& texto);

    void write(const Matriz& matriz);

    template<typename T>
void write(const std::vector<T>& vetor)
{
    std::size_t tamanho = vetor.size();

    write(tamanho);

    for (const T& valor : vetor)
    {
        write(valor);
    }
}

};//BinaryWriter

}//neural

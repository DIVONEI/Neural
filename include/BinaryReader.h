#pragma once

#include <fstream>
#include <string>
#include <type_traits>
#include <vector>

namespace neural
{

class Matriz;

class BinaryReader
{
private:

    std::ifstream arquivo_;

public:

    explicit BinaryReader(const std::string& nome);

    ~BinaryReader();

    bool aberto() const;

    template<typename T>
    void read(T& valor)
    {
        static_assert(std::is_trivially_copyable<T>::value,
                      "Tipo nao suportado.");

        arquivo_.read(
            reinterpret_cast<char*>(&valor),
            sizeof(T));
    }

    void read(std::string& texto);

    void read(Matriz& matriz);

template<typename T>
void read(std::vector<T>& vetor)
{
    std::size_t tamanho;

    read(tamanho);

    vetor.resize(tamanho);

    for (T& valor : vetor)
    {
        read(valor);
    }
}

};//BinaryReader

}//neural

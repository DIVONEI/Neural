#include "../include/Inicializadores.h"

#include <random>
#include <cmath>

namespace
{
    // Gerador único da biblioteca
    std::mt19937 rng(std::random_device{}());
}

namespace neural
{

namespace inicializadores
{

//==============================================================
// Constante
//==============================================================

Matriz constante(std::size_t linhas,
                 std::size_t colunas,
                 double valor)
{
    Matriz resultado(linhas, colunas);

    resultado.fill(valor);

    return resultado;
}
//==============================================================
// Zeros
//==============================================================

Matriz zeros(std::size_t linhas,
             std::size_t colunas)
{
    return constante(linhas, colunas, 0.0);
}

//==============================================================
// Ones
//==============================================================

Matriz ones(std::size_t linhas,
            std::size_t colunas)
{
    return constante(linhas, colunas, 1.0);
}

//==============================================================
// Uniforme
//==============================================================

Matriz uniforme(std::size_t linhas,
                std::size_t colunas,
                double minimo,
                double maximo)
{
    Matriz resultado(linhas, colunas);

    std::uniform_real_distribution<double> distribuicao(minimo, maximo);

    auto& dados = resultado.dados();

    for (double& valor : dados)
    {
        valor = distribuicao(rng);
    }

    return resultado;
}

//==============================================================
// Xavier / Glorot Uniform
//==============================================================

Matriz xavier(std::size_t entradas,
              std::size_t saidas)
{
    double limite =
        std::sqrt(6.0 /
        (static_cast<double>(entradas + saidas)));

    return uniforme(
        entradas,
        saidas,
        -limite,
        limite
    );
}

}//inicializadores
}//neural

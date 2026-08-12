#include "../include/Loss.h"

#include <stdexcept>
#include <cmath>

namespace neural
{
namespace loss
{
//-----------------------------------------------------------------
double cross_entropy(const Matriz& esperado, const Matriz& previsto)
{
    if (esperado.linhas() != previsto.linhas() ||
        esperado.colunas() != previsto.colunas())
    {
        throw std::invalid_argument("Dimensões incompatíveis.");
    }

    double soma = 0.0;
    for (std::size_t i = 0; i < esperado.tamanho(); ++i)
    {
        // Adiciona 1e-15 para evitar log(0) que daria NaN (infinito negativo)
        soma += esperado.dados()[i] * std::log(previsto.dados()[i] + 1e-15);
    }

    return -soma / static_cast<double>(esperado.linhas());
}

Matriz cross_entropy_derivada(const Matriz& esperado, const Matriz& previsto)
{
    if (esperado.linhas() != previsto.linhas() ||
        esperado.colunas() != previsto.colunas())
    {
        throw std::invalid_argument("Dimensões incompatíveis.");
    }
    // NOVIDADE: Divide pelo tamanho do lote (linhas) para tirar a média
    double batch_size = static_cast<double>(esperado.linhas());

    Matriz gradiente = previsto - esperado;
    return gradiente * (1.0 / batch_size);
}

double mse(const Matriz& esperado,
           const Matriz& previsto)
{
    if (esperado.linhas() != previsto.linhas() ||
        esperado.colunas() != previsto.colunas())
    {
        throw std::invalid_argument("Dimensões incompatíveis.");
    }

    double soma = 0.0;

    for (std::size_t i = 0; i < esperado.linhas(); ++i)
    {
        for (std::size_t j = 0; j < esperado.colunas(); ++j)
        {
            double erro = esperado(i, j) - previsto(i, j);
            soma += erro * erro;
        }
    }

    return soma /
           static_cast<double>(esperado.tamanho());
}

Matriz mse_derivada(const Matriz& esperado,
                    const Matriz& previsto)
{
    if (esperado.linhas() != previsto.linhas() ||
        esperado.colunas() != previsto.colunas())
    {
        throw std::invalid_argument("Dimensões incompatíveis.");
    }

    Matriz gradiente(esperado.linhas(),
                     esperado.colunas());

    const double fator =
        2.0 / static_cast<double>(esperado.tamanho());

    for (std::size_t i = 0; i < esperado.linhas(); ++i)
    {
        for (std::size_t j = 0; j < esperado.colunas(); ++j)
        {
            gradiente(i, j) =
                fator * (previsto(i, j) - esperado(i, j));
        }
    }

    return gradiente;
}

}//loss

}//neural

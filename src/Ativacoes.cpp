#include "../include/Ativacoes.h"

#include <cmath>

namespace neural
{

namespace ativacoes
{

//=====================================================
// Sigmoid
//=====================================================

double sigmoid(double x)
{
    return 1.0 / (1.0 + std::exp(-x));
}

//=====================================================
// ReLU
//=====================================================

double relu(double x)
{
    return (x > 0.0) ? x : 0.0;
}

//=====================================================
// Tanh
//=====================================================

double tanh(double x)
{
    return std::tanh(x);
}
//===================================================
// softmax
//===================================================
Matriz softmax(const Matriz& entrada)
{
    Matriz resultado(entrada.linhas(), entrada.colunas());

    for (std::size_t i = 0; i < entrada.linhas(); ++i)
    {
        // 1. Encontra o maior valor da linha (para estabilidade numérica)
        double max_val = entrada(i, 0);
        for (std::size_t j = 1; j < entrada.colunas(); ++j)
        {
            if (entrada(i, j) > max_val) {
                max_val = entrada(i, j);
            }
        }

        // 2. Calcula os exponenciais e a soma
        double soma = 0.0;
        for (std::size_t j = 0; j < entrada.colunas(); ++j)
        {
            double exp_val = std::exp(entrada(i, j) - max_val);
            resultado(i, j) = exp_val;
            soma += exp_val;
        }

        // 3. Normaliza (divide pela soma)
        for (std::size_t j = 0; j < entrada.colunas(); ++j)
        {
            resultado(i, j) /= soma;
        }
    }

    return resultado;
}
//===================================================
Matriz sigmoid(const Matriz& entrada)
{
    return entrada.aplicar([](double x)
    {
        return sigmoid(x);
    });
}
//=================================================
double derivada_sigmoid(double x)
{
    double s = sigmoid(x);

    return s * (1.0 - s);
}
//=================================================
Matriz derivada_sigmoid(const Matriz& entrada)
{
    return entrada.aplicar([](double x)
    {
        return derivada_sigmoid(x);
    });
}
//=================================================
Matriz derivada_sigmoid_saida(const Matriz& saida)
{
    return saida.aplicar([](double y)
    {
        return y * (1.0 - y);
    });
}
//=================================================

Matriz relu(const Matriz& entrada)
{
    return entrada.aplicar([](double x)
    {
        return relu(x);
    });
}

Matriz tanh(const Matriz& entrada)
{
    return entrada.aplicar([](double x)
    {
        return tanh(x);
    });
}

}//ativacoes
}//neural

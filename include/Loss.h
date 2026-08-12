#pragma once

/**
 * ------------------------------------------------------------
 * NeuralCPP
 * ------------------------------------------------------------
 * Arquivo.....: Loss.h
 * Descrição...: Funções de perda
 * Versão......: 0.3.0-dev
 * ------------------------------------------------------------
 */

#include "Matriz.h"


namespace neural
{
namespace loss
{

double cross_entropy(const Matriz& esperado, const Matriz& previsto);
Matriz cross_entropy_derivada(const Matriz& esperado, const Matriz& previsto);

// Mean Squared Error
double mse(const Matriz& esperado,
           const Matriz& previsto);

// Derivada do MSE
Matriz mse_derivada(const Matriz& esperado,
                    const Matriz& previsto);

}//loss
}//neural

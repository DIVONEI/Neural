#pragma once

/**
 * ------------------------------------------------------------
 * NeuralCPP
 * ------------------------------------------------------------
 * Arquivo.....: Inicializadores.h
 * Descrição...: Métodos de inicialização de pesos
 * Versão......: 0.2.0-dev
 * ------------------------------------------------------------
 */

#include "Matriz.h"
#include <cstddef>

namespace neural
{

namespace inicializadores
{


//==============================================================
// Inicializadores básicos
//==============================================================
/// Cria uma matriz preenchida com um valor constante.
Matriz constante(std::size_t linhas,
                 std::size_t colunas,
                 double valor);
/// Cria uma matriz preenchida com zeros.
Matriz zeros(std::size_t linhas,
             std::size_t colunas);

/// Cria uma matriz preenchida com um.
Matriz ones(std::size_t linhas,
            std::size_t colunas);

//==============================================================
// Distribuições estatísticas
//==============================================================

/// Distribuição uniforme.
Matriz uniforme(std::size_t linhas,
                std::size_t colunas,
                double minimo,
                double maximo);

/// Distribuição normal (Gaussiana).
Matriz normal(std::size_t linhas,
              std::size_t colunas,
              double media = 0.0,
              double desvio = 1.0);

//==============================================================
// Inicializadores clássicos para Redes Neurais
//==============================================================

/// Xavier / Glorot Uniform
Matriz xavier(std::size_t entradas,
              std::size_t saidas);

/// He Uniform
Matriz he(std::size_t entradas,
          std::size_t saidas);

} // namespace inicializadores

} // namespace neural

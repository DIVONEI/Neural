#pragma once

/**
 * ------------------------------------------------------------
 * NeuralCPP
 * ------------------------------------------------------------
 * Arquivo.....: Ativacoes.h
 * Descrição...: Funções de ativação para Redes Neurais
 * Versão......: 0.2.0-dev
 * ------------------------------------------------------------
 */

#include "Matriz.h"

namespace neural
{

namespace ativacoes
{

// ======================================================
// Funções escalares
// ======================================================

double sigmoid(double x);

double relu(double x);

double tanh(double x);

// ======================================================
// Funções para Matrizes
// ======================================================

Matriz softmax(const Matriz& entrada);

Matriz sigmoid(const Matriz& entrada);

Matriz relu(const Matriz& entrada);

Matriz tanh(const Matriz& entrada);

double derivada_sigmoid(double x);

Matriz derivada_sigmoid(const Matriz& entrada);

Matriz derivada_sigmoid_saida(const Matriz& saida);
//---------------------------------------------------
double relu(double x);

double derivada_relu(double x);

double leaky_relu(double x);

double derivada_leaky_relu(double x);
//---------------------------------------------------

}//ativacoes

}//neural

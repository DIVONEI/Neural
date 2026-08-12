#pragma once

/**
 * ------------------------------------------------------------
 * NeuralCPP
 * ------------------------------------------------------------
 * Arquivo.....: Camada.h
 * Descrição...: Camada totalmente conectada (Dense Layer)
 * Versão......: 0.3.0-dev
 * ------------------------------------------------------------
 */

#include "Matriz.h"

#include <cstddef>
#include <istream>
#include <ostream>

namespace neural
{

// NOVIDADE: Enum para escolher a ativação
enum class TipoAtivacao {
    SIGMOID,
    TANH,
    RELU,
    SOFTMAX
};

class Camada
{
private:

    Matriz pesos_;
    Matriz bias_;
    Matriz ultimo_z_;
    Matriz ultima_entrada_;
    Matriz ultima_saida_;
    TipoAtivacao ativacao_;
    Matriz m_pesos_;        // Primeiro momento (Momentum) dos pesos
    Matriz v_pesos_;        // Segundo momento (Magnitude) dos pesos
    Matriz m_bias_;         // Primeiro momento do bias
    Matriz v_bias_;         // Segundo momento do bias
    int iteracoes_adam_ = 0; // Contador de passos (para correção de viés)
    bool otimizador_iniciado_ = false;
    // NOVIDADE: Variáveis de Regularização
    double l2_lambda_ = 0.0;       // Taxa do L2 (0.0 = desligado)
    double dropout_rate_ = 0.0;    // Taxa de Dropout (0.0 = desligado)
    Matriz mascara_dropout_;       // Guarda quais neurônios foram desligados

public:

    TipoAtivacao ativacao() const { return ativacao_; }
    // NOVIDADE: Getters para regularização
    double l2_lambda() const { return l2_lambda_; }
    double dropout_rate() const { return dropout_rate_; }

    // NOVIDADE: Construtor agora aceita L2 e Dropout
    Camada(std::size_t entradas,
           std::size_t saidas,
           TipoAtivacao ativacao = TipoAtivacao::SIGMOID,
           double l2_lambda = 0.0,
           double dropout_rate = 0.0);
    // NOVIDADE: Adicionado o parâmetro 'ativacao' com valor padrão
    Camada(std::size_t entradas,
           std::size_t saidas,
           TipoAtivacao ativacao = TipoAtivacao::SIGMOID);
    //------------------------------------------------------------
    // Construtores
    //------------------------------------------------------------
    Camada(std::size_t entradas,
            std::size_t saidas);
    //------------------------------------------------------------
    // Acesso aos parâmetros
    //------------------------------------------------------------
    const Matriz& pesos() const;
    const Matriz& bias() const;
    void definir_pesos(const Matriz& pesos);
    void definir_bias(const Matriz& bias);
    //------------------------------------------------------------
    // Informações
    //------------------------------------------------------------
    std::size_t entradas() const;
    std::size_t saidas() const;
    //------------------------------------------------------------
    // Forward
    //------------------------------------------------------------
    // NOVIDADE: Forward agora recebe 'bool treino'
    Matriz forward(const Matriz& entrada, bool treino = false);
    //Matriz forward(const Matriz& entrada);
    //------------------------------------------------------------
    // Backpropagation
    //------------------------------------------------------------
    Matriz backward(const Matriz& erro,
                    double learning_rate);
    //------------------------------------------------------------
    // Serialização
    //------------------------------------------------------------
    void salvar(std::ostream& out) const;
    void carregar(std::istream& in);
    void inicializar(std::size_t entradas,
                 std::size_t saidas);

};//Camada

}//neural

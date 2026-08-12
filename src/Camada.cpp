#include <cmath>
#include <random>

#include "../include/Camada.h"
#include "../include/Inicializadores.h"
#include "../include/Ativacoes.h"

namespace neural
{

 // Namespace anônimo para o gerador de números aleatórios do Dropout
namespace {
    std::mt19937 dropout_rng(std::random_device{}());
}

// Construtor atualizado
Camada::Camada(std::size_t entradas, std::size_t saidas, TipoAtivacao ativacao, double l2_lambda, double dropout_rate)
    :
    pesos_(inicializadores::xavier(entradas, saidas)),
    bias_(inicializadores::zeros(1, saidas)),
    ativacao_(ativacao),
    l2_lambda_(l2_lambda),
    dropout_rate_(dropout_rate)
{
}
//------------------------------------------------------------
// Informações
//------------------------------------------------------------

std::size_t Camada::entradas() const
{
    return pesos_.linhas();
}

std::size_t Camada::saidas() const
{
    return pesos_.colunas();
}

// Forward atualizado
Matriz Camada::forward(const Matriz& entrada, bool treino)
{
    ultima_entrada_ = entrada;
    ultimo_z_ = (entrada * pesos_).adicionar_linha(bias_);

    switch (ativacao_)
    {
        case TipoAtivacao::SIGMOID: ultima_saida_ = ativacoes::sigmoid(ultimo_z_); break;
        case TipoAtivacao::TANH:    ultima_saida_ = ativacoes::tanh(ultimo_z_); break;
        case TipoAtivacao::RELU:    ultima_saida_ = ativacoes::relu(ultimo_z_); break;
        case TipoAtivacao::SOFTMAX: ultima_saida_ = ativacoes::softmax(ultimo_z_); break;
    }
    // =========================================================
    // NOVIDADE: Lógica do Dropout (Inverted Dropout)
    // =========================================================
    if (treino && dropout_rate_ > 0.0)
    {
        // Cria a máscara (1.0 = mantém o neurônio, 0.0 = desliga)
        mascara_dropout_ = Matriz(ultima_saida_.linhas(), ultima_saida_.colunas());
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        double keep_prob = 1.0 - dropout_rate_;

        for (std::size_t i = 0; i < ultima_saida_.tamanho(); ++i)
        {
            if (dist(dropout_rng) < keep_prob) {
                mascara_dropout_.dados()[i] = 1.0 / keep_prob; // Escala para manter a magnitude
            } else {
                mascara_dropout_.dados()[i] = 0.0; // Desliga o neurônio
            }
        }
        // Aplica a máscara à saída
        ultima_saida_ = ultima_saida_.hadamard(mascara_dropout_);
    }

    return ultima_saida_;
}
//-------------------------------------------------------------------
// Backward atualizado
Matriz Camada::backward(const Matriz& erro, double learning_rate)
{
    Matriz pesos_antigos = pesos_;
    Matriz derivada;

    switch (ativacao_)
    {
        case TipoAtivacao::SIGMOID: derivada = ativacoes::derivada_sigmoid_saida(ultima_saida_); break;
        case TipoAtivacao::TANH:    derivada = ultima_saida_.aplicar([](double y) { return 1.0 - (y * y); }); break;
        case TipoAtivacao::RELU:    derivada = ultimo_z_.aplicar([](double z) { return z > 0.0 ? 1.0 : 0.0; }); break;
        case TipoAtivacao::SOFTMAX: derivada = Matriz(ultima_saida_.linhas(), ultima_saida_.colunas()); derivada.fill(1.0); break;
    }

    Matriz delta = erro.hadamard(derivada);

    // =========================================================
    // NOVIDADE: Aplicar a máscara do Dropout no gradiente
    // =========================================================
    if (dropout_rate_ > 0.0)
    {
        delta = delta.hadamard(mascara_dropout_);
    }
    // =========================================================

    Matriz gradiente_pesos = ultima_entrada_.transposta() * delta;

    // =========================================================
    // NOVIDADE: Adicionar penalidade L2 ao gradiente dos pesos
    // =========================================================
     if (l2_lambda_ > 0.0)
    {
        // A derivada de (L2/2 * W^2) é L2 * W
        Matriz penalidade = pesos_ * l2_lambda_;
        gradiente_pesos += penalidade;
    }
      double beta1 = 0.9;
    double beta2 = 0.999;
    double epsilon = 1e-8;

    if (!otimizador_iniciado_) {
        m_pesos_ = Matriz(pesos_.linhas(), pesos_.colunas());
        v_pesos_ = Matriz(pesos_.linhas(), pesos_.colunas());
        m_bias_ = Matriz(bias_.linhas(), bias_.colunas());
        v_bias_ = Matriz(bias_.linhas(), bias_.colunas());
        otimizador_iniciado_ = true;
    }
    iteracoes_adam_++;
    double t = static_cast<double>(iteracoes_adam_);
    double m_correcao = 1.0 / (1.0 - std::pow(beta1, t));
    double v_correcao = 1.0 / (1.0 - std::pow(beta2, t));

    for (std::size_t i = 0; i < pesos_.linhas(); ++i) {
        for (std::size_t j = 0; j < pesos_.colunas(); ++j) {
            double g = gradiente_pesos(i, j);
            m_pesos_(i, j) = beta1 * m_pesos_(i, j) + (1.0 - beta1) * g;
            v_pesos_(i, j) = beta2 * v_pesos_(i, j) + (1.0 - beta1) * (g * g);
            double m_hat = m_pesos_(i, j) * m_correcao;
            double v_hat = v_pesos_(i, j) * v_correcao;
            pesos_(i, j) -= learning_rate * m_hat / (std::sqrt(v_hat) + epsilon);
        }
    }

    // Atualização do Bias com Adam (Agora somando todo o lote)
    for (std::size_t j = 0; j < bias_.colunas(); ++j)
    {
        double g = 0.0;
        // Soma o gradiente do bias de todas as amostras do mini-batch
        for (std::size_t b = 0; b < delta.linhas(); ++b)
        {
            g += delta(b, j);
        }

        m_bias_(0, j) = beta1 * m_bias_(0, j) + (1.0 - beta1) * g;
        v_bias_(0, j) = beta2 * v_bias_(0, j) + (1.0 - beta1) * (g * g);

        double m_hat = m_bias_(0, j) * m_correcao;
        double v_hat = v_bias_(0, j) * v_correcao;

        bias_(0, j) -= learning_rate * m_hat / (std::sqrt(v_hat) + epsilon);
    }
//----------------------------------------------------------------------------------------
    return delta * pesos_antigos.transposta();
}

const Matriz& Camada::pesos() const
{
    return pesos_;
}

const Matriz& Camada::bias() const
{
    return bias_;
}

void Camada::definir_pesos(const Matriz& pesos)
{
    pesos_ = pesos;
}

void Camada::definir_bias(const Matriz& bias)
{
    bias_ = bias;
}

void Camada::inicializar(std::size_t entradas,
                         std::size_t saidas)
{
    pesos_ = Matriz(entradas, saidas);
    bias_ = Matriz(1, saidas);
}

}// namespace neural

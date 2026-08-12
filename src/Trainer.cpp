#include "../include/Trainer.h"
#include "../include/Loss.h"
#include <iostream>
#include <algorithm>
#include <numeric>
#include <random>



namespace neural
{

 namespace {
    std::mt19937 batch_rng(std::random_device{}());
}

void Trainer::treinar(
    RedeNeural& rede,
    const Dataset& dataset,
    std::size_t epocas,
    double learning_rate,
    bool verbose,
    std::size_t batch_size)
{
    std::size_t n_entradas = dataset.entrada(0).colunas();
    std::size_t n_saidas = dataset.saida(0).colunas();

    std::vector<std::size_t> indices(dataset.tamanho());
    std::iota(indices.begin(), indices.end(), 0);

    for (std::size_t epoca = 0; epoca < epocas; ++epoca)
    {
        std::shuffle(indices.begin(), indices.end(), batch_rng);

        double erro_total = 0.0;
        std::size_t acertos = 0;

        for (std::size_t i = 0; i < dataset.tamanho(); i += batch_size)
        {
            std::size_t lote_atual = std::min(batch_size, dataset.tamanho() - i);

            Matriz batch_entrada(lote_atual, n_entradas);
            Matriz batch_saida(lote_atual, n_saidas);

            for (std::size_t b = 0; b < lote_atual; ++b)
            {
                std::size_t idx = indices[i + b];
                for (std::size_t j = 0; j < n_entradas; ++j)
                    batch_entrada(b, j) = dataset.entrada(idx)(0, j);

                for (std::size_t j = 0; j < n_saidas; ++j)
                    batch_saida(b, j) = dataset.saida(idx)(0, j);
            }

            // 1. Forward (A variável 'previsto' é declarada AQUI)
            Matriz previsto = rede.forward(batch_entrada, true);

            // Cálculo do Erro (MSE para binário, Cross-Entropy para multiclasse)
            if (n_saidas == 1) {
                erro_total += loss::mse(batch_saida, previsto) * lote_atual;
            } else {
                erro_total += loss::cross_entropy(batch_saida, previsto) * lote_atual;
            }

            // Cálculo da Acurácia (Corrigido para Binário e Multiclasse)
            for (std::size_t b = 0; b < lote_atual; ++b)
            {
                int idx_prev = 0, idx_esp = 0;

                if (n_saidas == 1) {
                    // Binário: Sigmoid > 0.5 é 1, senão 0
                    idx_prev = (previsto(b, 0) > 0.5) ? 1 : 0;
                    idx_esp = static_cast<int>(batch_saida(b, 0));
                } else {
                    // Multiclasse: Maior valor (ArgMax)
                    double max_prev = previsto(b, 0), max_esp = batch_saida(b, 0);
                    for (std::size_t j = 1; j < n_saidas; ++j) {
                        if (previsto(b, j) > max_prev) { max_prev = previsto(b, j); idx_prev = j; }
                        if (batch_saida(b, j) > max_esp) { max_esp = batch_saida(b, j); idx_esp = j; }
                    }
                }
                if (idx_prev == idx_esp) acertos++;
            }

            // 2. Backward
            Matriz gradiente;
            if (n_saidas == 1) {
                gradiente = loss::mse_derivada(batch_saida, previsto);
            } else {
                gradiente = loss::cross_entropy_derivada(batch_saida, previsto);
            }
            rede.backward(gradiente, learning_rate);
        }

        if (verbose && epoca % 100 == 0)
        {
            double acuracia = (static_cast<double>(acertos) / dataset.tamanho()) * 100.0;
            std::cout << "Epoca " << epoca
                      << " | Erro: " << erro_total / dataset.tamanho()
                      << " | Acuracia: " << acuracia << "%"
                      << std::endl;
        }
    }
}

}//neural

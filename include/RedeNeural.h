#pragma once

/**
 * ------------------------------------------------------------
 * NeuralCPP
 * ------------------------------------------------------------
 * Arquivo.....: RedeNeural.h
 * Descrição...: Rede Neural FeedForward
 * Versão......: 0.3.0-dev
 * ------------------------------------------------------------
 */

#include "Camada.h"

#include <string>
#include <vector>
#include <cstddef>


namespace neural
{

class RedeNeural
{
private:

    std::vector<Camada> camadas_;
    // NOVIDADE: Guardar os dados do StandardScaler
    std::vector<double> scaler_medias_;
    std::vector<double> scaler_desvios_;

public:

    //------------------------------------------------------------
    // Construção da rede
    //------------------------------------------------------------

    void adicionar(const Camada& camada);

    std::size_t quantidade_camadas() const;

    //------------------------------------------------------------
    // Inferência
    //------------------------------------------------------------

    Matriz forward(const Matriz& entrada, bool treino = false);

    //------------------------------------------------------------
    // Treinamento
    //------------------------------------------------------------

    void backward(const Matriz& erro,
                  double learning_rate);

     //------------------------------------------------------------
    // Persistência
    //------------------------------------------------------------

    void salvar(const std::string& arquivo) const;

    void carregar(const std::string& arquivo);

    const Camada& camada(std::size_t indice) const;

    Camada& camada(std::size_t indice);

    void limpar();

    // NOVIDADE: Método para injetar o normalizador na rede
    void definir_normalizador(const std::vector<double>& medias,
                              const std::vector<double>& desvios) {
        scaler_medias_ = medias;
        scaler_desvios_ = desvios;
    }

    // NOVIDADE: Getters para o normalizador
    const std::vector<double>& obter_medias() const { return scaler_medias_; }
    const std::vector<double>& obter_desvios() const { return scaler_desvios_; }

};//RedeNeural

}//neural

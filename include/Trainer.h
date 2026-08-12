#pragma once

/**
 * ------------------------------------------------------------
 * NeuralCPP
 * ------------------------------------------------------------
 * Arquivo.....: Trainer.h
 * Descrição...: Responsável pelo treinamento da rede
 * Versão......: 0.3.0-dev
 * ------------------------------------------------------------
 */

#include "RedeNeural.h"
#include "Matriz.h"
#include "Dataset.h"

using namespace neural;

#include <vector>

namespace neural
{

class Trainer
{
public:

    void treinar(
        RedeNeural& rede,
        const Dataset& dataset,
        std::size_t epocas,
        double learning_rate,
        bool verbose = true,
        std::size_t batch_size = 16);


};//Trainer

}//neural

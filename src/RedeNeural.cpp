#include "../include/RedeNeural.h"
#include "../include/BinaryWriter.h"
#include "../include/BinaryReader.h"
#include "../include/FormatoModelo.h"

#include <stdexcept>

namespace neural
{

void RedeNeural::adicionar(const Camada& camada)
{
    camadas_.push_back(camada);
}

std::size_t RedeNeural::quantidade_camadas() const
{
    return camadas_.size();
}

Matriz RedeNeural::forward(const Matriz& entrada, bool treino)
{
    Matriz saida = entrada;

    for (Camada& camada : camadas_)
    {
        // Passa o flag 'treino' para a camada
        saida = camada.forward(saida, treino);
    }

    return saida;
}

void RedeNeural::backward(const Matriz& erro,
                          double learning_rate)
{
    Matriz gradiente = erro;

    for (std::size_t i = camadas_.size(); i-- > 0;)
    {
        gradiente = camadas_[i].backward(
            gradiente,
            learning_rate);
    }
}

const Camada& RedeNeural::camada(std::size_t indice) const
{
    return camadas_.at(indice);
}

Camada& RedeNeural::camada(std::size_t indice)
{
    return camadas_.at(indice);
}
void RedeNeural::limpar()
{
    camadas_.clear();
}

void RedeNeural::salvar(const std::string& nome) const
{
    BinaryWriter writer(nome);

    if (!writer.aberto())
    {
        throw std::runtime_error("Nao foi possivel criar o arquivo.");
    }

    // Cabeçalho
    writer.write(std::string("NCPP"));
    writer.write(VERSAO_MODELO);

    // =========================================================
    // NOVIDADE: Salvar o StandardScaler
    // =========================================================
    writer.write(scaler_medias_.size());
    for (double m : scaler_medias_) writer.write(m);
    for (double d : scaler_desvios_) writer.write(d);
    // =========================================================

    // Quantidade de camadas
    writer.write(camadas_.size());

    // Camadas
    for (const Camada& camada : camadas_)
    {
        writer.write(camada.entradas());
        writer.write(camada.saidas());

        writer.write(static_cast<int>(camada.ativacao()));
        writer.write(static_cast<double>(camada.l2_lambda()));
        writer.write(static_cast<double>(camada.dropout_rate()));

        writer.write(camada.pesos());
        writer.write(camada.bias());
    }
}

void RedeNeural::carregar(const std::string& nome)
{
    BinaryReader reader(nome);

    if (!reader.aberto())
    {
        throw std::runtime_error("Nao foi possivel abrir o arquivo.");
    }

    camadas_.clear();

    // Cabeçalho
    std::string assinatura;
    reader.read(assinatura);

    if (assinatura != "NCPP")
    {
        throw std::runtime_error("Arquivo invalido.");
    }

    std::uint32_t versao;
    reader.read(versao);

    if (versao != VERSAO_MODELO)
    {
        throw std::runtime_error("Versao do modelo nao suportada.");
    }

    // =========================================================
    // NOVIDADE: Carregar o StandardScaler
    // =========================================================
    std::size_t scaler_size;
    reader.read(scaler_size);

    scaler_medias_.resize(scaler_size);
    scaler_desvios_.resize(scaler_size);

    for (std::size_t i = 0; i < scaler_size; ++i) reader.read(scaler_medias_[i]);
    for (std::size_t i = 0; i < scaler_size; ++i) reader.read(scaler_desvios_[i]);
    // =========================================================

    // Número de camadas
    std::size_t quantidade;
    reader.read(quantidade);

    // Camadas
    for (std::size_t i = 0; i < quantidade; ++i)
    {
        std::size_t entradas;
        std::size_t saidas;
        int ativacao_int;
        double l2;
        double dropout;

        reader.read(entradas);
        reader.read(saidas);
        reader.read(ativacao_int);
        reader.read(l2);
        reader.read(dropout);

        TipoAtivacao ativacao = static_cast<TipoAtivacao>(ativacao_int);

        Matriz pesos;
        Matriz bias;

        reader.read(pesos);
        reader.read(bias);

        Camada camada(entradas, saidas, ativacao, l2, dropout);
        camada.definir_pesos(pesos);
        camada.definir_bias(bias);

        camadas_.push_back(camada);
    }
}
//----------------------------------------------------------------------------------------------
}//neural

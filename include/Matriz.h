#pragma once

#include <vector>
#include <iostream>
#include <cstddef>
#include <stdexcept>


namespace neural
{

class Matriz
{

private:

    std::size_t linhas_;
    std::size_t colunas_;

    std::vector<double> dados_;


public:

    // Construtores
    Matriz();

    Matriz(std::size_t linhas,
           std::size_t colunas);


    // Regra dos cinco
    Matriz(const Matriz& outra);

    Matriz(Matriz&& outra) noexcept;

    Matriz& operator=(const Matriz& outra);

    Matriz& operator=(Matriz&& outra) noexcept;


    // Informações
    std::size_t linhas() const;

    std::size_t colunas() const;

    std::size_t tamanho() const;

    bool vazia() const;



    // Acesso
    double& operator()(std::size_t linha,
                       std::size_t coluna);


    const double& operator()(std::size_t linha,
                             std::size_t coluna) const;



    // Dados internos
    std::vector<double>& dados();

    const std::vector<double>& dados() const;



    // Manipulação
    void fill(double valor);


    void resize(std::size_t novas_linhas,
                std::size_t novas_colunas);

    // Operadores matemáticos

    Matriz operator+(const Matriz& outra) const;

    Matriz operator-(const Matriz& outra) const;


    Matriz operator*(double valor) const;

    Matriz operator/(double valor) const;



    Matriz& operator+=(const Matriz& outra);

    Matriz& operator-=(const Matriz& outra);


    Matriz& operator*=(double valor);


    bool operator==(const Matriz& outra) const;

    bool operator!=(const Matriz& outra) const;
//===============================================
  // Operações matriciais

    Matriz adicionar_linha(const Matriz& linha) const;

    Matriz operator*(const Matriz& outra) const;


    Matriz transposta() const;


    Matriz hadamard(const Matriz& outra) const;



    // Criadores

    static Matriz zeros(std::size_t linhas,
                        std::size_t colunas);


    static Matriz ones(std::size_t linhas,
                       std::size_t colunas);


    static Matriz identidade(std::size_t tamanho);

    // Exibição
    void imprimir() const;
//=============================================

template<typename Func>
Matriz aplicar(Func func) const
{
    Matriz resultado(linhas(), colunas());

    const auto& origem = dados();
    auto& destino = resultado.dados();

    for (std::size_t i = 0; i < origem.size(); ++i)
    {
        destino[i] = func(origem[i]);
    }

    return resultado;
}

};

    Matriz operator*(double valor,
                 const Matriz& matriz);


}

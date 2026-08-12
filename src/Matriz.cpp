#include "../include/Matriz.h"

namespace neural
{


Matriz::Matriz()
:
linhas_(0),
colunas_(0)
{

}



Matriz::Matriz(std::size_t linhas,
               std::size_t colunas)
:
linhas_(linhas),
colunas_(colunas),
dados_(linhas * colunas,0.0)
{

}



// Cópia

Matriz::Matriz(const Matriz& outra)
:
linhas_(outra.linhas_),
colunas_(outra.colunas_),
dados_(outra.dados_)
{

}



// Movimento

Matriz::Matriz(Matriz&& outra) noexcept
:
linhas_(outra.linhas_),
colunas_(outra.colunas_),
dados_(std::move(outra.dados_))
{

    outra.linhas_=0;
    outra.colunas_=0;

}



// Atribuição cópia

Matriz& Matriz::operator=(const Matriz& outra)
{

    if(this != &outra)
    {

        linhas_=outra.linhas_;
        colunas_=outra.colunas_;
        dados_=outra.dados_;

    }


    return *this;

}

//======================================================
Matriz Matriz::adicionar_linha(const Matriz& linha) const
{
    if (linha.linhas() != 1)
        throw std::invalid_argument("A matriz deve possuir apenas uma linha.");

    if (linha.colunas() != colunas())
        throw std::invalid_argument("Número de colunas incompatível.");

    Matriz resultado(*this);

    for (std::size_t i = 0; i < linhas(); ++i)
    {
        for (std::size_t j = 0; j < colunas(); ++j)
        {
            resultado(i, j) += linha(0, j);
        }
    }

    return resultado;
}
//======================================================


// Atribuição movimento

Matriz& Matriz::operator=(Matriz&& outra) noexcept
{

    if(this != &outra)
    {

        linhas_=outra.linhas_;
        colunas_=outra.colunas_;
        dados_=std::move(outra.dados_);


        outra.linhas_=0;
        outra.colunas_=0;

    }


    return *this;

}




std::size_t Matriz::linhas() const
{
    return linhas_;
}



std::size_t Matriz::colunas() const
{
    return colunas_;
}



std::size_t Matriz::tamanho() const
{
    return dados_.size();
}



bool Matriz::vazia() const
{
    return dados_.empty();
}





double& Matriz::operator()(std::size_t linha,
                           std::size_t coluna)
{

    if(linha >= linhas_ ||
       coluna >= colunas_)
    {
        throw std::out_of_range(
            "Indice invalido"
        );
    }


    return dados_[linha*colunas_+coluna];

}




const double& Matriz::operator()(std::size_t linha,
                                 std::size_t coluna) const
{

    if(linha >= linhas_ ||
       coluna >= colunas_)
    {
        throw std::out_of_range(
            "Indice invalido"
        );
    }


    return dados_[linha*colunas_+coluna];

}





std::vector<double>& Matriz::dados()
{
    return dados_;
}




const std::vector<double>& Matriz::dados() const
{
    return dados_;
}





void Matriz::fill(double valor)
{

    for(double& x : dados_)
    {
        x = valor;
    }

}





void Matriz::resize(std::size_t novas_linhas,
                    std::size_t novas_colunas)
{

    linhas_=novas_linhas;

    colunas_=novas_colunas;


    dados_.resize(
        linhas_*colunas_,
        0.0
    );

}




void Matriz::imprimir() const
{

    for(std::size_t i=0;i<linhas_;i++)
    {

        for(std::size_t j=0;j<colunas_;j++)
        {

            std::cout
            << operator()(i,j)
            << " ";

        }

        std::cout<<"\n";

    }

}

    Matriz Matriz::operator+(const Matriz& outra) const
    {

        if(linhas_ != outra.linhas_ ||
           colunas_ != outra.colunas_)
        {
            throw std::invalid_argument(
                "Matrizes com dimensoes diferentes"
            );
        }


        Matriz resultado(linhas_,colunas_);


        for(std::size_t i=0;i<dados_.size();i++)
        {
            resultado.dados_[i] =
                dados_[i] + outra.dados_[i];
        }


        return resultado;

    }

    Matriz Matriz::operator-(const Matriz& outra) const
    {

        if(linhas_ != outra.linhas_ ||
           colunas_ != outra.colunas_)
        {
            throw std::invalid_argument(
                "Matrizes com dimensoes diferentes"
            );
        }


        Matriz resultado(linhas_,colunas_);


        for(std::size_t i=0;i<dados_.size();i++)
        {
            resultado.dados_[i] =
                dados_[i] - outra.dados_[i];
        }


        return resultado;

    }

    Matriz Matriz::operator*(double valor) const
    {

        Matriz resultado(*this);


        for(double& x : resultado.dados_)
        {
            x*=valor;
        }


        return resultado;

    }

    Matriz Matriz::operator/(double valor) const
    {

        if(valor==0)
        {
            throw std::invalid_argument(
                "Divisao por zero"
            );
        }


        Matriz resultado(*this);


        for(double& x : resultado.dados_)
        {
            x/=valor;
        }


        return resultado;

    }

    Matriz& Matriz::operator+=(const Matriz& outra)
    {

        if(linhas_ != outra.linhas_ ||
           colunas_ != outra.colunas_)
        {
            throw std::invalid_argument(
                "Dimensoes diferentes"
            );
        }


        for(std::size_t i=0;i<dados_.size();i++)
        {
            dados_[i]+=outra.dados_[i];
        }


        return *this;

    }

    Matriz& Matriz::operator-=(const Matriz& outra)
    {

        if(linhas_ != outra.linhas_ ||
           colunas_ != outra.colunas_)
        {
            throw std::invalid_argument(
                "Dimensoes diferentes"
            );
        }


        for(std::size_t i=0;i<dados_.size();i++)
        {
            dados_[i]-=outra.dados_[i];
        }


        return *this;

    }

    Matriz& Matriz::operator*=(double valor)
    {

        for(double& x : dados_)
        {
            x*=valor;
        }


        return *this;

    }

    bool Matriz::operator==(const Matriz& outra) const
    {

        return linhas_==outra.linhas_
            &&
               colunas_==outra.colunas_
            &&
               dados_==outra.dados_;

    }

    bool Matriz::operator!=(const Matriz& outra) const
    {
        return !(*this==outra);
    }

    Matriz operator*(double valor,
                 const Matriz& matriz)
    {
        return matriz * valor;
    }

    //====================================================
    // Multiplicação matricial
    //====================================================

    Matriz Matriz::operator*(const Matriz& outra) const
    {

        if(colunas_ != outra.linhas_)
        {
            throw std::invalid_argument(
                "Dimensoes invalidas para multiplicacao"
            );
        }


        Matriz resultado(
            linhas_,
            outra.colunas_
        );


        for(std::size_t i=0;i<linhas_;i++)
        {

            for(std::size_t j=0;j<outra.colunas_;j++)
            {

                double soma = 0.0;


                for(std::size_t k=0;k<colunas_;k++)
                {

                    soma +=
                    (*this)(i,k)
                    *
                    outra(k,j);

                }


                resultado(i,j)=soma;

            }

        }


        return resultado;

    }

    //=====================================================
    Matriz Matriz::transposta() const
    {

        Matriz resultado(
            colunas_,
            linhas_
        );


        for(std::size_t i=0;i<linhas_;i++)
        {

            for(std::size_t j=0;j<colunas_;j++)
            {

                resultado(j,i)
                =
                (*this)(i,j);

            }

        }


        return resultado;

    }
    //===================================================
    Matriz Matriz::hadamard(const Matriz& outra) const
    {

        if(linhas_ != outra.linhas_
           ||
           colunas_ != outra.colunas_)
        {
            throw std::invalid_argument(
                "Dimensoes diferentes no Hadamard"
            );
        }


        Matriz resultado(
            linhas_,
            colunas_
        );


        for(std::size_t i=0;i<dados_.size();i++)
        {
            resultado.dados_[i]
            =
            dados_[i]
            *
            outra.dados_[i];
        }


        return resultado;

    }
    //=========================================
    Matriz Matriz::zeros(std::size_t linhas,
                     std::size_t colunas)
    {

        return Matriz(linhas,colunas);

    }
    //=============================================
    Matriz Matriz::ones(std::size_t linhas,
                    std::size_t colunas)
    {

        Matriz resultado(
            linhas,
            colunas
        );


        resultado.fill(1.0);


        return resultado;

    }
//==============================================
    Matriz Matriz::identidade(std::size_t tamanho)
    {

        Matriz resultado(
            tamanho,
            tamanho
        );


        for(std::size_t i=0;i<tamanho;i++)
        {
            resultado(i,i)=1.0;
        }


        return resultado;

    }
//=================================================


}

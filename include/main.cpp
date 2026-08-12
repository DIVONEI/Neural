#include <iostream>

#include "../include/Matriz.h"


int main()
{

    neural::Matriz A(3,3);


    A(0,0)=1;
    A(0,1)=2;
    A(0,2)=3;

    A(1,0)=4;
    A(1,1)=5;
    A(1,2)=6;

    A(2,0)=7;
    A(2,1)=8;
    A(2,2)=9;



    std::cout << "Matriz A:\n\n";


    A.imprimir();



    std::cout << "\nDimensoes:\n";

    std::cout
        << A.linhas()
        << " x "
        << A.colunas()
        << "\n";
std::cout<<"\nTeste copia:\n";

neural::Matriz B=A;

B.imprimir();



std::cout<<"\nTeste fill:\n";

B.fill(5);

B.imprimir();



std::cout<<"\nTamanho: ";

std::cout<<B.tamanho()<<"\n";
//=======================================================
std::cout<<"\nTeste soma:\n";

//neural::Matriz B(3,3);

B.fill(1);


neural::Matriz C = A + B;

C.imprimir();



std::cout<<"\nTeste multiplicacao escalar:\n";


neural::Matriz D = A * 2.0;


D.imprimir();



std::cout<<"\nTeste +=:\n";


A += B;


A.imprimir();

    return 0;
}




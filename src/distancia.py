"""
distancia.py

Cálculo da Distância de Hamming entre dois hashes (strings de bits de
mesmo comprimento) e sua versão normalizada, conforme definido na
seção 6.4 do TCC.
"""


def hamming(hash_a, hash_b):
    """Distância de Hamming bruta: número de posições em que os bits diferem."""
    if len(hash_a) != len(hash_b):
        raise ValueError(
            f"Hashes de comprimentos diferentes: {len(hash_a)} vs {len(hash_b)}. "
            "Só compare hashes gerados pelo mesmo algoritmo e mesmo hash_size."
        )
    return sum(a != b for a, b in zip(hash_a, hash_b))


def hamming_normalizada(hash_a, hash_b):
    """
    Distância de Hamming dividida pelo número total de bits, resultando
    em um valor entre 0.0 (idênticos) e 1.0 (totalmente diferentes).
    Essa é a métrica usada para comparar algoritmos de comprimentos
    de hash distintos na mesma escala (seção 6.4 do TCC).
    """
    d = hamming(hash_a, hash_b)
    return d / len(hash_a)


if __name__ == "__main__":
    # Teste rápido
    a = "11001100"
    b = "11001110"
    print("Hamming bruta:", hamming(a, b))
    print("Hamming normalizada:", hamming_normalizada(a, b))

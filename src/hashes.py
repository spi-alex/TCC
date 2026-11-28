"""
hashes.py

Implementação própria dos três algoritmos de hashing perceptual usados no
núcleo do TCC (aHash, pHash, dHash), sem depender da biblioteca externa
'imagehash' (que pode não estar disponível em todos os ambientes).

Cada função recebe um caminho de imagem e devolve:
  - uma string de bits ("0101...") representando o hash
  - o mesmo hash como inteiro (útil para debug)

A Distância de Hamming e sua versão normalizada estão em distancia.py.

Uso individual (para teste rápido):
    python3 hashes.py caminho/para/imagem.jpg
"""

import sys
import numpy as np
from PIL import Image
from scipy.fftpack import dct


def _carregar_cinza(caminho, tamanho):
    """Abre a imagem, converte para tons de cinza e redimensiona."""
    img = Image.open(caminho).convert("L")
    img = img.resize(tamanho, Image.LANCZOS)
    return np.asarray(img, dtype=np.float64)


def ahash(caminho, hash_size=8):
    """
    Average Hash.
    Reduz a imagem para hash_size x hash_size, calcula a média de
    intensidade e marca 1 para pixels acima da média, 0 caso contrário.
    """
    arr = _carregar_cinza(caminho, (hash_size, hash_size))
    media = arr.mean()
    bits = (arr > media).flatten()
    bitstring = "".join("1" if b else "0" for b in bits)
    return bitstring


def dhash(caminho, hash_size=8):
    """
    Difference Hash.
    Compara cada pixel com o vizinho à direita: 1 se o pixel é mais
    intenso que o vizinho, 0 caso contrário. Usa (hash_size+1) colunas
    para gerar hash_size diferenças por linha.
    """
    arr = _carregar_cinza(caminho, (hash_size + 1, hash_size))
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    bitstring = "".join("1" if b else "0" for b in bits)
    return bitstring


def phash(caminho, hash_size=8, highfreq_factor=4):
    """
    Perceptual Hash (baseado em DCT).
    Reduz a imagem, aplica a Transformada Discreta de Cosseno 2D,
    mantém o bloco de baixa frequência (hash_size x hash_size) no
    canto superior esquerdo (excluindo o termo DC) e marca 1 para
    coeficientes acima da mediana.
    """
    img_size = hash_size * highfreq_factor
    arr = _carregar_cinza(caminho, (img_size, img_size))

    dct_2d = dct(dct(arr, axis=0, norm="ortho"), axis=1, norm="ortho")
    bloco_baixa_freq = dct_2d[:hash_size, :hash_size]

    # Exclui o coeficiente DC (posição 0,0) do cálculo da mediana,
    # pois ele reflete apenas o brilho médio, não estrutura da imagem.
    valores = bloco_baixa_freq.flatten()
    mediana = np.median(valores[1:])

    bits = (bloco_baixa_freq.flatten() > mediana)
    bitstring = "".join("1" if b else "0" for b in bits)
    return bitstring


ALGORITMOS = {
    "aHash": ahash,
    "dHash": dhash,
    "pHash": phash,
}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Uso: python3 hashes.py caminho/para/imagem.jpg")
        sys.exit(1)

    caminho = sys.argv[1]
    for nome, funcao in ALGORITMOS.items():
        h = funcao(caminho)
        print(f"{nome}: {h}  ({len(h)} bits)")

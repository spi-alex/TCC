"""
gerar_dataset_teste.py

Gera um pequeno conjunto de imagens SINTÉTICAS de "veículos" (formas
coloridas simples) só para você testar a pipeline inteira (degradar ->
extrair_e_comparar -> analisar) antes de ter fotos reais.

NÃO é o banco de imagens do TCC. Sirva-se disso apenas para validar que
o código funciona. Assim que tiver fotos reais, troque o conteúdo de
data/originals/ por elas (uma imagem por veículo, nomeada de forma
simples, ex.: carro01.jpg, carro02.jpg, ...).

USO:
    python3 gerar_dataset_teste.py --n 10 --saida ../data/originals
"""

import argparse
import os
import random

import numpy as np
from PIL import Image, ImageDraw


CORES = [
    (200, 30, 30), (30, 60, 200), (20, 150, 20), (240, 240, 240),
    (30, 30, 30), (230, 200, 20), (150, 30, 150), (30, 200, 200),
]


def gerar_veiculo_sintetico(largura, altura, cor, semente):
    """Desenha uma forma simples (retângulo + 'janelas') representando um carro."""
    rng = random.Random(semente)
    img = Image.new("RGB", (largura, altura), (180, 180, 180))  # fundo tipo "asfalto"
    draw = ImageDraw.Draw(img)

    corpo_w = int(largura * 0.6)
    corpo_h = int(altura * 0.35)
    x0 = (largura - corpo_w) // 2 + rng.randint(-10, 10)
    y0 = (altura - corpo_h) // 2 + rng.randint(-10, 10)
    x1, y1 = x0 + corpo_w, y0 + corpo_h

    draw.rounded_rectangle([x0, y0, x1, y1], radius=20, fill=cor, outline=(0, 0, 0))

    # "janelas"
    jw = corpo_w // 4
    jh = corpo_h // 3
    draw.rectangle([x0 + jw, y0 + 5, x0 + 2 * jw, y0 + jh], fill=(180, 220, 240))
    draw.rectangle([x1 - 2 * jw, y0 + 5, x1 - jw, y0 + jh], fill=(180, 220, 240))

    # "rodas"
    r = corpo_h // 4
    draw.ellipse([x0 + 10, y1 - r, x0 + 10 + 2 * r, y1 + r], fill=(20, 20, 20))
    draw.ellipse([x1 - 10 - 2 * r, y1 - r, x1 - 10, y1 + r], fill=(20, 20, 20))

    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10, help="quantidade de veículos sintéticos")
    parser.add_argument("--saida", default="../data/originals")
    parser.add_argument("--largura", type=int, default=400)
    parser.add_argument("--altura", type=int, default=300)
    args = parser.parse_args()

    os.makedirs(args.saida, exist_ok=True)

    for i in range(args.n):
        cor = CORES[i % len(CORES)]
        img = gerar_veiculo_sintetico(args.largura, args.altura, cor, semente=i)
        nome = f"carro{str(i+1).zfill(2)}.jpg"
        img.save(os.path.join(args.saida, nome), quality=95)

    print(f"{args.n} imagens sintéticas geradas em {args.saida}")
    print("Estas imagens são só para testar a pipeline — substitua por fotos reais depois.")


if __name__ == "__main__":
    main()

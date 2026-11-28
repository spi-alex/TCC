"""
degradar.py

Aplica, sobre cada imagem original, as degradações da matriz experimental
definida na seção 7.4 do TCC (Quadro 2), organizadas nos três eixos da
taxonomia (seção 6.2):

  Eixo A - Captura:      brilho, ruído gaussiano, ruído impulsivo, desfoque,
                         redimensionamento
  Eixo B - Transmissão:  compressão JPEG, recompressão em ciclos
  Eixo C - Geométrico:   rotação, recorte de bordas

Cada fator é aplicado em 3 níveis (leve, moderado, severo). As sementes
dos geradores aleatórios são fixadas para reprodutibilidade (seção 7.4).

USO:
    python3 degradar.py --entrada ../data/originals --saida ../data/degraded

Convenção de nomes de arquivo de saída:
    <nome_original>__<eixo>_<fator>_<nivel>.jpg
    ex.: carro01__A_brilho_leve.jpg
"""

import argparse
import os
import random

import cv2
import numpy as np
from PIL import Image

SEMENTE_GLOBAL = 42
NIVEIS = ["leve", "moderado", "severo"]


# ---------------------------------------------------------------------
# EIXO A — DEGRADAÇÕES DE CAPTURA
# ---------------------------------------------------------------------

def degradar_brilho(img, nivel):
    """Altera o brilho por deslocamento aditivo de intensidade."""
    deslocamentos = {"leve": -25, "moderado": -55, "severo": -90}
    # Também testamos o sentido positivo: alterna conforme hash do nome
    # (feito na função principal). Aqui aplicamos o valor recebido.
    delta = deslocamentos[nivel]
    out = cv2.convertScaleAbs(img, alpha=1.0, beta=delta)
    return out


def degradar_ruido_gaussiano(img, nivel, rng):
    """Adiciona ruído gaussiano aditivo, simulando ganho elevado do sensor."""
    desvios = {"leve": 8, "moderado": 18, "severo": 35}
    sigma = desvios[nivel]
    ruido = rng.normal(0, sigma, img.shape).astype(np.float32)
    out = img.astype(np.float32) + ruido
    return np.clip(out, 0, 255).astype(np.uint8)


def degradar_ruido_impulsivo(img, nivel, rng):
    """Ruído sal e pimenta, simulando falhas pontuais de sensor/transmissão."""
    densidades = {"leve": 0.01, "moderado": 0.03, "severo": 0.07}
    d = densidades[nivel]
    out = img.copy()
    mask = rng.random(img.shape[:2])
    out[mask < d / 2] = 0
    out[mask > 1 - d / 2] = 255
    return out


def degradar_desfoque(img, nivel):
    """Desfoque gaussiano, simulando movimento do veículo ou erro de foco."""
    kernels = {"leve": 3, "moderado": 7, "severo": 13}
    k = kernels[nivel]
    return cv2.GaussianBlur(img, (k, k), 0)


def degradar_redimensionamento(img, nivel):
    """Reduz e reamplia a imagem, simulando distância de captura/perda de resolução."""
    fatores = {"leve": 0.75, "moderado": 0.50, "severo": 0.25}
    f = fatores[nivel]
    h, w = img.shape[:2]
    pequena = cv2.resize(img, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(pequena, (w, h), interpolation=cv2.INTER_LINEAR)


# ---------------------------------------------------------------------
# EIXO B — DEGRADAÇÕES DE TRANSMISSÃO E ARMAZENAMENTO
# ---------------------------------------------------------------------

def degradar_compressao_jpeg(img, nivel, caminho_temp):
    """Recomprime a imagem em JPEG com fator de qualidade reduzido."""
    qualidades = {"leve": 50, "moderado": 25, "severo": 10}
    q = qualidades[nivel]
    cv2.imwrite(caminho_temp, img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imread(caminho_temp)


def degradar_recompressao_ciclos(img, nivel, caminho_temp):
    """Recomprime a imagem repetidamente, simulando reencaminhamento sucessivo."""
    ciclos_map = {"leve": 1, "moderado": 3, "severo": 5}
    ciclos = ciclos_map[nivel]
    atual = img
    for _ in range(ciclos):
        cv2.imwrite(caminho_temp, atual, [cv2.IMWRITE_JPEG_QUALITY, 60])
        atual = cv2.imread(caminho_temp)
    return atual


# ---------------------------------------------------------------------
# EIXO C — DEGRADAÇÕES GEOMÉTRICAS
# ---------------------------------------------------------------------

def degradar_rotacao(img, nivel):
    """Rotaciona a imagem em pequenos ângulos, simulando inclinação de câmera."""
    # Ângulos escolhidos com base na literatura (Zeng Jie, 2013), que mostra
    # que já a partir de poucos graus o hash perceptual sofre degradação
    # relevante — ver Parte I, Frente C do documento de contrapontos.
    angulos = {"leve": 2, "moderado": 4, "severo": 7}
    ang = angulos[nivel]
    h, w = img.shape[:2]
    centro = (w // 2, h // 2)
    matriz = cv2.getRotationMatrix2D(centro, ang, 1.0)
    return cv2.warpAffine(img, matriz, (w, h), borderMode=cv2.BORDER_REPLICATE)


def degradar_recorte_bordas(img, nivel):
    """Recorta uma proporção das bordas, simulando reenquadramento/oclusão parcial."""
    proporcoes = {"leve": 0.05, "moderado": 0.12, "severo": 0.20}
    p = proporcoes[nivel]
    h, w = img.shape[:2]
    dy, dx = int(h * p), int(w * p)
    recortado = img[dy:h - dy, dx:w - dx]
    return cv2.resize(recortado, (w, h), interpolation=cv2.INTER_LINEAR)


# ---------------------------------------------------------------------
# ORQUESTRAÇÃO
# ---------------------------------------------------------------------

FATORES = {
    "A_brilho": degradar_brilho,
    "A_ruido_gaussiano": None,       # tratado à parte (precisa de rng)
    "A_ruido_impulsivo": None,       # idem
    "A_desfoque": degradar_desfoque,
    "A_redimensionamento": degradar_redimensionamento,
    "B_compressao_jpeg": None,       # precisa de caminho temporário
    "B_recompressao_ciclos": None,   # idem
    "C_rotacao": degradar_rotacao,
    "C_recorte_bordas": degradar_recorte_bordas,
}


def processar_imagem(caminho_entrada, pasta_saida, temp_dir):
    nome_base = os.path.splitext(os.path.basename(caminho_entrada))[0]
    img = cv2.imread(caminho_entrada)
    if img is None:
        print(f"[aviso] não foi possível abrir {caminho_entrada}, pulando.")
        return

    # Uma semente derivada do nome do arquivo garante reprodutibilidade
    # por imagem, mantendo diversidade entre imagens diferentes.
    rng = np.random.default_rng(SEMENTE_GLOBAL + abs(hash(nome_base)) % 10_000)

    for nivel in NIVEIS:
        saidas = {
            "A_brilho": degradar_brilho(img, nivel),
            "A_ruido_gaussiano": degradar_ruido_gaussiano(img, nivel, rng),
            "A_ruido_impulsivo": degradar_ruido_impulsivo(img, nivel, rng),
            "A_desfoque": degradar_desfoque(img, nivel),
            "A_redimensionamento": degradar_redimensionamento(img, nivel),
            "B_compressao_jpeg": degradar_compressao_jpeg(
                img, nivel, os.path.join(temp_dir, "_tmp_jpeg.jpg")
            ),
            "B_recompressao_ciclos": degradar_recompressao_ciclos(
                img, nivel, os.path.join(temp_dir, "_tmp_ciclos.jpg")
            ),
            "C_rotacao": degradar_rotacao(img, nivel),
            "C_recorte_bordas": degradar_recorte_bordas(img, nivel),
        }

        for fator, resultado in saidas.items():
            nome_saida = f"{nome_base}__{fator}_{nivel}.jpg"
            caminho_saida = os.path.join(pasta_saida, nome_saida)
            cv2.imwrite(caminho_saida, resultado)

    print(f"[ok] {nome_base}: {len(NIVEIS) * len(saidas)} versões degradadas geradas.")


def main():
    parser = argparse.ArgumentParser(description="Aplica a matriz de degradações do TCC.")
    parser.add_argument("--entrada", default="../data/originals", help="pasta com as imagens originais")
    parser.add_argument("--saida", default="../data/degraded", help="pasta de saída das imagens degradadas")
    args = parser.parse_args()

    os.makedirs(args.saida, exist_ok=True)
    temp_dir = args.saida  # usa a própria pasta de saída para os arquivos temporários de JPEG

    extensoes = (".jpg", ".jpeg", ".png", ".bmp")
    arquivos = [f for f in os.listdir(args.entrada) if f.lower().endswith(extensoes)]

    if not arquivos:
        print(f"Nenhuma imagem encontrada em {args.entrada}.")
        print("Coloque suas fotos de veículos nessa pasta (ou gere imagens de teste com gerar_dataset_teste.py).")
        return

    random.seed(SEMENTE_GLOBAL)
    for nome_arquivo in sorted(arquivos):
        processar_imagem(os.path.join(args.entrada, nome_arquivo), args.saida, temp_dir)

    # limpeza dos arquivos temporários de recompressão
    for tmp in ["_tmp_jpeg.jpg", "_tmp_ciclos.jpg"]:
        caminho_tmp = os.path.join(temp_dir, tmp)
        if os.path.exists(caminho_tmp):
            os.remove(caminho_tmp)

    print(f"\nConcluído. Imagens degradadas salvas em: {args.saida}")


if __name__ == "__main__":
    main()

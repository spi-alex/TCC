"""
recortar_veiculo.py

Recorta a região do veículo em cada imagem, antes da extração do hash.

-------------------------------------------------------------------------
QUAL PROBLEMA ISTO RESOLVE
-------------------------------------------------------------------------
É a primeira linha do Quadro 5 do TCC (ameaças à validade):

    Ameaça   : "A assinatura pode capturar o fundo da cena em vez do veículo"
    Mitigação: "Recorte da região do veículo antes da extração, com
                subconjunto de controle processado sem recorte para
                mensurar a contribuição do fundo"

O risco é concreto e não é hipotético. O aHash reduz a imagem a 8x8
pixels e compara cada um com a média; se o veículo ocupa um terço do
quadro — que é o caso típico nas fotos do banco público —, dois terços
desses 64 bits descrevem asfalto, céu e vegetação. Dois carros
fotografados na mesma rua ficariam parecidos por causa da rua. Um
resultado assim não mede identificação veicular: mede identificação de
cenário.

-------------------------------------------------------------------------
COMO USAR — E POR QUE SÃO DUAS PASTAS, NÃO UMA
-------------------------------------------------------------------------
Este script NÃO sobrescreve as imagens originais. Ele escreve em outra
pasta, de propósito, porque a metodologia pede a comparação entre os dois
tratamentos, e não apenas o resultado recortado:

    # 1. pipeline SEM recorte (subconjunto de controle)
    python degradar.py            --entrada ../data/originals     --saida ../data/degraded
    python extrair_e_comparar.py  --originais ../data/originals   --degradadas ../data/degraded \
                                  --saida ../outputs/distancias_sem_recorte.csv

    # 2. pipeline COM recorte
    python recortar_veiculo.py    --entrada ../data/originals     --saida ../data/originals_recortadas
    python degradar.py            --entrada ../data/originals_recortadas --saida ../data/degraded_recortadas
    python extrair_e_comparar.py  --originais ../data/originals_recortadas \
                                  --degradadas ../data/degraded_recortadas \
                                  --saida ../outputs/distancias_com_recorte.csv

    # 3. analisar os dois e comparar a AUC
    python analisar.py --entrada ../outputs/distancias_sem_recorte.csv --saida ../outputs/sem_recorte
    python analisar.py --entrada ../outputs/distancias_com_recorte.csv --saida ../outputs/com_recorte

A DIFERENÇA ENTRE AS DUAS AUC É O RESULTADO. Ela quantifica quanto o
fundo estava contribuindo para a assinatura. Se a AUC subir com o
recorte, o fundo estava atrapalhando; se cair, o recorte está cortando
informação útil do veículo (ou errando a região); se não mudar, o fundo
era irrelevante naquele banco. Qualquer um dos três é resultado
publicável, e é uma frase inteira da sua seção de discussão.

Ordem: recortar ANTES de degradar, nunca depois. Degradar e depois
recortar mudaria o significado de metade da matriz experimental — o
recorte de bordas do eixo C, por exemplo, deixaria de ser degradação e
viraria só um segundo recorte.

-------------------------------------------------------------------------
LIMITE DO MÉTODO, PARA DECLARAR NO TEXTO
-------------------------------------------------------------------------
A região é ESTIMADA por GrabCut (ver visao_veiculo.py), não anotada à
mão. É uma aproximação não supervisionada, coerente com a proposta do
trabalho de não depender de modelo treinado, mas que erra em fotos com
fundo de cor parecida com a do carro ou com o veículo encostado na borda
do quadro. O relatório em CSV traz a fração da imagem que sobrou em cada
recorte, justamente para você achar os casos suspeitos rápido, em vez de
abrir 150 arquivos.

Revise os extremos antes de rodar o experimento definitivo:
    python recortar_veiculo.py --entrada ../data/originals \
                               --saida ../data/originals_recortadas --revisar

USO:
    python recortar_veiculo.py [--entrada ...] [--saida ...] [--folga 0.03] [--revisar]
"""

import argparse
import csv
import os

import cv2

from visao_veiculo import caixa_do_veiculo, segmentar_veiculo

EXTENSOES = (".jpg", ".jpeg", ".png", ".bmp")

# Abaixo desta fração da área original, o recorte é considerado
# suspeito de ter perdido o veículo; acima da outra, de não ter
# recortado nada. Os dois casos vão para o relatório para revisão.
AREA_MINIMA_SUSPEITA = 0.15
AREA_MAXIMA_SUSPEITA = 0.95


def recortar_arquivo(caminho_entrada, caminho_saida, folga, qualidade=95):
    """
    Recorta uma imagem e devolve um dict com o que aconteceu.

    Devolve None se a imagem não pôde ser aberta (arquivo corrompido,
    formato não suportado pelo OpenCV).
    """
    imagem = cv2.imread(caminho_entrada)
    if imagem is None:
        return None

    altura, largura = imagem.shape[:2]

    mascara = segmentar_veiculo(imagem)
    x1, y1, x2, y2 = caixa_do_veiculo(imagem, folga=folga, mascara=mascara)
    recortada = imagem[y1:y2, x1:x2]

    # Guarda-chuva: se por qualquer motivo o recorte saiu vazio, salva a
    # imagem inteira. Perder uma imagem do banco por causa de uma falha
    # de segmentação seria pior do que manter uma imagem não recortada,
    # desde que o relatório registre o que aconteceu.
    if recortada.size == 0:
        recortada = imagem
        x1, y1, x2, y2 = 0, 0, largura, altura

    cv2.imwrite(caminho_saida, recortada, [cv2.IMWRITE_JPEG_QUALITY, qualidade])

    area_original = largura * altura
    area_recorte = (x2 - x1) * (y2 - y1)
    fracao = area_recorte / area_original if area_original else 1.0

    return {
        "arquivo": os.path.basename(caminho_entrada),
        "resolucao_original": f"{largura}x{altura}",
        "resolucao_recorte": f"{x2 - x1}x{y2 - y1}",
        "caixa_x1": x1, "caixa_y1": y1, "caixa_x2": x2, "caixa_y2": y2,
        "fracao_area_mantida": round(fracao, 3),
        "ocupacao_estimada_veiculo": round(float(mascara.mean() / 255.0), 3),
        "suspeito": (
            "sim" if fracao < AREA_MINIMA_SUSPEITA or fracao > AREA_MAXIMA_SUSPEITA else "nao"
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Recorta a região do veículo antes da extração do hash (seção 7.4 do TCC)."
    )
    parser.add_argument("--entrada", default="../data/originals",
                        help="pasta com as imagens a recortar (padrão: %(default)s)")
    parser.add_argument("--saida", default="../data/originals_recortadas",
                        help="pasta de destino; NÃO sobrescreve a entrada (padrão: %(default)s)")
    parser.add_argument("--folga", type=float, default=0.03,
                        help="folga acrescentada em volta da caixa, em proporção do lado. "
                             "Um pouco de folga preserva o contorno externo do veículo, que é "
                             "a informação que o dHash usa (padrão: %(default)s)")
    parser.add_argument("--relatorio", default="../outputs/recorte_veiculo.csv",
                        help="CSV com a caixa e a área mantida de cada imagem (padrão: %(default)s)")
    parser.add_argument("--revisar", action="store_true",
                        help="ao final, lista os recortes suspeitos para conferência manual")
    args = parser.parse_args()

    if os.path.abspath(args.entrada) == os.path.abspath(args.saida):
        raise SystemExit(
            "Entrada e saída são a mesma pasta.\n"
            "Este script recusa sobrescrever os originais: a metodologia (seção 7.4)\n"
            "exige comparar o resultado COM e SEM recorte, e sem os originais\n"
            "intactos essa comparação deixa de ser possível."
        )

    if not os.path.isdir(args.entrada):
        raise SystemExit(f"Pasta de entrada não encontrada: {args.entrada}")

    arquivos = sorted(f for f in os.listdir(args.entrada) if f.lower().endswith(EXTENSOES))
    if not arquivos:
        raise SystemExit(
            f"Nenhuma imagem em {args.entrada}.\n"
            "Rode baixar_dataset.py antes, ou coloque suas fotos próprias nessa pasta."
        )

    os.makedirs(args.saida, exist_ok=True)

    print(f"Recortando {len(arquivos)} imagens")
    print(f"  de : {args.entrada}")
    print(f"  em : {args.saida}\n")

    relatorio = []
    falhas = []

    for indice, nome in enumerate(arquivos, start=1):
        # Mantém o mesmo nome de arquivo. É obrigatório: o nome é o
        # identificador do veículo em todo o resto da pipeline.
        resultado = recortar_arquivo(
            os.path.join(args.entrada, nome),
            os.path.join(args.saida, nome),
            args.folga,
        )

        if resultado is None:
            falhas.append(nome)
            print(f"[{indice:3d}/{len(arquivos)}] {nome}  [erro] não foi possível abrir")
            continue

        relatorio.append(resultado)
        marca = " <-- SUSPEITO" if resultado["suspeito"] == "sim" else ""
        print(
            f"[{indice:3d}/{len(arquivos)}] {nome}  "
            f"{resultado['resolucao_original']} -> {resultado['resolucao_recorte']}  "
            f"({resultado['fracao_area_mantida']:.0%} da área){marca}"
        )

    if relatorio:
        os.makedirs(os.path.dirname(os.path.abspath(args.relatorio)), exist_ok=True)
        with open(args.relatorio, "w", newline="", encoding="utf-8") as arquivo:
            escritor = csv.DictWriter(arquivo, fieldnames=list(relatorio[0].keys()))
            escritor.writeheader()
            escritor.writerows(relatorio)

    # --- Resumo ---
    suspeitos = [linha for linha in relatorio if linha["suspeito"] == "sim"]
    media_area = (
        sum(linha["fracao_area_mantida"] for linha in relatorio) / len(relatorio)
        if relatorio else 0
    )

    print(f"\n{'=' * 62}")
    print(f"{len(relatorio)} imagens recortadas em {args.saida}")
    print(f"Relatório por imagem em {args.relatorio}")
    print(f"Área média mantida: {media_area:.0%} da imagem original")
    if falhas:
        print(f"{len(falhas)} arquivos não puderam ser abertos: {', '.join(falhas[:5])}")
    print(f"{len(suspeitos)} recortes marcados como suspeitos para revisão manual")

    if suspeitos and args.revisar:
        print("\nRecortes suspeitos (confira a olho; o GrabCut erra nesses casos):")
        for linha in suspeitos:
            print(
                f"    {linha['arquivo']:20s} manteve {linha['fracao_area_mantida']:.0%} "
                f"— caixa ({linha['caixa_x1']},{linha['caixa_y1']})-"
                f"({linha['caixa_x2']},{linha['caixa_y2']})"
            )
        print(
            "\nPara os que estiverem errados, recorte à mão em qualquer editor e\n"
            "salve por cima, mantendo o mesmo nome de arquivo. Registre no TCC\n"
            "quantas imagens precisaram de correção manual: é a medida honesta\n"
            "da precisão do método automático."
        )
    elif suspeitos:
        print("Rode de novo com --revisar para listá-los.")

    print(f"\n{'=' * 62}")
    print("Próximo passo — degrade a partir da pasta recortada, não da original:")
    print(f"    python degradar.py --entrada {args.saida} --saida ../data/degraded_recortadas")
    print(
        "\nE lembre de rodar a pipeline também SEM recorte: a comparação entre as\n"
        "duas AUC é que responde quanto o fundo contribuía para a assinatura\n"
        "(Quadro 5 do TCC, primeira linha)."
    )


if __name__ == "__main__":
    main()

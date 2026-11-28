"""
analisar.py

Lê outputs/distancias.csv (gerado por extrair_e_comparar.py) e produz:

  1. Estatística descritiva da distância por algoritmo e por eixo/fator/nível
     (seção 7.7 do TCC).
  2. Uma varredura de limiares para cada algoritmo, calculando taxa de
     verdadeiros positivos (TVP) e taxa de falsos positivos (TFP) a cada
     limiar, a partir da qual se obtém a curva de desempenho e a área sob
     a curva (AUC) — método independente de escala, conforme seção 7.5/7.6.
  3. Gráficos (distância média por nível de degradação, distribuições de
     pares positivos vs. negativos, curva de desempenho) salvos em
     outputs/graficos/.

IMPORTANTE — sobre a divisão calibração/teste (seção 7.7 do TCC):
  Este script, na forma como está, analisa TODOS os dados de uma vez, o
  que é apropriado para uma primeira exploração com poucas imagens. Antes
  de reportar resultados finais no TCC, separe seus veículos em duas
  listas (calibração e teste) e rode este script duas vezes, uma para
  cada partição, conforme descrito no guia de expansão.

USO:
    python3 analisar.py --entrada ../outputs/distancias.csv --saida ../outputs
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def carregar_dados(caminho_csv):
    df = pd.read_csv(caminho_csv)
    return df


def estatistica_descritiva(df, saida_dir):
    positivos = df[df["tipo_par"] == "positivo_degradacao"]

    print("\n=== Distância média (normalizada) por algoritmo e nível ===")
    resumo = positivos.groupby(["algoritmo", "nivel"])["distancia_normalizada"].agg(
        ["mean", "std", "count"]
    ).round(4)
    print(resumo)

    resumo_csv = os.path.join(saida_dir, "resumo_descritivo.csv")
    resumo.to_csv(resumo_csv)
    print(f"\nResumo descritivo salvo em {resumo_csv}")

    print("\n=== Distância média por algoritmo e EIXO de degradação ===")
    resumo_eixo = positivos.groupby(["algoritmo", "eixo"])["distancia_normalizada"].agg(
        ["mean", "std", "count"]
    ).round(4)
    print(resumo_eixo)

    return resumo, resumo_eixo


def custo_computacional(df, saida_dir):
    positivos = df[df["tipo_par"] == "positivo_degradacao"].copy()
    positivos["tempo_extracao_ms"] = pd.to_numeric(positivos["tempo_extracao_ms"], errors="coerce")

    print("\n=== Custo computacional médio de extração, por algoritmo (ms) ===")
    custo = positivos.groupby("algoritmo")["tempo_extracao_ms"].agg(["mean", "std"]).round(4)
    print(custo)

    custo_csv = os.path.join(saida_dir, "custo_computacional.csv")
    custo.to_csv(custo_csv)
    return custo


def curva_de_desempenho(distancias_positivas, distancias_negativas, limiares):
    """
    Constrói a curva TVP x TFP para um conjunto de pares.

    Em cada limiar:
        TVP = proporção de pares POSITIVOS com distância <= limiar
              (pares do mesmo veículo corretamente aceitos)
        TFP = proporção de pares NEGATIVOS com distância <= limiar
              (pares de veículos distintos incorretamente aceitos)

    Foi extraída para função própria porque a mesma curva é calculada
    várias vezes com conjuntos diferentes de pares negativos — é assim
    que se mede o efeito dos pares difíceis sobre o limiar.
    """
    tvps = np.array([np.mean(distancias_positivas <= lim) for lim in limiares])
    tfps = np.array([np.mean(distancias_negativas <= lim) for lim in limiares])

    # AUC por regra do trapézio, ordenando por TFP crescente
    # (np.trapezoid substitui np.trapz, removido em versões recentes do numpy)
    ordem = np.argsort(tfps)
    integrador = getattr(np, "trapezoid", None) or np.trapz
    auc = integrador(tvps[ordem], tfps[ordem])

    # Limiar de erro igual: onde TFP e (1-TVP) mais se aproximam
    indice_eer = int(np.argmin(np.abs(tfps - (1 - tvps))))

    return {
        "limiares": limiares, "tvp": tvps, "tfp": tfps,
        "auc": float(auc),
        "limiar_eer": float(limiares[indice_eer]),
        "tvp_no_eer": float(tvps[indice_eer]),
        "tfp_no_eer": float(tfps[indice_eer]),
        "n_positivos": int(len(distancias_positivas)),
        "n_negativos": int(len(distancias_negativas)),
    }


def varredura_de_limiares(df, saida_dir, n_pontos=50):
    """
    Curva de desempenho, AUC e limiar de erro igual, por algoritmo,
    usando TODOS os pares negativos disponíveis (seção 7.5 do TCC).
    """
    resultados = {}
    limiares = np.linspace(0, 1, n_pontos)

    for algoritmo in df["algoritmo"].unique():
        sub = df[df["algoritmo"] == algoritmo]
        pos = sub[sub["tipo_par"] == "positivo_degradacao"]["distancia_normalizada"].values
        neg = sub[sub["tipo_par"] == "negativo"]["distancia_normalizada"].values

        if len(pos) == 0 or len(neg) == 0:
            print(f"[aviso] '{algoritmo}' não tem pares suficientes (pos={len(pos)}, neg={len(neg)}); pulando curva.")
            continue

        resultado = curva_de_desempenho(pos, neg, limiares)
        resultados[algoritmo] = resultado

        print(f"\n{algoritmo}: AUC = {resultado['auc']:.4f} | "
              f"limiar de erro igual ~= {resultado['limiar_eer']:.3f} "
              f"(TVP={resultado['tvp_no_eer']:.3f}, TFP={resultado['tfp_no_eer']:.3f})")

    return resultados


# Grupos de pares negativos usados na análise de dificuldade. A ordem é
# do mais fácil para o mais difícil, porque é nessa ordem que os números
# devem ser lidos: a AUC tende a cair da esquerda para a direita, e o
# tamanho dessa queda é o resultado.
GRUPOS_DE_NEGATIVOS = [
    ("apenas_faceis", ["facil"],
     "modelos diferentes — o caso otimista"),
    ("todos", ["facil", "dificil_modelo", "dificil_modelo_e_cor"],
     "todos os pares negativos do banco"),
    ("apenas_dificeis", ["dificil_modelo", "dificil_modelo_e_cor"],
     "mesmo modelo — o caso realista"),
    ("mesmo_modelo_e_cor", ["dificil_modelo_e_cor"],
     "mesmo modelo E mesma cor — o pior caso"),
]


def efeito_dos_pares_dificeis(df, saida_dir, n_pontos=50):
    """
    Mede quanto o limiar e a AUC mudam conforme a dificuldade dos pares
    negativos considerados.

    POR QUE ESTA ANÁLISE EXISTE, e por que ela é resultado e não detalhe:

    O Quadro 5 do TCC lista como ameaça à validade o "limiar otimista por
    ausência de pares negativos difíceis", e declara como mitigação a
    inclusão deliberada de veículos de mesmo modelo e cor no banco.
    Incluir os pares, porém, só mitiga a ameaça se o efeito deles for
    MEDIDO. Caso contrário, eles ficam diluídos na média junto com os
    pares fáceis, que são a maioria esmagadora — em um banco de 25
    modelos com 4 veículos cada, 96% dos pares são fáceis.

    Esta função roda a mesma varredura de limiar quatro vezes, trocando
    apenas quais pares negativos entram, e reporta a diferença. O
    resultado é diretamente citável: "a AUC do pHash cai de X, quando
    considerados apenas pares de modelos distintos, para Y quando
    restrita a veículos de mesmo modelo e cor" — que é uma afirmação
    muito mais informativa do que um número único de AUC.

    Requer a coluna subtipo_negativo, preenchida pelo extrair_e_comparar.py
    a partir da ficha de documentação. Sem ela, a função avisa e retorna.
    """
    if "subtipo_negativo" not in df.columns:
        print(
            "\n[pulado] A análise por dificuldade de par negativo precisa da coluna\n"
            "  'subtipo_negativo'. Regere o CSV com o extrair_e_comparar.py atual,\n"
            "  passando --documentacao com a ficha do banco."
        )
        return {}

    negativos = df[df["tipo_par"] == "negativo"]
    subtipos_presentes = set(negativos["subtipo_negativo"].dropna().unique())

    if not (subtipos_presentes & {"dificil_modelo", "dificil_modelo_e_cor"}):
        print(
            "\n[pulado] Não há pares negativos difíceis neste banco, então não há\n"
            "  efeito a medir. Todo limiar obtido aqui é otimista. Inclua veículos\n"
            "  de mesmo modelo e cor no banco (seção 7.3 do TCC)."
        )
        return {}

    limiares = np.linspace(0, 1, n_pontos)
    resultados = {}
    linhas_csv = []

    print("\n=== Efeito dos pares negativos difíceis sobre o limiar (Quadro 5) ===")

    for algoritmo in sorted(df["algoritmo"].unique()):
        sub = df[df["algoritmo"] == algoritmo]
        pos = sub[sub["tipo_par"] == "positivo_degradacao"]["distancia_normalizada"].values
        if len(pos) == 0:
            continue

        print(f"\n  {algoritmo}")
        resultados[algoritmo] = {}

        for nome_grupo, subtipos, descricao in GRUPOS_DE_NEGATIVOS:
            neg = sub[
                (sub["tipo_par"] == "negativo")
                & (sub["subtipo_negativo"].isin(subtipos))
            ]["distancia_normalizada"].values

            if len(neg) < 5:
                # Menos de 5 pares não sustenta nem uma taxa aproximada.
                # Melhor dizer que faltam dados do que reportar um número
                # que parece resultado e não é.
                print(f"    {nome_grupo:20s} pares insuficientes ({len(neg)}) — não calculado")
                continue

            resultado = curva_de_desempenho(pos, neg, limiares)
            resultados[algoritmo][nome_grupo] = resultado

            print(
                f"    {nome_grupo:20s} AUC={resultado['auc']:.4f}  "
                f"limiar_EER={resultado['limiar_eer']:.3f}  "
                f"(n_neg={resultado['n_negativos']:5d})  {descricao}"
            )

            linhas_csv.append({
                "algoritmo": algoritmo,
                "grupo_negativos": nome_grupo,
                "descricao": descricao,
                "n_pares_positivos": resultado["n_positivos"],
                "n_pares_negativos": resultado["n_negativos"],
                "auc": round(resultado["auc"], 4),
                "limiar_eer": round(resultado["limiar_eer"], 4),
                "tvp_no_eer": round(resultado["tvp_no_eer"], 4),
                "tfp_no_eer": round(resultado["tfp_no_eer"], 4),
            })

        # Diferença entre o caso otimista e o pior caso, que é a frase
        # que vai para a discussão.
        facil = resultados[algoritmo].get("apenas_faceis")
        pior = (resultados[algoritmo].get("mesmo_modelo_e_cor")
                or resultados[algoritmo].get("apenas_dificeis"))
        if facil and pior:
            queda = facil["auc"] - pior["auc"]
            # Positivo = a AUC caiu quando os pares ficaram difíceis, que
            # é o esperado. Negativo significa que os pares "difíceis"
            # saíram mais fáceis de separar do que os "fáceis": ou o
            # banco tem poucos pares difíceis para sustentar a estimativa,
            # ou a coluna cor_predominante da ficha está errada.
            sentido = "caiu" if queda > 0 else "subiu"
            print(
                f"    -> do caso otimista para o pior caso, a AUC {sentido} "
                f"{abs(queda):.4f} ({facil['auc']:.4f} -> {pior['auc']:.4f})"
            )

    if linhas_csv:
        caminho = os.path.join(saida_dir, "efeito_pares_dificeis.csv")
        pd.DataFrame(linhas_csv).to_csv(caminho, index=False)
        print(f"\n  Tabela salva em {caminho}")
        print(
            "  Leia assim: se a AUC cai muito de 'apenas_faceis' para\n"
            "  'mesmo_modelo_e_cor', o algoritmo separa cenas, não veículos —\n"
            "  ele distingue um carro de outro porque os modelos são diferentes,\n"
            "  não porque reconhece o veículo específico."
        )

    return resultados


def gerar_graficos(df, resultados_limiar, saida_dir):
    graf_dir = os.path.join(saida_dir, "graficos")
    os.makedirs(graf_dir, exist_ok=True)

    positivos = df[df["tipo_par"] == "positivo_degradacao"]

    # Gráfico 1: distância média por nível de degradação, uma linha por algoritmo
    plt.figure(figsize=(7, 5))
    ordem_niveis = ["leve", "moderado", "severo"]
    for algoritmo in sorted(positivos["algoritmo"].unique()):
        sub = positivos[positivos["algoritmo"] == algoritmo]
        medias = sub.groupby("nivel")["distancia_normalizada"].mean().reindex(ordem_niveis)
        plt.plot(ordem_niveis, medias.values, marker="o", label=algoritmo)
    plt.xlabel("Nível de degradação")
    plt.ylabel("Distância de Hamming normalizada (média)")
    plt.title("Distância média por nível de degradação")
    plt.legend()
    plt.tight_layout()
    caminho1 = os.path.join(graf_dir, "distancia_por_nivel.png")
    plt.savefig(caminho1, dpi=150)
    plt.close()

    # Gráfico 2: distribuições sobrepostas (positivos x negativos), por algoritmo
    for algoritmo in sorted(df["algoritmo"].unique()):
        sub = df[df["algoritmo"] == algoritmo]
        pos = sub[sub["tipo_par"] == "positivo_degradacao"]["distancia_normalizada"]
        neg = sub[sub["tipo_par"] == "negativo"]["distancia_normalizada"]
        if len(pos) == 0 or len(neg) == 0:
            continue
        plt.figure(figsize=(7, 5))
        plt.hist(pos, bins=20, alpha=0.6, label="Pares positivos (degradação)", density=True)
        plt.hist(neg, bins=20, alpha=0.6, label="Pares negativos (veículos distintos)", density=True)
        plt.xlabel("Distância de Hamming normalizada")
        plt.ylabel("Densidade")
        plt.title(f"Distribuição de distâncias — {algoritmo}")
        plt.legend()
        plt.tight_layout()
        caminho2 = os.path.join(graf_dir, f"distribuicao_{algoritmo}.png")
        plt.savefig(caminho2, dpi=150)
        plt.close()

    # Gráfico 3: curva de desempenho (TVP x TFP) para todos os algoritmos
    if resultados_limiar:
        plt.figure(figsize=(6, 6))
        for algoritmo, r in resultados_limiar.items():
            plt.plot(r["tfp"], r["tvp"], label=f"{algoritmo} (AUC={r['auc']:.3f})")
        plt.plot([0, 1], [0, 1], "--", color="gray", label="Aleatório")
        plt.xlabel("Taxa de falsos positivos")
        plt.ylabel("Taxa de verdadeiros positivos")
        plt.title("Curva de desempenho por algoritmo")
        plt.legend()
        plt.tight_layout()
        caminho3 = os.path.join(graf_dir, "curva_desempenho.png")
        plt.savefig(caminho3, dpi=150)
        plt.close()

    print(f"\nGráficos salvos em {graf_dir}/")


def graficos_pares_dificeis(df, resultados_dificuldade, saida_dir):
    """
    Dois gráficos que tornam visível o efeito medido em
    efeito_dos_pares_dificeis().

    O primeiro sobrepõe, por algoritmo, as distribuições de distância dos
    pares positivos, dos negativos fáceis e dos negativos difíceis. É a
    figura que mostra, sem precisar de número, onde as distribuições se
    encostam: é ali que o limiar tem de ser escolhido, e é ali que os
    erros acontecem.

    O segundo põe na mesma figura as curvas de desempenho obtidas com
    cada grupo de pares negativos. A distância vertical entre as curvas
    é a queda de desempenho causada pela dificuldade dos pares.
    """
    if not resultados_dificuldade:
        return

    graf_dir = os.path.join(saida_dir, "graficos")
    os.makedirs(graf_dir, exist_ok=True)

    negativos = df[df["tipo_par"] == "negativo"]

    for algoritmo in sorted(resultados_dificuldade.keys()):
        sub = df[df["algoritmo"] == algoritmo]
        sub_neg = negativos[negativos["algoritmo"] == algoritmo]

        pos = sub[sub["tipo_par"] == "positivo_degradacao"]["distancia_normalizada"]
        faceis = sub_neg[sub_neg["subtipo_negativo"] == "facil"]["distancia_normalizada"]
        dificeis = sub_neg[
            sub_neg["subtipo_negativo"].isin(["dificil_modelo", "dificil_modelo_e_cor"])
        ]["distancia_normalizada"]

        if len(pos) == 0 or len(dificeis) == 0:
            continue

        plt.figure(figsize=(7.5, 5))
        plt.hist(pos, bins=25, alpha=0.55, density=True,
                 label=f"Positivos — degradação (n={len(pos)})")
        if len(faceis) > 0:
            plt.hist(faceis, bins=25, alpha=0.55, density=True,
                     label=f"Negativos fáceis — outro modelo (n={len(faceis)})")
        plt.hist(dificeis, bins=25, alpha=0.55, density=True,
                 label=f"Negativos difíceis — mesmo modelo (n={len(dificeis)})")
        plt.xlabel("Distância de Hamming normalizada")
        plt.ylabel("Densidade")
        plt.title(f"Positivos x negativos fáceis x negativos difíceis — {algoritmo}")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(graf_dir, f"dificuldade_distribuicao_{algoritmo}.png"), dpi=150)
        plt.close()

        # Curvas de desempenho por grupo de pares negativos
        plt.figure(figsize=(6, 6))
        for nome_grupo, _, descricao in GRUPOS_DE_NEGATIVOS:
            resultado = resultados_dificuldade[algoritmo].get(nome_grupo)
            if not resultado:
                continue
            plt.plot(resultado["tfp"], resultado["tvp"],
                     label=f"{nome_grupo} (AUC={resultado['auc']:.3f})")
        plt.plot([0, 1], [0, 1], "--", color="gray", label="Aleatório")
        plt.xlabel("Taxa de falsos positivos")
        plt.ylabel("Taxa de verdadeiros positivos")
        plt.title(f"Desempenho por dificuldade do par negativo — {algoritmo}")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(graf_dir, f"dificuldade_curva_{algoritmo}.png"), dpi=150)
        plt.close()

    print(f"Gráficos de dificuldade de par negativo salvos em {graf_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Analisa as distâncias calculadas.")
    parser.add_argument("--entrada", default="../outputs/distancias.csv")
    parser.add_argument("--saida", default="../outputs")
    args = parser.parse_args()

    if not os.path.exists(args.entrada):
        print(f"Arquivo não encontrado: {args.entrada}")
        print("Rode extrair_e_comparar.py antes deste script.")
        return

    df = carregar_dados(args.entrada)
    os.makedirs(args.saida, exist_ok=True)

    estatistica_descritiva(df, args.saida)
    custo_computacional(df, args.saida)
    resultados_limiar = varredura_de_limiares(df, args.saida)
    resultados_dificuldade = efeito_dos_pares_dificeis(df, args.saida)
    gerar_graficos(df, resultados_limiar, args.saida)
    graficos_pares_dificeis(df, resultados_dificuldade, args.saida)

    print("\nAnálise concluída. Veja a pasta outputs/ para os CSVs e gráficos.")
    print("Lembrete: para o TCC final, rode esta análise separadamente sobre a")
    print("partição de CALIBRAÇÃO (para definir o limiar) e sobre a partição de")
    print("TESTE (para reportar o desempenho), nunca sobre os mesmos dados.")


if __name__ == "__main__":
    main()

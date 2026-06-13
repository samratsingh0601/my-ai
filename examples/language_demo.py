#!/usr/bin/env python3
"""Live demo: language identification learned in one pass, no GPU, ~4 KB model.

Run:  python3 examples/language_demo.py
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.classifier import TextClassifier

TRAIN = {
    "english": [
        "the weather is beautiful today and the sun is shining",
        "i would like a cup of coffee with milk please",
        "she walked to the market to buy fresh vegetables",
        "the children are playing football in the park",
        "this book tells the story of a great adventure",
        "we should leave early to avoid the morning traffic",
        "my favorite season is autumn when the leaves change color",
        "he works as an engineer at a software company",
        "the train arrives at the station every thirty minutes",
        "can you help me find the nearest hospital",
        "they celebrated the victory with their friends and family",
        "learning a new language takes patience and practice",
    ],
    "spanish": [
        "el clima es hermoso hoy y el sol brilla",
        "me gustaria una taza de cafe con leche por favor",
        "ella camino al mercado para comprar verduras frescas",
        "los ninos estan jugando al futbol en el parque",
        "este libro cuenta la historia de una gran aventura",
        "debemos salir temprano para evitar el trafico de la manana",
        "mi estacion favorita es el otono cuando las hojas cambian de color",
        "el trabaja como ingeniero en una empresa de software",
        "el tren llega a la estacion cada treinta minutos",
        "puedes ayudarme a encontrar el hospital mas cercano",
        "celebraron la victoria con sus amigos y familia",
        "aprender un nuevo idioma requiere paciencia y practica",
    ],
    "french": [
        "le temps est magnifique aujourd'hui et le soleil brille",
        "je voudrais une tasse de cafe avec du lait s'il vous plait",
        "elle a marche au marche pour acheter des legumes frais",
        "les enfants jouent au football dans le parc",
        "ce livre raconte l'histoire d'une grande aventure",
        "nous devrions partir tot pour eviter la circulation du matin",
        "ma saison preferee est l'automne quand les feuilles changent de couleur",
        "il travaille comme ingenieur dans une entreprise de logiciels",
        "le train arrive a la gare toutes les trente minutes",
        "pouvez vous m'aider a trouver l'hopital le plus proche",
        "ils ont celebre la victoire avec leurs amis et leur famille",
        "apprendre une nouvelle langue demande de la patience et de la pratique",
    ],
    "german": [
        "das wetter ist heute wunderschon und die sonne scheint",
        "ich hatte gerne eine tasse kaffee mit milch bitte",
        "sie ging zum markt um frisches gemuse zu kaufen",
        "die kinder spielen fussball im park",
        "dieses buch erzahlt die geschichte eines grossen abenteuers",
        "wir sollten fruh losfahren um den morgendlichen verkehr zu vermeiden",
        "meine lieblingsjahreszeit ist der herbst wenn sich die blatter farben",
        "er arbeitet als ingenieur bei einer softwarefirma",
        "der zug kommt alle dreissig minuten am bahnhof an",
        "kannst du mir helfen das nachste krankenhaus zu finden",
        "sie feierten den sieg mit ihren freunden und ihrer familie",
        "eine neue sprache zu lernen erfordert geduld und ubung",
    ],
}

TEST = [
    ("the quick brown fox jumps over the lazy dog", "english"),
    ("please tell me where the library is located", "english"),
    ("good morning everyone the meeting starts soon", "english"),
    ("la vida es bella y el mundo es grande", "spanish"),
    ("quiero viajar a muchos paises del mundo", "spanish"),
    ("buenos dias a todos la reunion comienza pronto", "spanish"),
    ("la vie est belle et le monde est grand", "french"),
    ("je veux voyager dans de nombreux pays du monde", "french"),
    ("bonjour tout le monde la reunion commence bientot", "french"),
    ("das leben ist schon und die welt ist gross", "german"),
    ("ich mochte in viele lander der welt reisen", "german"),
    ("guten morgen alle die besprechung beginnt bald", "german"),
]


def main() -> None:
    texts, labels = [], []
    for lang, sentences in TRAIN.items():
        texts.extend(sentences)
        labels.extend([lang] * len(sentences))

    clf = TextClassifier()
    print(f"Training on {len(texts)} sentences across {len(TRAIN)} languages...")
    t0 = time.perf_counter()
    corrections = clf.fit(texts, labels)
    train_ms = (time.perf_counter() - t0) * 1000
    print(f"Done in {train_ms:.0f} ms ({corrections} mistake-driven corrections, "
          f"model size {clf.model_size_bytes()} bytes)\n")

    hits = 0
    for sentence, expected in TEST:
        t0 = time.perf_counter()
        got = clf.predict(sentence)
        us = (time.perf_counter() - t0) * 1e6
        ok = got == expected
        hits += ok
        print(f"  {'OK ' if ok else 'MISS'} [{got:>7}] ({us:5.0f} us)  {sentence}")

    print(f"\nAccuracy on unseen sentences: {hits}/{len(TEST)} "
          f"({100 * hits / len(TEST):.0f}%)")
    sys.exit(0 if hits >= len(TEST) * 3 // 4 else 1)


if __name__ == "__main__":
    main()

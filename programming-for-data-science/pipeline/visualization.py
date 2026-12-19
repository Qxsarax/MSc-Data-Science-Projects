import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from config import CARTELLA_PROCESSED, CARTELLA_GRAFICI
from database import carica_tabella


def grafico_distribuzione_uci():
    """Rappresenta la distribuzione delle osservazioni
    del dataset UCI in base alla presenza o assenza
    di malattia cardiaca. Salva il grafico in formato PNG."""

    percorso = os.path.join(CARTELLA_PROCESSED, "heart_disease_clean.csv")
    dati = pd.read_csv(percorso)

    # conta le osservazioni per classe e le ordina (0 e 1)
    distribuzione = dati["heart_disease"].value_counts()
    distribuzione = distribuzione.sort_index()

    # crea un grafico a barre per confrontare le due classi
    plt.bar(["Assenza", "Presenza"],
        distribuzione.values,
        color=["steelblue", "salmon"])

    plt.title("Distribuzione della malattia cardiaca")
    plt.xlabel("Malattia cardiaca")
    plt.ylabel("Numero di osservazioni")
    plt.savefig(os.path.join(CARTELLA_GRAFICI, "distribuzione_uci.png"), dpi=300, bbox_inches="tight")
    plt.close()


def grafico_sesso_uci():
    """Rappresenta la percentuale di osservazioni con
    malattia cardiaca per sesso nel dataset UCI.
    Salva il grafico a barre in formato PNG."""

    percorso = os.path.join(CARTELLA_PROCESSED, "heart_disease_clean.csv")
    dati = pd.read_csv(percorso)

    # calcola la percentuale di target positivi per sesso
    percentuali = (dati.groupby("sex")["heart_disease"].mean() * 100)

    # confronta le percentuali tra femmine e maschi
    plt.bar(["Femmine", "Maschi"], percentuali.values, color=["steelblue", "salmon"])


    plt.title("Malattia cardiaca per sesso")
    plt.xlabel("Sesso")
    plt.ylabel("Osservazioni con target positivo (%)")
    plt.ylim(0, 100)
    plt.savefig(os.path.join(CARTELLA_GRAFICI, "sesso_uci.png"), dpi=300, bbox_inches="tight")
    plt.close()


def grafico_dolore_uci():
    """Rappresenta la percentuale di osservazioni con
    malattia cardiaca per tipologia di dolore toracico.
    Salva il grafico a barre in formato PNG."""

    percorso = os.path.join(CARTELLA_PROCESSED, "heart_disease_clean.csv")
    dati = pd.read_csv(percorso)

    # calcola la percentuale di target positivi per tipo di dolore
    percentuali = (dati.groupby("cp")["heart_disease"].mean() * 100)

    # confronta le quattro categorie di dolore toracico
    plt.bar(["Tipo 1", "Tipo 2", "Tipo 3", "Tipo 4"], percentuali.values, color="steelblue")

    plt.title("Malattia cardiaca per tipo di dolore toracico")
    plt.xlabel("Categoria di dolore toracico")
    plt.ylabel("Osservazioni con target positivo (%)")
    plt.ylim(0, 100)
    plt.savefig(os.path.join(CARTELLA_GRAFICI, "dolore_uci.png"), dpi=300, bbox_inches="tight")
    plt.close()


def grafico_eta_uci():
    """Confronta la distribuzione dell'età tra le
    osservazioni con e senza malattia cardiaca,
    utilizzando un boxplot Seaborn.
    Salva il grafico in formato PNG."""

    percorso = os.path.join(CARTELLA_PROCESSED, "heart_disease_clean.csv")
    dati = pd.read_csv(percorso)

    # Crea un boxplot dell'età per ciascuna classe del target
    sns.boxplot(x="heart_disease", y="age", data=dati)

    plt.title("Distribuzione dell'età per classe")
    plt.xlabel("Malattia cardiaca (0 = Assenza, 1 = Presenza)")
    plt.ylabel("Età (anni)")
    plt.savefig(os.path.join(CARTELLA_GRAFICI, "eta_uci.png"), dpi=300, bbox_inches="tight")
    plt.close()


def grafico_who(codice_paese="ITA"):
    """Rappresenta l'andamento temporale della probabilità
    di mortalità prematura WHO per il paese selezionato, 
    considerando entrambi i sessi.
    Salva il grafico in formato PNG. """

    dati = carica_tabella("who")

    # seleziona il paese richiesto e i dati relativi a entrambi i sessi
    paese = dati[(dati["codice_area"] == codice_paese) & (dati["dimensione_1"] == "SEX_BTSX")]

    # interrompe la funzione se non sono disponibili osservazioni
    if len(paese) == 0:
        print("Nessun dato WHO per:", codice_paese)
        return

    # ordina le osservazioni cronologicamente
    paese = paese.sort_values("anno")

    # rappresenta l'andamento dell'indicatore nel tempo
    plt.plot(paese["anno"], paese["valore"], color="steelblue",marker="o")

    plt.title("Mortalità prematura WHO - " + codice_paese)
    plt.xlabel("Anno")
    plt.ylabel("Probabilità di mortalità prematura (%)")
    plt.grid(True)
    plt.savefig(os.path.join(CARTELLA_GRAFICI, "who_" + codice_paese + ".png"), dpi=300, bbox_inches="tight")
    plt.close()


def grafico_owid(codice_paese="ITA"):
    """Rappresenta l'andamento temporale del tasso di
    mortalità cardiovascolare standardizzato per età
    per il paese selezionato nel dataset OWID.
    Salva il grafico in formato PNG."""

    # recupera i dati OWID dal database DuckDB
    dati = carica_tabella("owid")

    # seleziona le osservazioni relative al paese richiesto
    paese = dati[dati["codice"] == codice_paese]

    # interrompe la funzione se non sono disponibili osservazioni
    if len(paese) == 0:
        print("Nessun dato OWID per:", codice_paese)
        return

    # ordina le osservazioni cronologicamente
    paese = paese.sort_values("anno")

    # rappresenta l'andamento del tasso di mortalità nel tempo
    plt.plot(paese["anno"], paese["tasso_mortalita_cardiovascolare"], color="steelblue")

    plt.title("Mortalità cardiovascolare - " + codice_paese)
    plt.xlabel("Anno")
    plt.ylabel("Decessi standardizzati per 100.000 abitanti")
    plt.grid(True)
    plt.savefig(os.path.join(CARTELLA_GRAFICI, "owid_" + codice_paese + ".png"),dpi=300, bbox_inches="tight")
    plt.close()

if __name__ == "__main__":
    grafico_distribuzione_uci()
    grafico_sesso_uci()
    grafico_dolore_uci()
    grafico_eta_uci()

    grafico_who("ITA")
    grafico_owid("ITA")

    print("Grafici salvati in:", CARTELLA_GRAFICI)

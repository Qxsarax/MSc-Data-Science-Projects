import os
import pandas as pd
from config import CARTELLA_PROCESSED

# importa la funzione per leggere le tabelle DuckDB
from database import carica_tabella


def analisi_uci():
    """Esegue un'analisi descrittiva del dataset clinico UCI,
    esaminando le principali variabili numeriche, la
    distribuzione del target e la presenza di malattia
    in relazione a sesso, dolore toracico ed età."""

    # carica il dataset pulito
    percorso = os.path.join(CARTELLA_PROCESSED, "heart_disease_clean.csv")
    dati = pd.read_csv(percorso)
    print("\nNumero di osservazioni:", len(dati))

    # seleziona le variabili numeriche di interesse e calcola le principali statistiche descrittive
    variabili = ["age", "trestbps", "chol", "thalach", "oldpeak"]

    statistiche = dati[variabili].describe()
    print("\nStatistiche cliniche:")
    print(statistiche)

    #conta le osservazioni appartenenti alle due classi
    print("\nDistribuzione della malattia:")
    print(dati["heart_disease"].value_counts())

    # calcola la percentuale di osservazioni con target positivo
    percentuale = dati["heart_disease"].mean() * 100
    print("Target positivo nel campione:",
          round(percentuale, 2), "%")

    # raggruppa le osservazioni per sesso, calcolando numerosità, casi positivi e proporzione di positivi
    per_sesso = dati.groupby("sex")["heart_disease"].agg(["count", "sum", "mean"])

    # converte la proporzione di positivi in percentuale
    per_sesso["percentuale"] = per_sesso["mean"] * 100
    print("\nMalattia cardiaca per sesso:")
    print(per_sesso)

    # analizza la presenza di malattia per ciascuna categoria di dolore toracico
    per_dolore = dati.groupby("cp")["heart_disease"].agg(["count", "sum", "mean"])
    per_dolore["percentuale"] = per_dolore["mean"] * 100
    print("\nMalattia cardiaca per dolore toracico:")
    print(per_dolore)

    # confronta l'età media delle osservazioni con target negativo e positivo
    eta_media = dati.groupby("heart_disease")["age"].mean()
    print("\nEtà media per classe:")
    print(eta_media)

    return {
        "statistiche": statistiche,
        "per_sesso": per_sesso,
        "per_dolore": per_dolore,
        "eta_media": eta_media
}


def analisi_who(codice_paese="ITA"):
    """Analizza l'andamento della mortalità prematura WHO
    per il paese selezionato, considerando entrambi i sessi.
    Confronta inoltre i valori maschili e femminili nell'ultimo anno disponibile."""

    # recupera i dati WHO dal database DuckDB
    dati = carica_tabella("who")

    # mostra la copertura temporale del dataset
    print("\nOsservazioni WHO disponibili:", len(dati))
    print("Primo anno:", dati["anno"].min())
    print("Ultimo anno:", dati["anno"].max())

    # seleziona le osservazioni relative al paese richiesto
    paese = dati[dati["codice_area"] == codice_paese]

    # interrompe l'analisi se il paese non è presente
    if len(paese) == 0:
        print("Nessun dato per:", codice_paese)
        return

    # seleziona l'indicatore riferito a entrambi i sessi
    andamento = paese[paese["dimensione_1"] == "SEX_BTSX"]

    # mantiene le colonne di interesse e ordina i dati per anno
    andamento = andamento[["codice_area", "anno", "valore"]].sort_values("anno")
    print("\nAndamento WHO -", codice_paese)
    print(andamento.tail(10))

    # individua l'ultimo anno disponibile per il paese
    ultimo_anno = paese["anno"].max()

    # seleziona i valori distinti per sesso nell'ultimo anno
    confronto_sessi = paese[paese["anno"] == ultimo_anno][["dimensione_1", "valore"]]
    print("\nConfronto tra sessi - Anno:", ultimo_anno)
    print(confronto_sessi)

    # restituisce la serie temporale complessiva del paese
    return andamento


def confronto_who(anno, paesi):
    """Confronta la probabilità di mortalità prematura WHO
    tra i paesi selezionati in un determinato anno,
    considerando l'indicatore relativo a entrambi i sessi."""

    # recupera i dati WHO dal database DuckDB
    dati = carica_tabella("who")

    # filtra le osservazioni per anno, sesso e paesi richiesti
    confronto = dati[(dati["anno"] == anno) & (dati["dimensione_1"] == "SEX_BTSX") & (dati["codice_area"].isin(paesi))]

    # seleziona le colonne di interesse e ordina i paesi in base al valore dell'indicatore, dal maggiore al minore
    confronto = confronto[["codice_area", "anno", "valore"]].sort_values("valore", ascending=False)

    return confronto


def analisi_owid(codice_paese="ITA"):
    """Analizza l'andamento temporale del tasso di mortalità
    cardiovascolare standardizzato per età, relativo
    al paese selezionato nel dataset OWID."""

    # recupera i dati OWID dal database DuckDB
    dati = carica_tabella("owid")

    # mostra il numero di osservazioni e la copertura temporale
    print("\nOsservazioni OWID disponibili:", len(dati))
    print("Primo anno:", dati["anno"].min())
    print("Ultimo anno:", dati["anno"].max())

    # seleziona le osservazioni relative al paese richiesto
    paese = dati[dati["codice"] == codice_paese]

    # interrompe l'analisi se il paese non è presente
    if len(paese) == 0:
        print("Nessun dato per:", codice_paese)
        return

    # seleziona le colonne di interesse e ordina la serie per anno
    andamento = paese[["paese", "codice", "anno", "tasso_mortalita_cardiovascolare"]].sort_values("anno")

    # mostra le ultime dieci osservazioni del paese
    print("\nAndamento OWID -", codice_paese)
    print(andamento.tail(10))

    return andamento


def confronto_owid(anno, paesi):
    """Confronta il tasso di mortalità cardiovascolare
    standardizzato per età tra i paesi selezionati
    in un determinato anno, utilizzando i dati OWID."""

    # recupera i dati OWID dal database DuckDB
    dati = carica_tabella("owid")

    # filtra le osservazioni per anno e paesi selezionati
    confronto = dati[(dati["anno"] == anno) & (dati["codice"].isin(paesi))]

    # seleziona le colonne di interesse e ordina i paesi dal tasso di mortalità più alto a quello più basso
    confronto = confronto[["paese", "anno", "tasso_mortalita_cardiovascolare"]].sort_values("tasso_mortalita_cardiovascolare",ascending=False)

    return confronto


if __name__ == "__main__":
    analisi_uci()
    analisi_who("ITA")
    analisi_owid("ITA")

    print("\nConfronto WHO - Italia e Spagna")
    print(confronto_who(2020, ["ITA", "ESP"]))

    print("\nConfronto OWID - Italia e Spagna")
    print(confronto_owid(2020, ["ITA", "ESP"]))
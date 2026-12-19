import os
import pandas as pd
import json
import duckdb
from config import CARTELLA_RAW, CARTELLA_PROCESSED, PERCORSO_DATABASE

def pulisci_uci():
    """Pulisce il dataset UCI Heart Disease,
    gestisce i valori mancanti e converte il target
    in una variabile binaria per il Machine Learning.
    Salva il dataset elaborato in formato CSV."""

    # definisce i nomi delle 14 colonne del dataset
    colonne = ["age", "sex", "cp", "trestbps", "chol",
        "fbs", "restecg", "thalach", "exang",
        "oldpeak", "slope", "ca", "thal", "num"]

    # carica il dataset, interpretando "?" come valore mancante
    percorso = os.path.join(CARTELLA_RAW, "processed.cleveland.data")
    dati = pd.read_csv(percorso, header=None, names=colonne, na_values="?")

    # memorizza il numero iniziale di osservazioni
    righe_iniziali = len(dati)

    # verifica la presenza di valori mancanti per ciascuna colonna
    print("Valori mancanti UCI:")
    print(dati.isna().sum())

    # elimina le osservazioni che contengono valori mancanti
    dati = dati.dropna()

    # converte il target in due classi: 0 = assenza di malattia; 1 = presenza di malattia
    dati["heart_disease"] = dati["num"].map({0: 0, 1: 1, 2: 1, 3: 1,4: 1})

    # rimuove il target originale, sostituito da quello binario
    dati = dati.drop(columns=["num"])

    # conta le righe identiche senza eliminarle perchè possono rappresentare osservazioni cliniche distinte
    duplicati = len(dati) - len(dati.drop_duplicates())

    # salva il dataset pulito
    percorso = os.path.join(CARTELLA_PROCESSED, "heart_disease_clean.csv")
    dati.to_csv(percorso, index=False)

    print("\nPulizia UCI:")
    print("Osservazioni iniziali:", righe_iniziali)
    print("Osservazioni finali:", len(dati))
    print("Righe eliminate:", righe_iniziali - len(dati))
    print("Righe identiche conservate:", duplicati)


def pulisci_who():
    """Pulisce i dati WHO selezionando le osservazioni nazionali, gestendo i valori
    mancanti ed eliminando gli eventuali duplicati.
    Restituisce il DataFrame pronto per il salvataggio in DuckDB."""

    # carica le osservazioni originali dal file JSON
    percorso = os.path.join(CARTELLA_RAW, "who_ncdmort3070.json")
    with open(percorso, "r", encoding="utf-8") as file:
        osservazioni = json.load(file)

    # converte le osservazioni in un DataFrame Pandas
    dati = pd.DataFrame(osservazioni)

    # memorizza il numero iniziale di osservazioni
    righe_iniziali = len(dati)

    # seleziona le colonne necessarie per l'analisi
    colonne = ["SpatialDimType", "SpatialDim", "TimeDim", "Dim1Type", "Dim1", "Dim2Type", "Dim2",
        "Dim3Type", "Dim3", "NumericValue", "Low", "High"]

    dati = dati[colonne]

    # assegna nomi più leggibili alle colonne del DataFrame
    dati.columns = ["tipo_area", "codice_area", "anno", "tipo_dimensione_1", "dimensione_1",
        "tipo_dimensione_2", "dimensione_2", "tipo_dimensione_3",
        "dimensione_3", "valore", "limite_inferiore", "limite_superiore"]

    # esclude le osservazioni prive di paese, anno o valore
    dati = dati[dati["codice_area"].notna() & dati["anno"].notna() & dati["valore"].notna()]

    # mantiene soltanto i dati nazionali, escludendo le altre aree
    dati = dati[dati["tipo_area"] == "COUNTRY"]

    # rimuove le colonne prive di valori in tutte le osservazioni
    dati = dati.dropna(axis="columns", how="all")

    # elimina le eventuali osservazioni duplicate
    dati = dati.drop_duplicates()

    print("\nPulizia WHO:")
    print("Osservazioni iniziali:", righe_iniziali)
    print("Osservazioni finali:", len(dati))
    print("Righe escluse:", righe_iniziali - len(dati))

    # verifica la distribuzione delle osservazioni per sesso
    print("\nDistribuzione per sesso:")
    print(dati["dimensione_1"].value_counts())

    return dati



def pulisci_owid():
    """Pulisce il dataset OWID,gestendo i valori mancanti ed eliminando i duplicati.
    Restituisce il DataFrame pronto per il salvataggio in DuckDB."""

    # carica il dataset originale in formato CSV
    percorso = os.path.join(CARTELLA_RAW, "owid_cardiovascular.csv")
    dati = pd.read_csv(percorso)

    # memorizza il numero iniziale di osservazioni
    righe_iniziali = len(dati)

    # assegna nomi più leggibili alle colonne del dataset
    dati.columns = ["paese", "codice", "anno", "tasso_mortalita_cardiovascolare"]

    # esclude le osservazioni prive di paese, anno o tasso di mortalità
    dati = dati[dati["paese"].notna() & dati["anno"].notna() & dati["tasso_mortalita_cardiovascolare"].notna()]

    # elimina le eventuali osservazioni duplicate
    dati = dati.drop_duplicates()

    print("\nPulizia OWID:")
    print("Osservazioni iniziali:", righe_iniziali)
    print("Osservazioni finali:", len(dati))
    print("Righe eliminate:", righe_iniziali - len(dati))

    return dati


def salva_database(dati_who, dati_owid):
    """Salva i DataFrame puliti WHO e OWID in un database DuckDB,
    creando o aggiornando le rispettive tabelle.
    Verifica il numero di osservazioni archiviate."""

    # apre una connessione al database locale
    con = duckdb.connect(PERCORSO_DATABASE)

    # crea o sostituisce la tabella WHO con i dati puliti
    con.execute("CREATE OR REPLACE TABLE who AS SELECT * FROM dati_who")

    # crea o sostituisce la tabella OWID con i dati puliti
    con.execute("CREATE OR REPLACE TABLE owid AS SELECT * FROM dati_owid")

    # conta le osservazioni presenti nelle due tabelle
    righe_who = con.execute("SELECT COUNT(*) FROM who").fetchone()

    righe_owid = con.execute("SELECT COUNT(*) FROM owid").fetchone()

    # mostra il numero di osservazioni effettivamente salvate
    print("\nSalvataggio DuckDB:")
    print("Tabella WHO:", righe_who[0], "osservazioni")
    print("Tabella OWID:", righe_owid[0], "osservazioni")

    # chiude la connessione al database
    con.close()

if __name__ == "__main__":
    pulisci_uci()
    dati_who = pulisci_who()
    dati_owid = pulisci_owid()
    salva_database(dati_who, dati_owid)
import os
import sys
import pickle
from pathlib import Path

# individua la cartella principale del progetto
RADICE_PROGETTO = Path(__file__).resolve().parent.parent

# aggiunge la cartella principale ai percorsi di Python
if str(RADICE_PROGETTO) not in sys.path:
    sys.path.insert(0, str(RADICE_PROGETTO))

import pandas as pd
from fastmcp import FastMCP
from pipeline.config import CARTELLA_PROCESSED

# percorso del modello di classificazione addestrato
PERCORSO_MODELLO = os.path.join(CARTELLA_PROCESSED, "modello_uci.pkl")

# percorso del dataset pulito
PERCORSO_DATI = os.path.join(CARTELLA_PROCESSED, "heart_disease_clean.csv")

# carica il modello addestrato
with open(PERCORSO_MODELLO, "rb") as file:
    contenuto = pickle.load(file)

# recupera il classificatore, lo scaler e l'ordine delle variabili
modello = contenuto["modello"]
scaler = contenuto["scaler"]
colonne = contenuto["colonne"]


# crea il server MCP dedicato alle analisi cliniche
mcp = FastMCP("Clinical Heart Disease")


@mcp.tool
def informazioni_dataset_clinico() -> dict:
    """Restituisce informazioni sul dataset UCI,
    indicando il numero di osservazioni, le variabili
    predittive e la distribuzione delle due classi."""

    # carica il dataset
    dati = pd.read_csv(PERCORSO_DATI)

    # conta le osservazioni con target negativo e positivo
    negativi = (dati["heart_disease"] == 0).sum()
    positivi = (dati["heart_disease"] == 1).sum()

    # restituisce le informazioni in un dizionario
    return {
        "dataset": "UCI Heart Disease - Cleveland",
        "osservazioni": len(dati),
        "variabili_predittive": len(colonne),
        "target_negativo": int(negativi),
        "target_positivo": int(positivi),
        "significato_target": {
            "0": "Assenza di malattia nel dataset",
            "1": "Presenza di malattia nel dataset"
        }
    }

@mcp.tool
def classifica_caso_uci(
    age: int,
    sex: int,
    cp: int,
    trestbps: float,
    chol: float,
    fbs: int,
    restecg: int,
    thalach: float,
    exang: int,
    oldpeak: float,
    slope: int,
    ca: int,
    thal: int
) -> dict:
    """
    Esegue una classificazione sperimentale utilizzando
    la Logistic Regression addestrata sul dataset UCI.

    Parametri:
    age: età in anni.
    sex: 0 = femmina, 1 = maschio.
    cp: tipo di dolore toracico, da 1 a 4.
    trestbps: pressione arteriosa a riposo, mmHg.
    chol: colesterolo sierico, mg/dL.
    fbs: glicemia a digiuno > 120 mg/dL, 0 o 1.
    restecg: risultato ECG a riposo, 0, 1 o 2.
    thalach: frequenza cardiaca massima raggiunta.
    exang: angina indotta dall'esercizio, 0 o 1.
    oldpeak: depressione ST indotta dall'esercizio.
    slope: pendenza del tratto ST, da 1 a 3.
    ca: numero di vasi maggiori, da 0 a 3.
    thal: categoria thal, 3, 6 o 7.

    Restituisce la classe prevista e il punteggio
    probabilistico associato alla classe positiva.

    Il risultato non costituisce una diagnosi medica.
    """

    # organizza i valori ricevuti nelle variabili del modello
    valori = {
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }

    # definisce i valori ammessi per le variabili categoriali
    categorie = {
    "sex": [0, 1],
    "cp": [1, 2, 3, 4],
    "fbs": [0, 1],
    "restecg": [0, 1, 2],
    "exang": [0, 1],
    "slope": [1, 2, 3],
    "ca": [0, 1, 2, 3],
    "thal": [3, 6, 7]
}

    # verifica che ogni variabile categoriale abbia un valore valido
    for variabile, ammessi in categorie.items():
        if valori[variabile] not in ammessi:
            return {
                "errore": "Valore non valido per " + variabile,
                "valori_ammessi": ammessi
            }

    # definisce gli intervalli clinicamente plausibili delle variabili numeriche
    intervalli = {
        "age": (1, 120),
        "trestbps": (50, 300),
        "chol": (50, 700),
        "thalach": (30, 250),
        "oldpeak": (0, 10)
    }

    # verifica che ogni variabile numerica rientri nel proprio intervallo
    for variabile, (minimo, massimo) in intervalli.items():
        if not minimo <= valori[variabile] <= massimo:
            return {
                "errore": variabile + " fuori dall'intervallo plausibile",
                "intervallo_ammesso": [minimo, massimo]
            }

    # costruisce un DataFrame rispettando l'ordine delle variabili utilizzato durante l'addestramento
    dati = pd.DataFrame([valori], columns=colonne)

    # applica la stessa standardizzazione utilizzata nel training
    dati_scalati = scaler.transform(dati)

    # predice la classe dell'osservazione (0 oppure 1)
    previsione = modello.predict(dati_scalati)[0]

    # calcola il punteggio probabilistico della classe positiva
    probabilita = modello.predict_proba(dati_scalati)[0][1]

    # restituisce il risultato della classificazione
    return {
        "classe_predetta": int(previsione),
        "punteggio_modello_classe_1": round(
            float(probabilita), 4
        ),
        "significato": (
            "0 = target negativo, 1 = target positivo"
        ),
        "avvertenza": (
            "Classificazione sperimentale basata sul "
            "dataset UCI Cleveland. Non costituisce "
            "una diagnosi o una valutazione clinica "
            "individuale."
        )
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
import os
import requests
import json

# importa il percorso della cartella dei dati originali da config.py
from config import CARTELLA_RAW

# tempo massimo di attesa per ogni richiesta HTTP, in secondi
TIMEOUT = 60

# URL dei dataset UCI, WHO e OWID

# dataset clinico UCI Heart Disease
URL_UCI = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data")

# indicatore WHO sulla mortalità prematura
URL_WHO = "https://ghoapi.azureedge.net/api/NCDMORT3070"

# dataset OWID sulla mortalità cardiovascolare
URL_OWID = ("https://ourworldindata.org/grapher/"
    "cardiovascular-disease-death-rate-who-mdb.csv")

# metadati associati al dataset OWID
URL_OWID_METADATA = ("https://ourworldindata.org/grapher/"
    "cardiovascular-disease-death-rate-who-mdb.metadata.json")

def carica_uci():
    """Scarica il dataset UCI Heart Disease e salva il file originale nella cartella raw."""
    risposta = requests.get(URL_UCI, timeout=TIMEOUT) # invia la richiesta HTTP per scaricare il dataset

    # verifica se la richiesta è stata completata con successo
    if risposta.status_code == 200:

        # definisce il percorso in cui salvare il file
        percorso = os.path.join(CARTELLA_RAW, "processed.cleveland.data")

        # salva il contenuto della risposta nel file originale
        with open(percorso, "w", encoding="utf-8") as file:
            file.write(risposta.text)
    else:
        # segnala un eventuale errore durante il download
        print("Errore nel download UCI:", risposta.status_code)


def carica_who():
    """Scarica i dati dell'indicatore WHO tramite API, 
    gestisce le eventuali pagine successive e salva le
    osservazioni originali in formato JSON nella cartella raw."""

    # inizializza la lista delle osservazioni e l'indirizzo dell'API
    dati = []
    indirizzo = URL_WHO

    # continua il download finché sono disponibili altre pagine
    while indirizzo:
        risposta = requests.get(indirizzo, timeout=TIMEOUT) # invia la richiesta HTTP per scaricare i dati WHO

        # interrompe l'acquisizione in caso di errore HTTP
        if risposta.status_code != 200:
            print("Errore API WHO:", risposta.status_code)
            return

        contenuto = risposta.json()

        # verifica che la risposta contenga le osservazioni
        if "value" not in contenuto:
            print("Formato della risposta WHO non riconosciuto.")
            return

        dati.extend(contenuto["value"]) # aggiunge le osservazioni alla lista

        # recupera il collegamento alla pagina successiva, se presente
        indirizzo = (contenuto.get("@odata.nextLink") or contenuto.get("odata.nextLink"))

    # definisce il percorso del file JSON originale
    percorso = os.path.join(CARTELLA_RAW, "who_ncdmort3070.json")

    # salva tutte le osservazioni acquisite in formato JSON
    with open(percorso, "w", encoding="utf-8") as file:
        json.dump(dati, file, indent=4)


def carica_owid():
    """Scarica il dataset OWID e i relativi metadati, salvandoli nella cartella raw."""

    risposta = requests.get(URL_OWID, timeout=TIMEOUT) # invia la richiesta HTTP per scaricare il dataset

    # verifica che la richiesta sia andata a buon fine
    if risposta.status_code == 200:
        # definisce il percorso del file originale
        percorso = os.path.join(CARTELLA_RAW, "owid_cardiovascular.csv")

        # salva il contenuto della risposta nel file originale
        with open(percorso, "w", encoding="utf-8") as file:
            file.write(risposta.text)

    else:
        # segnala un eventuale errore durante il download
        print("Errore nel download OWID:", risposta.status_code)

    # invia una seconda richiesta per scaricare i metadati
    risposta = requests.get(URL_OWID_METADATA, timeout=TIMEOUT)

    # verifica che la richiesta sia andata a buon fine
    if risposta.status_code == 200:

        # definisce il percorso del file dei metadati
        percorso = os.path.join(CARTELLA_RAW, "owid_metadata.json")

        # salva i metadati originali in formato JSON
        with open(percorso, "w", encoding="utf-8") as file:
            file.write(risposta.text)

    else:
        # segnala un eventuale errore durante il download
        print("Errore nel download dei metadati OWID:", risposta.status_code)

# esegue l'acquisizione dei dati da tutte le fonti
if __name__ == "__main__":
    carica_uci()
    carica_who()
    carica_owid()
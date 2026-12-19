# definizione dei percorsi utilizzati nel progetto
import os

# ricava la cartella principale a partire dalla posizione di questo file
CARTELLA_PROGETTO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# cartelle dedicate ai dati originali, elaborati e ai grafici
CARTELLA_DATI = os.path.join(CARTELLA_PROGETTO, "data")
CARTELLA_RAW = os.path.join(CARTELLA_DATI, "raw")
CARTELLA_PROCESSED = os.path.join(CARTELLA_DATI, "processed")
CARTELLA_GRAFICI = os.path.join(CARTELLA_DATI, "graphs")

# file DuckDB che contiene i dati epidemiologici elaborati
PERCORSO_DATABASE = os.path.join(CARTELLA_PROCESSED, "chronic_disease.duckdb")

# crea le cartelle necessarie se non esistono ancora
for cartella in [
    CARTELLA_RAW,
    CARTELLA_PROCESSED,
    CARTELLA_GRAFICI
]:
    os.makedirs(cartella, exist_ok=True)
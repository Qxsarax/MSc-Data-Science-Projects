import sys
from pathlib import Path

# individua la cartella principale del progetto
RADICE_PROGETTO = Path(__file__).resolve().parent.parent

# aggiunge la cartella principale ai percorsi di Python
if str(RADICE_PROGETTO) not in sys.path:
    sys.path.insert(0, str(RADICE_PROGETTO))

import duckdb
from fastmcp import FastMCP
from pipeline.config import PERCORSO_DATABASE

def esegui_query(query, parametri=None):
    """Esegue interrogazioni SQL sul database DuckDB in sola lettura.
    Restituisce i risultati come lista di tuple."""

    # apre il database senza consentire modifiche ai dati
    con = duckdb.connect(PERCORSO_DATABASE,read_only=True)

    try:
        # esegue la query con gli eventuali parametri e recupera tutte le righe del risultato
        risultati = con.execute(query, parametri or []).fetchall()
        return risultati
    finally:
        # chiude la connessione anche in caso di errore
        con.close()

# crea il server MCP dedicato alle analisi epidemiologiche
mcp = FastMCP("Epidemiological Data")


@mcp.tool
def informazioni_dati_epidemiologici() -> dict:
    """Restituisce informazioni generali sui dataset WHO e OWID,
    indicando il numero di osservazioni, i codici geografici
    disponibili e la copertura temporale delle due fonti."""

    # calcola numerosità, copertura geografica e temporale WHO
    # considerando soltanto le osservazioni nazionali
    who = esegui_query("""
        SELECT
            COUNT(*),
            COUNT(DISTINCT codice_area),
            MIN(anno),
            MAX(anno)
        FROM who
        WHERE tipo_area = 'COUNTRY'
    """)[0]

    # calcola le stesse informazioni per il dataset OWID
    owid = esegui_query("""
        SELECT
            COUNT(*),
            COUNT(DISTINCT codice),
            MIN(anno),
            MAX(anno)
        FROM owid
    """)[0]

    # restituisce le informazioni delle due fonti separatamente
    return {
        "WHO": {
            "indicatore": "NCDMORT3070",
            "descrizione": (
                "Probabilità di morte prematura tra "
                "30 e 70 anni per malattie "
                "cardiovascolari, tumori, diabete "
                "e malattie respiratorie croniche."
            ),
            "unita": "Percentuale",
            "osservazioni": who[0],
            "codici_area": who[1],
            "primo_anno": who[2],
            "ultimo_anno": who[3]
        },
        "OWID": {
            "descrizione": (
                "Tasso di mortalità cardiovascolare "
                "standardizzato per età."
            ),
            "unita": "Decessi per 100.000 abitanti",
            "osservazioni": owid[0],
            "codici_area": owid[1],
            "primo_anno": owid[2],
            "ultimo_anno": owid[3]
        }
    }


@mcp.tool
def andamento_who(
    codice_paese: str,
    anno_inizio: int = 2000,
    anno_fine: int = 2023,
    sesso: str = "SEX_BTSX"
) -> dict:
    """
    Restituisce la serie temporale dell'indicatore WHO NCDMORT3070
    per un paese, un intervallo di anni e una categoria di sesso.

    Parametri:
    codice_paese: codice ISO a tre lettere, ad esempio ITA.
    anno_inizio: primo anno dell'intervallo.
    anno_fine: ultimo anno dell'intervallo.
    sesso: SEX_BTSX per entrambi i sessi,
           SEX_MLE per maschi,
           SEX_FMLE per femmine.
    """

    # uniforma i codici ricevuti al formato utilizzato nel database
    codice_paese = codice_paese.strip().upper()
    sesso = sesso.strip().upper()

    # verifica che l'intervallo temporale sia valido
    if anno_inizio > anno_fine:
        return {"errore": "Intervallo di anni non valido."}

    # controlla che la categoria di sesso sia riconosciuta
    if sesso not in ["SEX_BTSX", "SEX_MLE", "SEX_FMLE"]:
        return {"errore": "Categoria sesso non valida."}

    # recupera le osservazioni del paese nell'intervallo richiesto
    risultati = esegui_query("""
        SELECT anno, valore
        FROM who
        WHERE tipo_area = 'COUNTRY'
          AND codice_area = ?
          AND dimensione_1 = ?
          AND anno BETWEEN ? AND ?
        ORDER BY anno
    """, [codice_paese, sesso, anno_inizio, anno_fine])

    # organizza la serie temporale in una lista di dizionari
    serie = []
    for anno, valore in risultati:
        serie.append({
            "anno": int(anno),
            "valore_percentuale": round(float(valore), 2)
        })

    # segnala esplicitamente l'assenza di dati per il paese e il periodo richiesti
    if not serie:
        return {
            "errore": "Nessun dato WHO per il paese e il periodo richiesti.",
            "paese": codice_paese,
            "suggerimento": "Verificare il codice ISO a tre lettere e l'intervallo (dati WHO: 2000-2023)."
        }

    # restituisce la serie e le informazioni sull'indicatore
    return {
        "fonte": "WHO",
        "indicatore": "NCDMORT3070",
        "paese": codice_paese,
        "sesso": sesso,
        "unita": "Percentuale",
        "osservazioni": len(serie),
        "andamento": serie
    }

@mcp.tool
def andamento_owid(
    codice_paese: str,
    anno_inizio: int = 2000,
    anno_fine: int = 2024
) -> dict:
    """
    Restituisce l'andamento temporale del tasso di mortalità
    cardiovascolare standardizzato per età nel dataset OWID.

    Parametri:
    codice_paese: codice a tre lettere, ad esempio ITA.
    anno_inizio: primo anno dell'intervallo.
    anno_fine: ultimo anno dell'intervallo.
    """

    # uniforma il codice del paese
    codice_paese = codice_paese.strip().upper()

    # verifica che l'intervallo temporale sia valido
    if anno_inizio > anno_fine:
        return {"errore": "Intervallo di anni non valido."}

    # seleziona le osservazioni del paese ordinate per anno
    risultati = esegui_query("""
        SELECT anno, tasso_mortalita_cardiovascolare
        FROM owid
        WHERE codice = ?
          AND anno BETWEEN ? AND ?
        ORDER BY anno
    """, [codice_paese, anno_inizio, anno_fine])

    # organizza i valori della serie temporale
    serie = []
    for anno, valore in risultati:
        serie.append({
            "anno": int(anno),
            "tasso": round(float(valore), 2)
        })

    # segnala esplicitamente l'assenza di dati per il paese e il periodo richiesti
    if not serie:
        return {
            "errore": "Nessun dato OWID per il paese e il periodo richiesti.",
            "paese": codice_paese,
            "suggerimento": "Verificare il codice a tre lettere e l'intervallo (dati OWID: 1950-2024)."
        }

    # restituisce l'andamento e l'unità di misura
    return {
        "fonte": "OWID",
        "paese": codice_paese,
        "unita": "Decessi standardizzati per 100.000 abitanti",
        "osservazioni": len(serie),
        "andamento": serie
    }


@mcp.tool
def confronto_who(
    anno: int,
    paese_1: str,
    paese_2: str,
    sesso: str = "SEX_BTSX"
) -> dict:
    """
    Confronta la probabilità di mortalità prematura WHO
    tra due paesi nello stesso anno e per la stessa
    categoria di sesso.

    Parametri:
    anno: anno del confronto.
    paese_1: codice del primo paese.
    paese_2: codice del secondo paese.
    sesso: SEX_BTSX, SEX_MLE o SEX_FMLE.
    """

    # uniforma i codici dei paesi e della categoria di sesso
    paese_1 = paese_1.strip().upper()
    paese_2 = paese_2.strip().upper()
    sesso = sesso.strip().upper()

    # verifica che la categoria di sesso sia valida
    if sesso not in ["SEX_BTSX", "SEX_MLE", "SEX_FMLE"]:
        return {"errore": "Categoria sesso non valida."}

    # recupera i valori WHO dei due paesi per l'anno richiesto
    risultati = esegui_query("""
        SELECT codice_area, valore
        FROM who
        WHERE tipo_area = 'COUNTRY'
          AND anno = ?
          AND dimensione_1 = ?
          AND codice_area IN (?, ?)
        ORDER BY codice_area
    """, [anno, sesso, paese_1, paese_2])

    # organizza i risultati associando ogni valore al paese
    confronto = []
    for codice, valore in risultati:
        confronto.append({
            "paese": codice,
            "valore_percentuale": round(float(valore), 2)
        })

    # segnala i paesi richiesti per cui non esistono dati nell'anno scelto
    mancanti = [p for p in (paese_1, paese_2) if p not in [c["paese"] for c in confronto]]
    if not confronto:
        return {
            "errore": "Nessun dato WHO per i paesi e l'anno richiesti.",
            "paesi_senza_dati": mancanti
        }

    # restituisce i valori necessari al confronto
    return {
        "fonte": "WHO",
        "indicatore": "NCDMORT3070",
        "anno": anno,
        "sesso": sesso,
        "unita": "Percentuale",
        "paesi_senza_dati": mancanti,
        "risultati": confronto
    }


@mcp.tool
def confronto_owid(
    anno: int,
    paese_1: str,
    paese_2: str
) -> dict:
    """
    Confronta il tasso di mortalità cardiovascolare
    standardizzato per età tra due paesi in un
    determinato anno, utilizzando i dati OWID.

    Parametri:
    anno: anno del confronto.
    paese_1: codice del primo paese.
    paese_2: codice del secondo paese.
    """

    # uniforma i codici dei paesi
    paese_1 = paese_1.strip().upper()
    paese_2 = paese_2.strip().upper()

    # recupera i tassi dei due paesi per l'anno selezionato
    risultati = esegui_query("""
        SELECT codice, tasso_mortalita_cardiovascolare
        FROM owid
        WHERE anno = ?
          AND codice IN (?, ?)
        ORDER BY codice
    """, [anno, paese_1, paese_2])

    # associa il tasso di mortalità al rispettivo paese
    confronto = []

    for codice, valore in risultati:
        confronto.append({
            "paese": codice,
            "tasso": round(float(valore), 2)
        })

    # segnala i paesi richiesti per cui non esistono dati nell'anno scelto
    mancanti = [p for p in (paese_1, paese_2) if p not in [c["paese"] for c in confronto]]
    if not confronto:
        return {
            "errore": "Nessun dato OWID per i paesi e l'anno richiesti.",
            "paesi_senza_dati": mancanti
        }

    # restituisce i valori e l'unità di misura
    return {
        "fonte": "OWID",
        "anno": anno,
        "unita": "Decessi standardizzati per 100.000 abitanti",
        "paesi_senza_dati": mancanti,
        "risultati": confronto
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
import duckdb
from config import PERCORSO_DATABASE

def carica_tabella(nome_tabella):
    """Recupera una tabella WHO o OWID dal database DuckDB e restituisce i dati come DataFrame Pandas."""

    # consente di accedere soltanto alle tabelle previste
    if nome_tabella not in ["who", "owid"]:
        raise ValueError("Tabella non valida: " + nome_tabella)

    # apre il database in sola lettura
    con = duckdb.connect(PERCORSO_DATABASE, read_only=True)

    try:
        # esegue la query e converte il risultato in DataFrame
        dati = con.execute(f"SELECT * FROM {nome_tabella}").df()

    finally:
        # chiude la connessione anche in caso di errore
        con.close()
    return dati
import os
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import confusion_matrix, roc_auc_score
from config import CARTELLA_PROCESSED, CARTELLA_GRAFICI


# percorso del dataset clinico utilizzato per l'addestramento
PERCORSO_DATI = (os.path.join(CARTELLA_PROCESSED, "heart_disease_clean.csv"))

# percorso del file in cui viene salvato il modello addestrato
PERCORSO_MODELLO = (os.path.join(CARTELLA_PROCESSED, "modello_uci.pkl"))


def prepara_dati():
    """Prepara il dataset UCI per il Machine Learning,
    separando le variabili predittive dal target.
    Suddivide le osservazioni in training set e test set."""

    dati = pd.read_csv(PERCORSO_DATI)

    # separa le variabili predittive dalla colonna target
    X = dati.drop(columns=["heart_disease"])

    # seleziona il target binario (0 = assenza, 1 = presenza)
    y = dati["heart_disease"]

    print("\nDistribuzione del target:")
    print(y.value_counts())

    # suddivide i dati: 70% per l'addestramento e 30% per il test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)

    print("\nTraining set:", len(X_train))
    print("Test set:", len(X_test))

    return X_train, X_test, y_train, y_test


def valuta_modello(y_test, previsioni, probabilita, nome):
    """Valuta le prestazioni di un classificatore attraverso
    accuracy, recall e AUC. Calcola e visualizza la matrice
    di confusione, salvandola in formato PNG."""

    # calcola la proporzione di classificazioni corrette
    accuracy = (previsioni == y_test).mean()

    # confronta le classi reali con quelle predette
    matrice = confusion_matrix(y_test, previsioni)

    # ricava i veri positivi e i falsi negativi dalla matrice
    veri_positivi = matrice[1, 1]
    falsi_negativi = matrice[1, 0]

    # calcola il recall della classe positiva
    recall = veri_positivi / (veri_positivi + falsi_negativi)

    # calcola l'area sotto la curva ROC usando le probabilità predette
    auc = roc_auc_score(y_test, probabilita)

    print("\nValutazione:", nome)
    print("Accuracy:", round(accuracy, 4))
    print("Recall:", round(recall, 4))
    print("AUC:", round(auc, 4))

    print("\nMatrice di confusione:")
    print(matrice)

    plt.figure()
    sns.heatmap(matrice, annot=True, fmt="d", square=True, cbar=False)

    plt.title("Matrice di confusione - " + nome)
    plt.xlabel("Classe predetta")
    plt.ylabel("Classe reale")

    percorso = (os.path.join(CARTELLA_GRAFICI, "confusion_" + nome + ".png"))

    plt.savefig(percorso, dpi=300, bbox_inches="tight")
    plt.close()

    # restituisce le metriche per confrontare i classificatori
    return accuracy, recall, auc


def addestra_modelli():
    """Addestra i classificatori Logistic Regression e Random Forest
    sul dataset UCI, ne valuta le prestazioni e confronta i risultati."""

    # recupera i dati suddivisi in training set e test set
    X_train, X_test, y_train, y_test = prepara_dati()

    # standardizza le variabili utilizzando media e deviazione esclusivamente sul training set
    scaler = StandardScaler()

    X_train_scalati = scaler.fit_transform(X_train)
    X_test_scalati = scaler.transform(X_test)

    # crea e addestra il classificatore Logistic Regression
    modello_lr = LogisticRegression(max_iter=1000)

    modello_lr.fit(X_train_scalati, y_train)

    # predice le classi e le probabilità della classe positiva
    previsioni_lr = modello_lr.predict(X_test_scalati)

    probabilita_lr = modello_lr.predict_proba(X_test_scalati)[:, 1]

    # valuta le prestazioni della Logistic Regression
    risultati_lr = valuta_modello(y_test, previsioni_lr, probabilita_lr, "logistic_regression")

    # crea e addestra Random Forest sui dati non standardizzati
    modello_rf = RandomForestClassifier(random_state=42)
    modello_rf.fit(X_train, y_train)

    # predice le classi e le probabilità della classe positiva
    previsioni_rf = modello_rf.predict(X_test)
    probabilita_rf = modello_rf.predict_proba(X_test)[:, 1]

    # valuta le prestazioni di Random Forest
    risultati_rf = valuta_modello(y_test, previsioni_rf, probabilita_rf, "random_forest")

    # organizza le metriche dei due classificatori
    confronto = pd.DataFrame({
        "Modello": [
            "Logistic Regression",
            "Random Forest"
        ],
        "Accuracy": [
            risultati_lr[0],
            risultati_rf[0]
        ],
        "Recall": [
            risultati_lr[1],
            risultati_rf[1]
        ],
        "AUC": [
            risultati_lr[2],
            risultati_rf[2]
        ]
    })

    print("\nConfronto dei modelli:")
    print(confronto)

    contenuto = {"modello": modello_lr, "scaler": scaler, "colonne": list(X_train.columns)}

    # serializza gli oggetti in un file Pickle
    with open(PERCORSO_MODELLO, "wb") as file:
        pickle.dump(contenuto, file)

    print("\nModello salvato in:", PERCORSO_MODELLO)

if __name__ == "__main__":
    addestra_modelli()
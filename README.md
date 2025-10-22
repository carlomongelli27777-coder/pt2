# PyTorch Model Training and Inference

Esempio di training e inferenza con PyTorch per un modello con 3 input e 2 output.

## Descrizione

Il modello è una rete neurale che:
- Riceve **3 input** di tipo double nel range [1, 100]
- Produce **2 output**:
  - Output 1 = input1 + input2
  - Output 2 = input2 + input3

### Architettura del modello

- Input layer: 3 neuroni
- Hidden layer 1: 64 neuroni + ReLU
- Hidden layer 2: 64 neuroni + ReLU
- Output layer: 2 neuroni

## File

- `pytorch_training_example.py`: Script per addestrare il modello
- `predict.py`: Script per eseguire inferenza con il modello addestrato
- `model.pth`: Modello addestrato (salvato dopo il training)

## Installazione

Installa le dipendenze necessarie:

```bash
pip install torch numpy
```

## Utilizzo

### 1. Training del modello

Per addestrare il modello (se non l'hai già fatto):

```bash
python pytorch_training_example.py
```

Questo genererà il file `model.pth` con i pesi del modello addestrato.

### 2. Inferenza

Una volta che il modello è stato addestrato, puoi usare lo script `predict.py` in due modi:

#### Modalità con argomenti da linea di comando

```bash
python predict.py 10.5 20.3 30.7
```

#### Modalità interattiva

```bash
python predict.py
```

Lo script ti chiederà di inserire i 3 valori interattivamente.

### Esempio di output

```
============================================================
Script di Inferenza PyTorch
============================================================
✓ Modello caricato con successo da 'model.pth'
============================================================

------------------------------------------------------------
Input: [10.50, 20.30, 30.70]
------------------------------------------------------------

Risultati della predizione:
  Output 1 (input1 + input2): 30.81
  Output 2 (input2 + input3): 51.02

Valori attesi (per confronto):
  Output 1 atteso: 30.80
  Output 2 atteso: 51.00

Errore:
  Output 1: 0.01
  Output 2: 0.02
============================================================
```

## Note

- Il modello è stato addestrato su dati sintetici generati casualmente
- La loss function usata è MSE (Mean Squared Error)
- L'ottimizzatore è Adam con learning rate 0.001
- Il training è stato eseguito per 100 epoche

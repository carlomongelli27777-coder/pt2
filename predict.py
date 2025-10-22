"""
Script di inferenza per il modello PyTorch addestrato.

Usa il modello salvato in model.pth per stimare gli output
partendo da 3 valori di input.

Usage:
    python predict.py 10.5 20.3 30.7
    oppure
    python predict.py (modalità interattiva)
"""

import torch
import torch.nn as nn
import sys
import os


class NeuralNetwork(nn.Module):
    """Rete neurale con 3 input e 2 output."""

    def __init__(self, hidden_size=64):
        """
        Inizializza la rete neurale.

        Args:
            hidden_size: Dimensione degli strati nascosti
        """
        super(NeuralNetwork, self).__init__()

        self.layers = nn.Sequential(
            nn.Linear(3, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 2)
        )

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: Input tensor di forma (batch_size, 3)

        Returns:
            Output tensor di forma (batch_size, 2)
        """
        return self.layers(x)


def load_model(model_path='model.pth', hidden_size=64):
    """
    Carica il modello salvato.

    Args:
        model_path: Percorso al file del modello
        hidden_size: Dimensione degli strati nascosti

    Returns:
        Il modello caricato in modalità eval
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Modello non trovato: {model_path}")

    # Crea il modello con la stessa architettura
    model = NeuralNetwork(hidden_size=hidden_size)

    # Carica i pesi salvati
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))

    # Imposta in modalità valutazione
    model.eval()

    return model


def predict(model, input1, input2, input3):
    """
    Esegue una predizione con il modello.

    Args:
        model: Il modello addestrato
        input1: Primo valore di input
        input2: Secondo valore di input
        input3: Terzo valore di input

    Returns:
        Tuple (output1, output2) con i valori predetti
    """
    # Prepara l'input come tensor
    inputs = torch.FloatTensor([input1, input2, input3]).unsqueeze(0)

    # Esegui la predizione
    with torch.no_grad():
        outputs = model(inputs)

    # Estrai i valori di output
    output1 = outputs[0][0].item()
    output2 = outputs[0][1].item()

    return output1, output2


def main():
    """Funzione principale."""

    print("=" * 60)
    print("Script di Inferenza PyTorch")
    print("=" * 60)

    # Carica il modello
    try:
        model = load_model('model.pth')
        print("✓ Modello caricato con successo da 'model.pth'")
    except FileNotFoundError as e:
        print(f"✗ Errore: {e}")
        print("\nAssicurati di aver addestrato il modello prima eseguendo:")
        print("  python pytorch_training_example.py")
        sys.exit(1)

    print("=" * 60)

    # Ottieni gli input
    if len(sys.argv) == 4:
        # Input da linea di comando
        try:
            input1 = float(sys.argv[1])
            input2 = float(sys.argv[2])
            input3 = float(sys.argv[3])
        except ValueError:
            print("✗ Errore: Gli input devono essere numeri validi")
            print("\nUsage: python predict.py <input1> <input2> <input3>")
            print("Esempio: python predict.py 10.5 20.3 30.7")
            sys.exit(1)
    else:
        # Input interattivo
        print("\nInserisci i 3 valori di input:")
        try:
            input1 = float(input("  Input 1: "))
            input2 = float(input("  Input 2: "))
            input3 = float(input("  Input 3: "))
        except ValueError:
            print("✗ Errore: Devi inserire numeri validi")
            sys.exit(1)

    print("\n" + "-" * 60)
    print(f"Input: [{input1:.2f}, {input2:.2f}, {input3:.2f}]")
    print("-" * 60)

    # Esegui la predizione
    output1, output2 = predict(model, input1, input2, input3)

    # Mostra i risultati
    print("\nRisultati della predizione:")
    print(f"  Output 1 (input1 + input2): {output1:.2f}")
    print(f"  Output 2 (input2 + input3): {output2:.2f}")

    # Mostra anche i valori attesi (per confronto)
    expected1 = input1 + input2
    expected2 = input2 + input3
    print("\nValori attesi (per confronto):")
    print(f"  Output 1 atteso: {expected1:.2f}")
    print(f"  Output 2 atteso: {expected2:.2f}")

    print("\nErrore:")
    print(f"  Output 1: {abs(output1 - expected1):.2f}")
    print(f"  Output 2: {abs(output2 - expected2):.2f}")

    print("=" * 60)


if __name__ == "__main__":
    main()

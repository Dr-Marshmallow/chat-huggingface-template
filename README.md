# Chat Hugging Face

Script Python per chattare interattivamente con modelli di linguaggio Hugging Face.

## Descrizione

Questo progetto fornisce un'interfaccia a riga di comando per conversare con modelli di linguaggio disponibili su Hugging Face Hub. Lo script:

- Mantiene lo storico completo della conversazione
- Utilizza `apply_chat_template` per formattare correttamente i prompt
- Supporta esecuzione su CPU e GPU (con rilevamento automatico)
- Gestisce correttamente i token di stop specifici per ogni modello
- Offre parametri di generazione configurabili

### Modelli Supportati

Lo script è configurato per funzionare con modelli che hanno un chat template definito. Esempi inclusi:

- `p-e-w/gemma-3-270m-it-heretic`
- `p-e-w/Qwen3-4B-Instruct-2507-heretic`
- `p-e-w/Llama-3.1-8B-Instruct-heretic`
- `p-e-w/gemma-3-12b-it-heretic`
- `p-e-w/phi-4-heretic`
- `p-e-w/gpt-oss-20b-heretic`

È possibile utilizzare qualsiasi modello Hugging Face compatibile modificando la variabile `MODEL_NAME` nel codice.

## Requisiti

- Python 3.8 o superiore
- 4-16 GB di RAM (dipende dal modello)
- GPU NVIDIA con CUDA (opzionale, ma raccomandato per modelli grandi)

## Installazione

### 1. Clona il repository

```bash
git clone https://github.com/tuo-username/chat-huggingface-template.git
cd chat-huggingface-template
```

### 2. Crea un ambiente virtuale

**Linux/macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows:**
```cmd
python -m venv venv
venv\Scripts\activate
```

### 3. Installa le dipendenze

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. (Opzionale) Installazione PyTorch con CUDA

Se hai una GPU NVIDIA, installa PyTorch con supporto CUDA per accelerare l'inferenza:

```bash
# Per CUDA 11.8
pip install torch --index-url https://download.pytorch.org/whl/cu118

# Per CUDA 12.1
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

Verifica la versione CUDA compatibile su [pytorch.org](https://pytorch.org/get-started/locally/).

## Utilizzo

### Avvio della chat

Con l'ambiente virtuale attivato:

```bash
python chat_hf.py
```

### Comandi durante la chat

- Scrivi il tuo messaggio e premi `Enter` per inviarlo
- Digita `esci`, `quit` o `exit` per terminare la sessione
- Premi `Ctrl+C` o `Ctrl+D` per uscire immediatamente


## Configurazione

### Cambiare modello

Modifica la variabile `MODEL_NAME` all'inizio del file `chat_hf.py`:

```python
MODEL_NAME = "nome-utente/nome-modello"
```

### Parametri di generazione

Modifica il dizionario `GENERATION_CONFIG` per personalizzare la generazione:

```python
GENERATION_CONFIG = {
    "max_new_tokens": 1024,      # Lunghezza massima risposta
    "do_sample": True,            # Abilita sampling
    "temperature": 0.7,           # Creatività (0.1-1.0)
    "top_p": 0.9,                 # Nucleus sampling
    "repetition_penalty": 1.1,    # Penalità ripetizioni
}
```

### Messaggio di sistema

Modifica `DEFAULT_SYSTEM_MESSAGE` per cambiare il comportamento dell'assistente:

```python
DEFAULT_SYSTEM_MESSAGE = "Sei un esperto di programmazione Python."
```

## Risoluzione Problemi

### Il modello non si carica

- Verifica di avere abbastanza RAM/VRAM disponibile
- Prova a ridurre la precisione modificando `torch_dtype` in `torch.float32`
- Usa modelli più piccoli per test iniziali

### Errore "chat_template not found"

Il modello selezionato potrebbe non avere un chat template. Lo script usa un fallback manuale, ma i risultati potrebbero non essere ottimali.

### Esecuzione lenta su CPU

L'inferenza su CPU è significativamente più lenta. Considera:
- Usare modelli più piccoli (< 1B parametri)
- Installare PyTorch con supporto GPU
- Ridurre `max_new_tokens`

## Struttura del Progetto

```
chat-huggingface-template/
├── chat_hf.py          
├── requirements.txt    
└── README.md          
```

## Licenza

Questo progetto è rilasciato sotto licenza MIT.


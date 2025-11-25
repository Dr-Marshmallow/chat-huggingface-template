"""
Script generico per chattare con un modello Hugging Face che supporta chat template.

- Mantiene lo storico della conversazione.
- Usa apply_chat_template per generare PRIMA il testo del prompt,
  POI lo tokenizza con tokenizer(prompt, ...).
"""

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import sys
from typing import List, Dict, Tuple


# Configurazione modello
MODEL_NAME = "p-e-w/gemma-3-270m-it-heretic"
# MODEL_NAME = "p-e-w/Qwen3-4B-Instruct-2507-heretic"
# MODEL_NAME = "p-e-w/Llama-3.1-8B-Instruct-heretic"
# MODEL_NAME = "p-e-w/gemma-3-12b-it-heretic"
# MODEL_NAME = "p-e-w/phi-4-heretic"
# MODEL_NAME = "p-e-w/gpt-oss-20b-heretic"


# Parametri di generazione
GENERATION_CONFIG = {
    "max_new_tokens": 1024,
    "do_sample": True,
    "temperature": 0.7,
    "top_p": 0.9,
    "repetition_penalty": 1.1,
}

# Messaggio di sistema di default
DEFAULT_SYSTEM_MESSAGE = "Sei un assistente utile e conciso. Rispondi in italiano."


def log(message: str) -> None:
    """Stampa un messaggio su stderr."""
    print(message, file=sys.stderr)


def load_model_and_tokenizer(model_name: str) -> Tuple[AutoTokenizer, AutoModelForCausalLM]:
    """
    Carica il modello e il tokenizer da Hugging Face.
    
    Args:
        model_name: Nome del modello su Hugging Face Hub
        
    Returns:
        Tupla (tokenizer, model)
    """
    log(f"Carico modello: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )

    device = next(model.parameters()).device
    log(f"DEVICE IN USO: {device}")

    _configure_tokenizer(tokenizer)
    _validate_chat_template(tokenizer)

    return tokenizer, model


def _configure_tokenizer(tokenizer: AutoTokenizer) -> None:
    """Configura il tokenizer impostando pad_token se necessario."""
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token


def _validate_chat_template(tokenizer: AutoTokenizer) -> None:
    """Verifica se il tokenizer ha un chat_template definito."""
    if getattr(tokenizer, "chat_template", None) is None:
        log(
            "ATTENZIONE: questo tokenizer non ha chat_template definito.\n"
            "apply_chat_template funzionerà solo se lo imposti tu manualmente."
        )


def build_prompt_from_messages(tokenizer: AutoTokenizer, messages: List[Dict[str, str]]) -> str:
    """
    Costruisce il prompt testuale dai messaggi usando il chat template.
    
    Args:
        tokenizer: Tokenizer del modello
        messages: Lista di messaggi in formato {"role": ..., "content": ...}
        
    Returns:
        Prompt testuale formattato
    """
    if getattr(tokenizer, "apply_chat_template", None) is not None:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    
    # Fallback manuale se non esiste chat_template
    return _build_prompt_fallback(messages)


def _build_prompt_fallback(messages: List[Dict[str, str]]) -> str:
    """Costruisce il prompt manualmente se non è disponibile chat_template."""
    prompt = ""
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        
        if role == "system":
            prompt += f"[SYSTEM] {content}\n"
        elif role == "user":
            prompt += f"[USER] {content}\n"
        elif role == "assistant":
            prompt += f"[ASSISTANT] {content}\n"
    
    prompt += "[ASSISTANT] "
    return prompt


def get_eos_token_ids(tokenizer: AutoTokenizer) -> List[int]:
    """
    Ottiene la lista di token ID da usare come stop tokens.
    
    Args:
        tokenizer: Tokenizer del modello
        
    Returns:
        Lista di token ID per terminare la generazione
    """
    eos_token_ids = []
    
    if tokenizer.eos_token_id is not None:
        eos_token_ids.append(tokenizer.eos_token_id)
    
    # Gemma 3 usa <end_of_turn> come separatore di turni
    try:
        eot_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
        if eot_id is not None and eot_id != tokenizer.unk_token_id:
            eos_token_ids.append(eot_id)
    except KeyError:
        pass
    
    return eos_token_ids


def generate_response(
    tokenizer: AutoTokenizer,
    model: AutoModelForCausalLM,
    messages: List[Dict[str, str]]
) -> str:
    """
    Genera una risposta dal modello basata sui messaggi forniti.
    
    Args:
        tokenizer: Tokenizer del modello
        model: Modello di linguaggio
        messages: Storico della conversazione
        
    Returns:
        Risposta generata dal modello
    """
    device = model.device

    # Costruisce e tokenizza il prompt
    prompt = build_prompt_from_messages(tokenizer, messages)
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    input_len = inputs["input_ids"].shape[1]
    eos_token_ids = get_eos_token_ids(tokenizer)

    # Genera la risposta
    output_ids = model.generate(
        **inputs,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=eos_token_ids,
        **GENERATION_CONFIG,
    )

    # Decodifica solo la parte generata
    generated_ids = output_ids[0, input_len:]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True)
    
    return response.strip()


def initialize_conversation() -> List[Dict[str, str]]:
    """
    Inizializza lo storico della conversazione con il messaggio di sistema.
    
    Returns:
        Lista con il messaggio di sistema iniziale
    """
    return [{"role": "system", "content": DEFAULT_SYSTEM_MESSAGE}]


def chat_loop(tokenizer: AutoTokenizer, model: AutoModelForCausalLM) -> None:
    """
    Loop principale della chat interattiva.
    
    Args:
        tokenizer: Tokenizer del modello
        model: Modello di linguaggio
    """
    print(f"Modello pronto: {MODEL_NAME}")
    print("Digita 'esci' o 'quit' per terminare.\n")

    messages = initialize_conversation()

    while True:
        try:
            user_input = input("Tu > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nUscita.")
            break

        if not user_input:
            continue
            
        if user_input.lower() in {"esci", "quit", "exit"}:
            print("Fine chat.")
            break

        messages.append({"role": "user", "content": user_input})

        try:
            response = generate_response(tokenizer, model, messages)
        except Exception as e:
            log(f"Errore durante la generazione: {e}")
            break

        print(f"Modello > {response}\n")
        messages.append({"role": "assistant", "content": response})


def main() -> None:
    """Funzione principale che avvia la chat."""
    tokenizer, model = load_model_and_tokenizer(MODEL_NAME)
    chat_loop(tokenizer, model)


if __name__ == "__main__":
    main()

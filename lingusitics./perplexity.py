# 1. packages
import pandas as pd
import numpy as np
from tqdm import tqdm 

from transformers import AutoTokenizer, AutoModelForCausalLM

# 2. constants
huggingface_token = ''
en_model = "mistralai/Mistral-7B-Instruct-v0.1"
en_tokenizer = AutoTokenizer.from_pretrained(en_model, token=huggingface_token)
en_model = AutoModelForCausalLM.from_pretrained(en_model, token=huggingface_token)

zh_model = "itpossible/Chinese-Mistral-7B-v0.1"
zh_tokenizer = AutoTokenizer.from_pretrained(zh_model, token=huggingface_token)
zh_model = AutoModelForCausalLM.from_pretrained(zh_model, token=huggingface_token)

el_model = "ilsp/Meltemi-7B-v1"
el_tokenizer = AutoTokenizer.from_pretrained(el_model, token=huggingface_token, trust_remote_code=True)
el_model = AutoModelForCausalLM.from_pretrained(el_model, token=huggingface_token, trust_remote_code=True)

# 3. functions
def compute_perplexity(sentence, model, tokenizer):

    # Encode the sentence using the tokenizer
    input_ids = tokenizer.encode(sentence, return_tensors='pt')
    loss = model(input_ids, labels=input_ids).loss
    mistral_ppl = np.exp2(loss.item())
    
    return mistral_ppl

# 4. commands
data = pd.read_csv('data_all.csv')

results = []
for _, row in tqdm(data.iterrows(), total=len(data)):
    res = dict(row[['Audio/text', 'PAR', 'Task', 'Age', 'Sex', 'DX', 'MMSE', 'Language']])
    
    lang = res['Language']
    text = row['Text']

    if isinstance(text, str) and len(text.strip()) > 0:
        if lang == 'en':
            ppl = compute_perplexity(text, en_model, en_tokenizer)
        elif lang == 'zh':
            ppl = compute_perplexity(text, zh_model, zh_tokenizer)
        elif lang == 'el':
            ppl = compute_perplexity(text, el_model, el_tokenizer)
        else:
            ppl = None
    else:
        ppl = None

    res['PPL'] = ppl
    results.append(res)
      
results_df = pd.DataFrame(results)
results_df.to_csv('perplexity.csv')



















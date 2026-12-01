# 1. packages
import pandas as pd
import numpy as np
from tqdm import tqdm 

import stanza
import fasttext
import fasttext.util

import skdim
from scipy.spatial import distance
from wordfreq import zipf_frequency

# 2. constants
ft_en = fasttext.load_model('cc.en.300.bin')
ft_zh = fasttext.load_model('cc.zh.300.bin')
ft_el = fasttext.load_model('cc.el.300.bin')

en_nlp = stanza.Pipeline(lang='en', processors='tokenize,pos')
zh_nlp = stanza.Pipeline(lang='zh', processors='tokenize,pos')
el_nlp = stanza.Pipeline(lang='el', processors='tokenize,pos')

# 3. functions
def consecK(embeddings, k):
    
    assert (k >= 1)
    
    # k order sem sim
    consecs_k = []
    for i in range(len(embeddings)-k):
        embed1 = embeddings[i]
        embed2 = embeddings[i+k]
        consec_k = 1 - distance.cosine(embed1, embed2)
        consecs_k.append(consec_k)
    
    return np.array(consecs_k)

def global_similarity(embeddings):

    sem_sim = 1 - distance.cdist(embeddings, embeddings, metric='cosine')
    mean_g = sem_sim[np.tril_indices(sem_sim.shape[0], k=-1)]
        
    return mean_g
       
def centroid_stat(embeddings):
    
    centroid = np.mean(embeddings, axis=0)
    
    stat_cent_sims = []
    for i in range(len(embeddings)):
        embed = embeddings[i]
        stat_cent_sim = 1 - distance.cosine(embed, centroid)
        stat_cent_sims.append(stat_cent_sim)
    
    return np.array(stat_cent_sims)
    
def centroid_cuml(embeddings):

    cuml_cent_sims = []
    for i in range(1, len(embeddings)):
        embed = embeddings[i]
        centroid = np.mean(embeddings[:i, :], axis=0)
        cuml_cent_sim = 1 - distance.cosine(embed, centroid)
        cuml_cent_sims.append(cuml_cent_sim)
    
    return np.array(cuml_cent_sims)


def compute_semantic_features(nlp, ft, lang, text):
    
    # process sentences
    doc = nlp(text)
    tokens = [word.text for sent in doc.sentences for word in sent.words 
             if word.upos in ['NOUN', 'VERB', 'ADJ']]
    
    if len(tokens) <= 2:
        return {
            'MeanK1': 0, 'VarK1': 0,
            'MeanK2': 0, 'VarK2': 0,
            'MeanK5': 0, 'VarK5': 0,
            'MeanStat': 0, 'VarStat': 0,
            'MeanCuml': 0, 'VarCuml': 0,
            'MeanG': 0, 'VarG': 0, 'IDim': 0,
        }
    

    # embeddings
    ft_embeds = np.array([ft.get_word_vector(token) for token in tokens])
    ft_embeds = ft_embeds[~np.all(ft_embeds==0, axis=1)]

    # variables
    features_dict = {
        'MeanK1': np.nanmean(consecK(ft_embeds, 1)),
        'VarK1': np.nanvar(consecK(ft_embeds, 1)),
        'MeanK2': np.nanmean(consecK(ft_embeds, 2)),
        'VarK2': np.nanvar(consecK(ft_embeds, 2)),
        'MeanK5': np.nanmean(consecK(ft_embeds, 5)),
        'VarK5': np.nanvar(consecK(ft_embeds, 5)),
        'MeanStat': np.nanmean(centroid_stat(ft_embeds)), 
        'VarStat': np.nanvar(centroid_stat(ft_embeds)), 
        'MeanCuml': np.nanmean(centroid_cuml(ft_embeds)), 
        'VarCuml': np.nanvar(centroid_cuml(ft_embeds)),
        'MeanG': np.nanmean(global_similarity(ft_embeds)),
        'VarG': np.nanvar(global_similarity(ft_embeds)),
        }

    # ID
    intrinsic_dim = skdim.id.MLE().fit(np.corrcoef(ft_embeds.T)).dimension_ 
    features_dict['IDim'] = intrinsic_dim

    # frequency 
    freq = np.mean([zipf_frequency(token, lang) for token in tokens])
    features_dict['Freq'] = freq
    
    return features_dict


# 4. commands
data = pd.read_csv('data_all.csv')

results = []
for _, row in tqdm(data.iterrows(), total=len(data)):
    res = dict(row[['Audio/text', 'PAR', 'Task', 'Age', 'Sex', 'DX', 'MMSE', 'Language']])
    
    lang = res['Language']
    text = row['Text']

    if isinstance(text, str) and len(text.strip()) > 0:
        if lang == 'en':
            nlp = en_nlp
            ft = ft_en
        elif lang == 'zh':
            nlp = zh_nlp
            ft = ft_zh
        elif lang == 'el':
            nlp = el_nlp
            ft = ft_el
    
    sem_feats = compute_semantic_features(nlp, ft, lang, text) 
    res.update(sem_feats)
    results.append(res)
      
results_df = pd.DataFrame(results)
results_df.to_csv('sem_sim.csv')



















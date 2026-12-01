# 1. packages
import pandas as pd
import numpy as np
from tqdm import tqdm 

import stanza
import lal 

from collections import Counter

# 2. constants
# stanza models
en_nlp = stanza.Pipeline(lang='en')
zh_nlp = stanza.Pipeline(lang='zh')
el_nlp = stanza.Pipeline(lang='el')

dict_nlp = {'en': en_nlp, 'zh': zh_nlp, 'el': el_nlp}

# features
upos = ['ADJ', 'ADP', 'ADV', 'AUX', 'CCONJ', 'DET', 'INTJ', 'NOUN', 'NUM', 
        'PART', 'PRON', 'PROPN', 'PUNCT', 'SCONJ', 'SYM', 'VERB', 'X']
udep = [
    'acl', 'advcl', 'advmod', 'amod', 'appos', 'aux', 'case', 'cc', 'ccomp', 
    'clf', 'compound', 'conj', 'cop', 'csubj', 'dep', 'det', 'discourse', 
    'dislocated', 'expl', 'fixed', 'flat', 'goeswith', 'iobj', 'list', 
    'mark', 'nmod', 'nsubj', 'nummod', 'obj', 'obl', 'orphan', 'parataxis', 
    'punct', 'reparandum', 'root', 'vocative', 'xcomp'
]

utense = ['Fut', 'Imp', 'Past', 'Pqp', 'Pres']
uaspect = ['Hab', 'Imp', 'Iter', 'Perf', 'Prog', 'Prosp']
umood = ['Ind', 'Imp', 'Sub', 'Cnd']

# 3. functions
def compute_syntac_features(nlp, text):
    
    doc = nlp(text)
    
    # intialize calculator 
    token_count = 0   
    types = set()
    upos_counter = Counter()
    deprel_counter = Counter()
    feats_counter = Counter()
    sentence_lens = []
    mdd_list = []
    omega_list = []

    for sent in doc.sentences:
        words = sent.words
        token_count += len(words)
        sentence_lens.append(len(words))
        types.update([w.text.lower() for w in words])
        upos_counter.update([w.upos for w in words])
        deprel_counter.update([w.deprel for w in words])
        
        # extract features
        for w in words:
            if w.feats:
                for f in w.feats.split('|'):
                    feats_counter[f] += 1

        # MDD, MHD, Omega
        head_vector = [w.head for w in words]
        rt = lal.graphs.from_head_vector_to_rooted_tree(head_vector)

        D_r = lal.properties.exp_sum_edge_lengths(rt)
        D_m, _ = lal.linarr.min_sum_edge_lengths(rt)
        D = lal.linarr.sum_edge_lengths(rt)
        Omega = np.nan if D_r == D_m else (D_r - D)/(D_r - D_m)

        mdd = D / len(head_vector)
        mdd_list.append(mdd)
        omega_list.append(Omega)

    # word count and TTR
    sentence_count = len(doc.sentences)
    ttr = len(types) / token_count if token_count else 0

    # make dictionary 
    features_dict = {
        'WordNum': token_count,
        'Sent_Num': sentence_count,
        'WordTTR': ttr,
        'Dep_MDD': np.mean(mdd_list),
        'Dep_Omega': np.nanmean(omega_list)
    }

    # POS
    for tag in upos:
        features_dict[f'{tag}_PosR'] = upos_counter[tag] / token_count if token_count else 0

    # dep rel 
    total_dep = sum(deprel_counter.values())
    for rel in udep:
        features_dict[f'{rel}_DepR'] = deprel_counter[rel] / total_dep if total_dep else 0

    # Tense, Aspect, Mood, Person, Gender, Number, Definite
    def add_feat_ratio(taglist, prefix):
        for tag in taglist:
            count = sum(v for k, v in feats_counter.items() if k.startswith(f"{prefix}={tag}"))
            features_dict[f'{tag}_{prefix}R'] = count / token_count if token_count else 0

    add_feat_ratio(utense, 'Tense')
    add_feat_ratio(uaspect, 'Aspect')
    add_feat_ratio(umood, 'Mood')
    add_feat_ratio(['1', '2', '3'], 'Person')
    add_feat_ratio(['Masc', 'Fem'], 'Gender')
    add_feat_ratio(['Sing', 'Plur'], 'Number')
    add_feat_ratio(['Definite', 'Indefinite'], 'Definite')

    # negation 
    neg_count = sum(v for k, v in feats_counter.items() if 'Pol=Neg' in k)
    features_dict['Negation'] = neg_count / token_count if token_count else 0
    
    return features_dict


# 4. commands
data = pd.read_csv('data_all.csv')

results = []
for _, row in tqdm(data.iterrows(), total=len(data)):
    res = dict(row[['Audio/text', 'PAR', 'Task', 'Age', 'Sex', 'DX', 'MMSE', 'Language']])
    nlp = dict_nlp[res['Language']]
    syntax_feats = compute_syntac_features(nlp, row.Text)
    res.update(syntax_feats)
    results.append(res)
      
results_df = pd.DataFrame(results)
results_df.to_csv('syntactic_features.csv')



















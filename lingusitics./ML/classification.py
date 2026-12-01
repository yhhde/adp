# 1. packages
import numpy as np
import pandas as pd
from tqdm import tqdm

from sklearn import ensemble
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing  import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectFdr, f_classif

import shap

import pingouin as pg
import scikit_posthocs as sp

import seaborn as sns
sns.set(style="whitegrid")
from matplotlib import pyplot as plt

import warnings 
warnings.filterwarnings('ignore')

# 2. consonants
llm = ['Coherence', 'Content', 'Tangentiality', 'EmptySpeech', 'CompensatoryStrategies', 'ReducedSpeechEpisodicity']

syn = ['WordCount', 'WordTTR', 'ADJ_PosR', 'ADP_PosR', 'ADV_PosR', 'AUX_PosR', 
       'CCONJ_PosR', 'DET_PosR', 'INTJ_PosR', 'NOUN_PosR', 'NUM_PosR', 
       'PART_PosR', 'PRON_PosR', 'PROPN_PosR', 'SCONJ_PosR', 'VERB_PosR', 
       
       'Past_TenseR', 'Pres_TenseR', 'Ind_MoodR', '1_PersonR', '2_PersonR', '3_PersonR', 
       
       'Dep_MDD', 'Dep_Omega',]
       
sem = ['PPL', 'MeanK1', 'VarK1', 'MeanK2', 'VarK2', 'MeanK5',
       'VarK5', 'MeanStat', 'VarStat', 'MeanCuml', 'VarCuml', 'MeanG', 'VarG',
       'IDim', 'Freq']

# 3. functions
def compute_result(feats, param_grid, clf, feat_name, shaps=False):
    
    print(f'>>> {feat_name}')
    
    # tran and test data 
    X_train, y_train = train[feats], train['DX']
    X_test, y_test = test[feats], test['DX']
    
    # pipeline
    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value=0)), 
        ('scaler', StandardScaler()),
        ('feature_selection', SelectFdr(score_func=f_classif, alpha=0.05)),
        ('classification', GridSearchCV(
            clf, param_grid, cv=5, scoring='f1_macro', n_jobs=-1)
            )     
    ])

    # train and test
    pipeline.fit(X_train, y_train)
    y_test_pred = pipeline.predict(X_test)
    
    f1_per_class = f1_score(y_test, y_test_pred, average=None, labels=[0, 1, 2])
    
    # performance scores
    result = {
        'Feat': feat_name,
        'Accuracy': accuracy_score(y_test, y_test_pred),
        'Precision_macro': precision_score(y_test, y_test_pred, average='macro'),
        'Recall_macro': recall_score(y_test, y_test_pred, average='macro'),
        'F1_macro': f1_score(y_test, y_test_pred, average='macro'),
        'F1_NC': f1_per_class[0], 
        'F1_MCI': f1_per_class[1],  
        'F1_pAD': f1_per_class[2], 
        }
    
    imp_df = None
    
    if shaps:
        # shap values
        clf_best = pipeline.named_steps['classification'].best_estimator_

        imputer = pipeline.named_steps['imputer']
        scaler = pipeline.named_steps['scaler']
        selector = pipeline.named_steps['feature_selection']
        X_test_imp = imputer.transform(X_test)
        X_test_scaled = scaler.transform(X_test_imp)
        X_test_selected = selector.transform(X_test_scaled)
        
        mask = selector.get_support()
        selected_feats = X_train.columns[mask].tolist()
        
        # shap explainer
        explainer = shap.Explainer(clf_best.predict, X_test_selected)
        shap_values = explainer(X_test_selected)
        shap_mean = np.abs(shap_values.values).mean(axis=0)
        imp_df = pd.DataFrame({'Feature': selected_feats, 'SHAP_mean': shap_mean})
        
    
    return pd.DataFrame(result, index=[0]), imp_df



# 4.commands
data = pd.read_csv('linguistics.csv')
data.DX = data.DX.map({'NC': 0, 'MCI': 1, 'pAD': 2})
data['WordCount'] = data['WordNum'] / data['Sent_Num']

# split data 
train = data[data['set']=='train']
test = data[data['set']=='test']

# parameters
clf = ensemble.GradientBoostingClassifier(random_state=42)
param = {
    'n_estimators': [5, 10, 15, 50, 100],
    'learning_rate': [0.01, 0.1, 0.5],
    'max_depth': [3, 5, 10]
}

# shap on gbdt
syn_perf, _ = compute_result(syn, param, clf, 'Syntax', shaps=False)
sem_perf, _ = compute_result(sem, param, clf, 'Semantic', shaps=False)
llm_perf, _ = compute_result(llm, param, clf, 'LLM', shaps=False)
syn_sem_perf, _ = compute_result(syn+sem, param, clf, 'SynSem', shaps=False)
sem_full_perf, _ = compute_result(sem+llm, param, clf, 'SemLLM', shaps=False)
syn_full_perf, _ = compute_result(syn+llm, param, clf, 'SynLLM', shaps=False)
full_perf, full_impt = compute_result(llm+sem+syn, param, clf, 'Full', shaps=True)

perfs = pd.concat([syn_perf, sem_perf, llm_perf, sem_full_perf, syn_full_perf, full_perf])

perfs.to_csv('performance.csv', index=False)

# visualize
fig, axs = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

sns.barplot(ax=axs[0], data=perfs, x="Feat", y="F1_macro")
axs[0].set_title("(A) Macro F1 scores")
axs[0].set_ylabel("Score")
axs[0].set_ylim(0, 0.7)

f1_long = perfs.melt(id_vars="Feat", value_vars=["F1_NC", "F1_MCI", "F1_pAD"],
                      var_name="Group", value_name="F1")

sns.lineplot(ax=axs[1], data=f1_long, x="Feat", y="F1", hue="Group", marker="o")
axs[1].set_title("(B) F1 scores by group")

plt.tight_layout()
plt.show()

fig.savefig("f1_comparison.png", dpi=600, bbox_inches='tight')

# SHAP importance 
feat_impt = full_impt.sort_values(by='SHAP_mean', ascending=False).head(5)
feat_impt = dict(zip(feat_impt['Feature'], feat_impt['SHAP_mean']))

# visualization 
for feat_i, feat in enumerate(feat_impt.keys()):
    print()
    print(f'>>> ({chr(feat_i+65)}) {feat}')
    
    # friedman
    rm_results = pg.kruskal(data=data, dv=feat, between='DX')
    print("H test results:")
    print(rm_results.round(4))

    # posthoc siegel
    rm_posthoc = sp.posthoc_dscf(data, val_col=feat, group_col='DX')
    rm_posthoc = rm_posthoc.loc[[0, 1, 2], [0, 1, 2]]
    print(rm_posthoc.round(4))

    # plot
    # get signficance score
    # combinations
    numbers = [0, 1, 2]
    combinations = []
    for dis in range(len(numbers)-1, 0, -1):
        for i in range(len(numbers) - dis):
            combinations.append((numbers[i], numbers[i + dis]))
    significant_combinations =  [[combination, rm_posthoc.values[combination]] 
                                  for combination in combinations]

    # draw boxplot
    fig, ax = plt.subplots(1, figsize=(5, 5))
    bp = sns.boxplot(data=data, x='DX', y=feat, ax=ax, 
                      palette=['#a5dff9', '#ef5285', '#60c5ba'])
    for patch in bp.artists:
        r, g, b, a = patch.get_facecolor()
        patch.set_facecolor((r, g, b, 0.76))
        
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.set_xticklabels(['NC', 'MCI', 'pAD']) 
    
    # Get info about y-axis
    bottom, top = ax.get_ylim()
    yrange = top - bottom

    # Significance bars
    for i, significant_combination in enumerate(significant_combinations):
        # Columns corresponding to the datasets of interest
        x1 = significant_combination[0][0]
        x2 = significant_combination[0][1]
        # What level is this bar among the bars above the plot?
        level = len(significant_combinations) - i
        # Plot the bar
        bar_height = (yrange * 0.08 * level) + top
        bar_tips = bar_height - (yrange * 0.02)
        plt.plot(
            [x1, x1, x2, x2],
            [bar_tips, bar_height, bar_height, bar_tips], lw=1, c='k')
        # Significance level
        p = significant_combination[1]
        if p <= 0.001:
            sig_symbol = '***'
        elif p <= 0.01:
            sig_symbol = '**'
        elif p <= 0.05:
            sig_symbol = '*'
        else:
            sig_symbol = '/'
        text_height = bar_height - (yrange * 0.01)
        plt.text((x1 + x2) * 0.5, text_height, sig_symbol, ha='center', c='k')

    global_annot = f'{feat}: \
H({rm_results.ddof1.values[0]:.0f})={rm_results.H.values[0]:.3f}, \
p={rm_results["p-unc"].values[0]:.3f}\n'
    plt.title(global_annot)
    fig.savefig(f'plots/{feat}_KW_DSCF.png', dpi=400, bbox_inches='tight')





































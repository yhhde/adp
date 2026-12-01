# 1. packages
import pandas as pd
from tqdm import tqdm

from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing  import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectFdr, f_classif

from sklearn import svm, linear_model, tree, ensemble, naive_bayes
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

import warnings 
warnings.filterwarnings('ignore')

# 2. consonants
llm = ['Coherence', 'Content', 'Tangentiality', 'EmptySpeech', 'CompensatoryStrategies', 'ReducedSpeechEpisodicity']

trd = ['WordCount', 'WordTTR', 'ADJ_PosR', 'ADP_PosR', 'ADV_PosR', 'AUX_PosR', 
       'CCONJ_PosR', 'DET_PosR', 'INTJ_PosR', 'NOUN_PosR', 'NUM_PosR', 
       'PART_PosR', 'PRON_PosR', 'PROPN_PosR', 'SCONJ_PosR', 'VERB_PosR', 
       
       'Past_TenseR', 'Pres_TenseR', 'Ind_MoodR', '1_PersonR', '2_PersonR', '3_PersonR', 
       
       'Dep_MDD', 'Dep_Omega', 
       
       'PPL', 'MeanK1', 'VarK1', 'MeanK2', 'VarK2', 'MeanK5',
       'VarK5', 'MeanStat', 'VarStat', 'MeanCuml', 'VarCuml', 'MeanG', 'VarG',
       'IDim', 'Freq']

full = llm + trd

models = ['SVC', 'LogReg', 'NB', 'KNN', 'DT', 'RF', 'ET', 'GBDT', 'Ada', 'XGB', 'LDA']

# 3. functions
def compute_result(feats, param_grid, clf, feat_name):
    
    # tran and test data 
    X_train, y_train = train[feats], train['DX']
    X_test, y_test = test[feats], test['DX']
    
    # pipeline
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('imputer', SimpleImputer(strategy='constant', fill_value=0)), 
        ('feature_selection', SelectFdr(score_func=f_classif, alpha=0.05)),
        ('classification', GridSearchCV(
            clf, param_grid, cv=5, scoring='f1_macro', n_jobs=-1)
            )     
    ])

    # train and test
    pipeline.fit(X_train, y_train)
    y_test_pred = pipeline.predict(X_test)

    result = {
        'Feat': feat_name,
        'Accuracy': accuracy_score(y_test, y_test_pred),
        'Precision': precision_score(y_test, y_test_pred, average='macro'),
        'Recall': recall_score(y_test, y_test_pred, average='macro'),
        'F1': f1_score(y_test, y_test_pred, average='macro'),
        }
    
    return pd.DataFrame(result, index=[0])



# 4.commands
data = pd.read_csv('linguistics.csv')
data.DX = data.DX.map({'NC': 0, 'MCI': 1, 'pAD': 2})
data['WordCount'] = data['WordNum'] / data['Sent_Num']

# split data 
train = data[data['set']=='train']
test = data[data['set']=='test']

# parameters
dict_clfs = dict(zip(models,
    [
        svm.SVC(probability=True),
        linear_model.LogisticRegression(max_iter=1000),
        naive_bayes.GaussianNB(),
        KNeighborsClassifier(),
        tree.DecisionTreeClassifier(),
        ensemble.RandomForestClassifier(random_state=42),
        ensemble.ExtraTreesClassifier(random_state=42),
        ensemble.GradientBoostingClassifier(random_state=42),
        ensemble.AdaBoostClassifier(random_state=42),
        XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42),
        LinearDiscriminantAnalysis(),
    ]
))

dict_clf_params = {
    'SVC': {
        'kernel': ['linear', 'rbf'],
        'C': [0.1, 1, 10],
        'gamma': ['scale', 'auto']
    },
    'LogReg': {
        'C': [0.01, 0.1, 1, 10, 100],
        'penalty': ['l2'],
        'solver': ['lbfgs', 'saga']
    },
    'NB': {},  
    'KNN': {
        'n_neighbors': [3, 5, 7, 9],
        'weights': ['uniform', 'distance'],
        'p': [1, 2]  
    },
    'DT': {
        'max_depth': [3, 5, 10, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'criterion': ['gini', 'entropy']
    },
    'RF': {
        'n_estimators': [5, 10, 50, 100],
        'max_depth': [3, 5, 10, None],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2],
        'criterion': ['gini', 'entropy']
    },
    'ET': {
        'n_estimators': [5, 10, 50, 100],
        'max_depth': [3, 5, 10, None],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2],
        'criterion': ['gini', 'entropy']
    }
    ,
    'GBDT': {
        'n_estimators': [15, 0, 50, 100],
        'learning_rate': [0.01, 0.1, 0.5],
        'max_depth': [3, 5, 10]
    },
    'Ada': {
        'n_estimators': [5, 10, 50, 100],
        'learning_rate': [0.01, 0.1, 0.5]
    },
    'XGB': {
        'n_estimators': [5, 10, 50, 100],
        'learning_rate': [0.01, 0.1, 0.5],
        'max_depth': [3, 5, 10]
    },
    'LDA': {
        'solver': ['svd', 'lsqr', 'eigen'],
        'shrinkage': [None, 'auto']  
    },
}

# run 
perfs = pd.DataFrame()
for model in tqdm(models):
    llm_perf = compute_result(llm, dict_clf_params[model], dict_clfs[model], 'LLM')
    trd_perf = compute_result(trd, dict_clf_params[model], dict_clfs[model], 'CL')
    full_perf = compute_result(full, dict_clf_params[model], dict_clfs[model], 'Full')

    perf = pd.concat([llm_perf, trd_perf, full_perf])
    perf.insert(0, 'Model', model)
    
    perfs = pd.concat([perfs, perf])

perfs.to_csv('ml_sel.csv', index=False)












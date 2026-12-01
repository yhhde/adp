import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_selection import SelectFdr, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


# Constants
SYNTAX = 'WordCount WordTTR ADJ_PosR ADP_PosR ADV_PosR AUX_PosR CCONJ_PosR DET_PosR INTJ_PosR NOUN_PosR NUM_PosR PART_PosR PRON_PosR PROPN_PosR SCONJ_PosR VERB_PosR Past_TenseR Pres_TenseR Ind_MoodR 1_PersonR 2_PersonR 3_PersonR Dep_MDD Dep_Omega'.split()
SEMANTICS = 'PPL MeanK1 VarK1 MeanK2 VarK2 MeanK5 VarK5 MeanStat VarStat MeanCuml VarCuml MeanG VarG IDim Freq'.split()
JUDGES = 'Coherence Content Tangentiality EmptySpeech CompensatoryStrategies ReducedSpeechEpisodicity'.split()
FEATURE_SETS = {'Syntax': SYNTAX, 'Semantic': SEMANTICS, 'LLM': JUDGES, 'SynSem': SYNTAX + SEMANTICS,
                'SemLLM': SEMANTICS + JUDGES, 'SynLLM': SYNTAX + JUDGES, 'Full': SYNTAX + SEMANTICS + JUDGES}
LABELS = ['HC', 'MCI', 'pAD']
EFFECT_FEATURES = ['PPL', 'PRON_PosR', 'WordCount', 'Dep_MDD', 'IDim']
PARAMETERS = {'classifier__n_estimators': [5, 10, 15, 50, 100],
              'classifier__learning_rate': [0.01, 0.1, 0.5], 'classifier__max_depth': [3, 5, 10]}


# Functions
def macro_f1(estimator, features, labels):
    return f1_score(labels, estimator.predict(features), average='macro', labels=LABELS, zero_division=0)

def fit_classifier(train, test, features, jobs):
    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value=0, keep_empty_features=True)),
        ('scaler', StandardScaler()), ('selection', SelectFdr(f_classif, alpha=0.05)),
        ('classifier', GradientBoostingClassifier(random_state=42))
    ])
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    search = GridSearchCV(pipeline, PARAMETERS, cv=cv, scoring=macro_f1, n_jobs=jobs, error_score='raise')
    search.fit(train[features], train.DX, groups=train.PAR)
    return search.predict(test[features]), search.best_score_, search.best_params_

def metrics(test, prediction, labels=LABELS):
    per_class = f1_score(test.DX, prediction, labels=labels, average=None, zero_division=0)
    return {'Recordings': len(test), 'Participants': test.PAR.nunique(), 'Accuracy': accuracy_score(test.DX, prediction),
            'Precision': precision_score(test.DX, prediction, labels=labels, average='macro', zero_division=0),
            'Recall': recall_score(test.DX, prediction, labels=labels, average='macro', zero_division=0),
            'F1': per_class.mean(), **{f'F1_{label}': score for label, score in zip(labels, per_class)}}

def paired_bootstrap(test, predictions, rng, draws=10000):
    # Keep every recording from each sampled participant; preserve language-by-diagnosis strata.
    strata = test[['PAR', 'Language', 'DX']].drop_duplicates()
    if strata.PAR.duplicated().any():
        raise ValueError('A test participant belongs to multiple bootstrap strata.')
    mapping = pd.Categorical(test.PAR, categories=strata.PAR).codes
    index = np.arange(len(strata))
    counts = np.zeros((draws, len(strata)), dtype=int)
    for positions in strata.groupby(['Language', 'DX'], observed=True).indices.values():
        counts[:, index[positions]] = rng.multinomial(len(positions), np.full(len(positions), 1 / len(positions)), size=draws)
    y = test.DX.to_numpy()
    values = {}
    for name, pred in predictions.items():
        f1 = []
        for label in LABELS:
            tp = np.bincount(mapping, weights=(y == label) & (pred == label), minlength=len(strata))
            total = np.bincount(mapping, weights=(y == label).astype(int) + (pred == label), minlength=len(strata))
            f1.append(2 * (counts @ tp) / (counts @ total))
        values[name] = np.mean(f1, axis=0)
    return pd.DataFrame(values)


# Commands
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('project', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.project / 'linguistics/ML/linguistics.csv')
    metadata = pd.read_csv(args.project / 'data_all.csv')
    keys = ['Audio/text', 'PAR', 'Task', 'Age', 'Sex', 'MMSE', 'Language', 'set']
    if not metadata[keys].equals(data[keys]) or not metadata.DX.replace({'ppAD': 'pAD'}).equals(data.DX):
        raise ValueError('Feature and metadata rows do not match.')
    if data.PAR.isna().any() or data.groupby('PAR')['set'].nunique().gt(1).any():
        raise ValueError('Participant identifiers are missing or cross partitions.')
    data['Source'] = metadata.Source
    data['DX'] = data.DX.replace({'NC': 'HC'})
    data['WordCount'] = data.WordNum / data.Sent_Num
    # The archived table stores 2 raised to natural-log loss. Recover conventional perplexity.
    data['PPL'] = np.exp(np.log2(data.PPL))
    features = FEATURE_SETS['Full']
    if np.isinf(data[features].to_numpy()).any():
        raise ValueError('An infinite feature value cannot be imputed as missing.')
    train = data.loc[data['set'].eq('train')]
    test = data.loc[data['set'].eq('test')]
    rng = np.random.default_rng(42)

    coverage = data.assign(MMSE_recorded=data.MMSE.notna()).groupby(['Source', 'Language', 'DX']).agg(
        recordings=('PAR', 'size'), participants=('PAR', 'nunique'), mmse_recordings=('MMSE_recorded', 'sum'))
    coverage.to_csv(args.output / 'corpus_coverage.csv')
    data.groupby(['set', 'Language', 'DX']).PAR.agg(['size', 'nunique']).to_csv(args.output / 'split_distribution.csv')
    data.groupby('set')[features].agg(lambda x: x.isna().sum()).T.to_csv(args.output / 'missing_features.csv')
    mmse = data.dropna(subset=['MMSE']).groupby(['Source', 'Language', 'DX', 'PAR'], as_index=False).MMSE.mean()
    mmse.groupby(['Language', 'DX']).MMSE.agg(['size', 'mean', 'std']).to_csv(args.output / 'mmse_summary.csv')
    common = mmse.loc[mmse.Source.eq('TAUKDIAL') & mmse.DX.isin(['HC', 'MCI']) & mmse.Language.isin(['en', 'zh'])]
    if common.PAR.duplicated().any() or common.groupby(['Language', 'DX']).ngroups != 4:
        raise ValueError('The within-corpus MMSE comparison requires independent participants in all four cells.')
    common.groupby(['Language', 'DX']).MMSE.agg(['size', 'mean', 'std']).to_csv(args.output / 'mmse_taukadial.csv')
    mmse_fit = smf.ols('MMSE ~ C(Language) * C(DX)', data=common).fit(cov_type='HC3')
    mmse_fit.summary2().tables[1].to_csv(args.output / 'mmse_interaction.csv')

    # Exclude the one participant represented under two diagnoses from this descriptive analysis.
    stable = data.loc[data.groupby('PAR').DX.transform('nunique').eq(1)]
    participant_features = stable.groupby(['Language', 'DX', 'PAR'])[EFFECT_FEATURES].median().reset_index()
    effects = []
    for lang, group in participant_features.groupby('Language'):
        for feature in EFFECT_FEATURES:
            hc = group.loc[group.DX.eq('HC'), feature].dropna().to_numpy()
            for dx in ['MCI', 'pAD']:
                cases = group.loc[group.DX.eq(dx), feature].dropna().to_numpy()
                if len(hc) < 2 or len(cases) < 2:
                    continue
                # Cliff's delta is invariant to monotone rescaling within each language.
                differences = np.sign(cases[:, None] - hc[None, :])
                a = rng.multinomial(len(cases), np.full(len(cases), 1 / len(cases)), size=4000)
                b = rng.multinomial(len(hc), np.full(len(hc), 1 / len(hc)), size=4000)
                boot = ((a @ differences) * b).sum(axis=1) / differences.size
                lo, hi = np.quantile(boot, [0.025, 0.975])
                effects.append((lang, feature, dx, len(cases), len(hc), differences.mean(), lo, hi))
    pd.DataFrame(effects, columns=['Language', 'Feature', 'Contrast', 'N_case', 'N_HC', 'Delta', 'Low', 'High']).to_csv(
        args.output / 'feature_effects.csv', index=False)

    performance, transfer, pooled_predictions = [], [], {}
    with threadpool_limits(limits=1):
        for name, columns in FEATURE_SETS.items():
            print(f'Pooled: {name}', flush=True)
            pred, cv_score, params = fit_classifier(train, test, columns, args.jobs)
            pooled_predictions[name] = pred
            performance.append({'Model': name, **metrics(test, pred), 'CV_F1': cv_score, **params})
        pd.DataFrame(performance).to_csv(args.output / 'pooled_performance.csv', index=False)
        for lang in sorted(test.Language.unique()):
            print(f'Leave out: {lang}', flush=True)
            target = test.loc[test.Language.eq(lang)]
            labels = [label for label in LABELS if label in set(target.DX)]
            pred, cv_score, params = fit_classifier(train.loc[train.Language.ne(lang)], target, features, args.jobs)
            pooled = pooled_predictions['Full'][test.Language.eq(lang).to_numpy()]
            for setting, values in [('Pooled', pooled), ('Leave-one-language-out', pred)]:
                transfer.append({'Language': lang, 'Setting': setting, **metrics(target, values, labels)})
        pd.DataFrame(transfer).to_csv(args.output / 'language_transfer.csv', index=False)
        boot = paired_bootstrap(test, pooled_predictions, rng)
        delta = boot['Full'] - boot['SynSem']
        intervals = boot.assign(Full_minus_SynSem=delta).quantile([0.025, 0.975]).T
        intervals.to_csv(args.output / 'feature_bootstrap.csv')

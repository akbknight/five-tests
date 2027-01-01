"""Job title -> numbers -> kind of work, with scikit-learn."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union


def reader(titles):
    """Counts words, pairs of words and pieces of three to five letters. Rare ones weigh more."""
    enough = 1 if titles < 3000 else 2
    return make_union(TfidfVectorizer(ngram_range=(1, 2), min_df=enough, sublinear_tf=True),
                      TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=enough, sublinear_tf=True))


def logistic(titles, C=1.0):
    try:
        model = LogisticRegression(alpha=1 / C, max_iter=400)      # scikit-learn 1.10 renamed the setting
    except TypeError:
        model = LogisticRegression(C=C, max_iter=400)
    return make_pipeline(reader(titles), model)


def forest(titles, seed=0):
    return make_pipeline(reader(titles), RandomForestClassifier(100, random_state=seed, n_jobs=-1))


def fit(model, titles, kinds, weights=None):
    step = model.steps[-1][0]
    return model.fit(titles, kinds, **({f"{step}__sample_weight": weights} if weights is not None else {}))

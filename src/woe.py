import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class WoETransformer(BaseEstimator, TransformerMixin):
    """
    WoE = ln(%iyi / %kötü)  -> yüksek WoE = daha güvenli grup
    IV  = sum((%iyi - %kötü) * WoE)
    y: 1 = kötü, 0 = iyi
    """

    def __init__(self, n_bins=5, min_unique_numeric=10, eps=0.5):
        self.n_bins = n_bins
        self.min_unique_numeric = min_unique_numeric
        self.eps = eps  # sıfıra bölmeyi önleyen düzeltme

    def _bin(self, col, s):
        if col in self.edges_:
            return pd.cut(s, bins=self.edges_[col], include_lowest=True).astype(str)
        return s.astype(str)

    def fit(self, X, y):
        X = pd.DataFrame(X).reset_index(drop=True)
        y = pd.Series(np.asarray(y)).reset_index(drop=True)
        self.columns_ = list(X.columns)
        self.edges_, self.maps_, self.iv_, tables = {}, {}, {}, []

        total_bad = (y == 1).sum()
        total_good = (y == 0).sum()

        for col in self.columns_:
            s = X[col]
            if pd.api.types.is_numeric_dtype(s) and s.nunique() > self.min_unique_numeric:
                qs = np.unique(np.quantile(s, np.linspace(0, 1, self.n_bins + 1)))
                qs[0], qs[-1] = -np.inf, np.inf
                self.edges_[col] = qs

            b = self._bin(col, s)
            df = pd.DataFrame({"bin": b, "y": y})
            g = df.groupby("bin")["y"].agg(bad="sum", n="count")
            g["good"] = g["n"] - g["bad"]
            g["dist_good"] = (g["good"] + self.eps) / (total_good + self.eps)
            g["dist_bad"] = (g["bad"] + self.eps) / (total_bad + self.eps)
            g["woe"] = np.log(g["dist_good"] / g["dist_bad"])
            g["iv"] = (g["dist_good"] - g["dist_bad"]) * g["woe"]
            g["bad_rate"] = g["bad"] / g["n"]

            self.maps_[col] = g["woe"].to_dict()
            self.iv_[col] = g["iv"].sum()
            t = g.reset_index()
            t.insert(0, "feature", col)
            tables.append(t)

        self.woe_table_ = pd.concat(tables, ignore_index=True)
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.columns_).reset_index(drop=True)
        out = pd.DataFrame(index=X.index)
        for col in self.columns_:
            out[col] = self._bin(col, X[col]).map(self.maps_[col]).fillna(0.0)
        return out

    def iv_table(self):
        t = pd.Series(self.iv_, name="IV").sort_values(ascending=False).to_frame()
        t["güç"] = pd.cut(
            t["IV"], [-np.inf, 0.02, 0.1, 0.3, 0.5, np.inf],
            labels=["işe yaramaz", "zayıf", "orta", "güçlü", "şüpheli (çok yüksek)"],
        )
        return t

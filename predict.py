import glob
import json
import os

import numpy as np
import pandas as pd
import torch
import xgboost
from catboost import CatBoostRegressor
from tabdpt import TabDPTRegressor

meta = json.load(open("models/meta.json"))
cats = list(meta["levels"])
torch.set_num_threads(min(4, os.cpu_count()))


def features(df):
    d = df[meta["raw_cols"]].copy()
    d["author_prior_projects"] = d.author_prior_projects.astype(str).map({"0": 0, "1-2": 1, "3-5": 2, "6+": 3})
    d["author_account_age_years"] = d.author_account_age_years.astype(str).map({"<1": 0, "1-2": 1, "3-5": 2, "6+": 3})
    num = [c for c in d.columns if c not in cats]
    d[num] = d[num].astype(float)
    d[cats] = d[cats].fillna("NA").astype(str)

    log = lambda x: np.log1p(x.clip(lower=0))
    days = d.active_commit_days.clip(lower=1)
    d["l_loc"] = log(d.lines_of_code)
    d["l_add"] = log(d.lines_added_total)
    d["l_commits"] = log(d.num_commits)
    d["l_span"] = log(d.project_span_days)
    d["l_days"] = log(d.active_commit_days)
    d["l_assets_mb"] = log(d.asset_size_mb)
    d["l_desc"] = log(d.description_word_count)
    d["loc_per_day"] = d.lines_added_total / days
    d["commits_per_day"] = d.num_commits / days
    d["span_per_day"] = d.active_commit_days / (d.project_span_days + 1)
    d["added_per_commit"] = d.lines_added_total / d.num_commits.clip(lower=1)
    d["max_share"] = d.max_lines_in_one_commit / d.lines_added_total.clip(lower=1)
    d["assets"] = d.num_image_files + d.num_audio_files + d.num_3d_model_files + d.num_font_files
    d["readme_density"] = d.readme_word_count / (d.readme_num_headings + 1)

    for group, medians in meta["group_median"].items():
        for col, med in medians.items():
            d[f"{col}_rel_{group}"] = d[col] - d[group].map(med).fillna(meta["global_median"][col])
    return d[meta["feat_cols"]]


def categorical(x):
    x = x.copy()
    for c in cats:
        levels = meta["levels"][c]
        x[c] = pd.Categorical(x[c].where(x[c].isin(levels)), categories=levels)
    return x


def matrix(x):
    a = categorical(x)
    for c in cats:
        a[c] = a[c].cat.codes.replace(-1, np.nan)
    a = a.astype(float)
    a[meta["log_cols"]] = np.log1p(a[meta["log_cols"]])
    return a.values


def tabdpt(a_train, y, a_test):
    with open("tabdpt.safetensors", "wb") as f:
        for part in sorted(glob.glob("models/tabdpt/*.part*")):
            f.write(open(part, "rb").read())
    med = np.nanmedian(a_train, axis=0)
    a_train = np.where(np.isnan(a_train), med, a_train)
    a_test = np.where(np.isnan(a_test), med, a_test)
    model = TabDPTRegressor(device="cpu", compile=False, verbose=False, model_weight_path="tabdpt.safetensors")
    model.fit(a_train, y)
    return model.predict(a_test, n_ensembles=32, seed=0)


train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
x_train, x_test = features(train), features(test)

dtest = xgboost.DMatrix(categorical(x_test), enable_categorical=True)
xgb_pred = np.mean([xgboost.Booster(model_file=f).predict(dtest) for f in glob.glob("models/xgb/*.ubj")], axis=0)
cb_pred = np.mean([CatBoostRegressor().load_model(f).predict(x_test) for f in glob.glob("models/cb/*.cbm")], axis=0)
dpt_pred = tabdpt(matrix(x_train), np.log1p(train.hours_spent.values), matrix(x_test))

z = 0.333 * xgb_pred + 0.217 * cb_pred + 0.45 * dpt_pred
hours = np.expm1(np.clip(z, np.log1p(0.1), np.log1p(140.7)))
pd.DataFrame({"project_id": test.project_id, "hours_spent": hours.round(4)}).to_csv("predictions.csv", index=False)

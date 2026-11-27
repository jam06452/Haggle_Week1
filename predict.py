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


def activity_features(x):
    base = x.loc[:, [c for c in x if "_rel_" not in c]]
    lines = (base.num_source_files * base.avg_file_length).round().fillna(0)
    churn = base.lines_added_total + base.lines_deleted_total
    commits = base.num_commits
    days = base.active_commit_days.replace(0, np.nan)
    authors = base.num_commit_authors.replace(0, np.nan)
    typical_churn = base.median_lines_per_commit * commits
    return base.assign(
        source_lines=lines,
        comment_lines=(lines * base.comment_line_ratio).round(),
        primary_lines=(lines * base.pct_primary_language).round(),
        small_file_lines=lines / (1 + base.num_directories),
        tracked_retention=np.log1p(lines) - np.log1p(base.lines_added_total),
        post_bulk_churn=(churn - base.max_lines_in_one_commit).clip(lower=0),
        post_first_additions=(base.lines_added_total - base.lines_added_total * base.pct_code_in_first_commit).clip(lower=0),
        weekend_count=(commits * base.pct_commits_weekend).round(),
        late_count=(commits * base.pct_commits_late_night).round(),
        descriptive_count=(commits * (1 - base.pct_generic_commit_msgs)).round(),
        source_churn=churn / (lines + 100),
        typical_churn=typical_churn,
        typical_churn_ratio=typical_churn / (100 + churn),
        churn_per_author=churn / authors,
        days_per_author=base.active_commit_days / authors,
        non_merge_commits=(commits - base.num_merge_commits).clip(lower=0),
        repo_age_per_day=(base.project_span_days + 1) / days,
        assets_per_file=base.assets / (1 + base.num_source_files),
        tracked_code_per_day=lines / days,
    )


def matrix(x):
    a = categorical(x)
    for c in cats:
        a[c] = a[c].cat.codes.replace(-1, np.nan)
    a = a.astype(float)
    logs = [c for c in meta["log_cols"] if c in a]
    a[logs] = np.log1p(a[logs])
    return a.values


def tabdpt(x_train, y, x_test, run):
    if run.get("encoding") == "onehot":
        from sklearn.preprocessing import OneHotEncoder
        encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)
        train_num = x_train[run["cols"]].copy()
        test_num = x_test[run["cols"]].copy()
        logs = [c for c in run["cols"] if c in meta["log_cols"]]
        train_num[logs] = np.log1p(train_num[logs])
        test_num[logs] = np.log1p(test_num[logs].clip(lower=0))
        a_train = np.column_stack([train_num, encoder.fit_transform(x_train[cats])])
        a_test = np.column_stack([test_num, encoder.transform(x_test[cats])])
    else:
        a_train, a_test = matrix(x_train[run["cols"]]), matrix(x_test[run["cols"]])
    if not run["missing"]:
        med = np.nanmedian(a_train, axis=0)
        a_train = np.where(np.isnan(a_train), med, a_train)
        a_test = np.where(np.isnan(a_test), med, a_test)
    model = TabDPTRegressor(device="cpu", compile=False, verbose=False, model_weight_path="tabdpt.safetensors",
                            missing_indicators=run["missing"])
    model.fit(a_train, y)
    return model.predict(a_test, n_ensembles=run["members"], seed=0)


train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
x_train, x_test = features(train), features(test)
y = np.log1p(train.hours_spent.values)

with open("tabdpt.safetensors", "wb") as f:
    for part in sorted(glob.glob("models/tabdpt/*.part*")):
        f.write(open(part, "rb").read())

dtest = xgboost.DMatrix(categorical(x_test), enable_categorical=True)
xgb_pred = np.mean([xgboost.Booster(model_file=f).predict(dtest) for f in glob.glob("models/xgb/*.ubj")], axis=0)
cb_pred = np.mean([CatBoostRegressor().load_model(f).predict(x_test) for f in glob.glob("models/cb/*.cbm")], axis=0)

z = meta["weights"]["xgb"] * xgb_pred + meta["weights"]["cb"] * cb_pred
for run in meta["tabdpt"]:
    z += run["weight"] * tabdpt(x_train, y, x_test, run)
if meta.get("activity_weight", 0):
    booster = xgboost.Booster(model_file="models/activity.ubj")
    inputs = xgboost.DMatrix(categorical(activity_features(x_test)), enable_categorical=True)
    w = meta["activity_weight"]
    z = (1 - w) * z + w * booster.predict(inputs)
hours = np.expm1(np.clip(z, np.log1p(0.1), np.log1p(140.7)))
pd.DataFrame({"project_id": test.project_id, "hours_spent": hours.round(4)}).to_csv("predictions.csv", index=False)

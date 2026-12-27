# -*- coding: utf-8 -*-
"""
数据库大作业的小改编：给“社团-学生”数据库加上机器学习

原来的数据库大作业（Access，实验一 + 实验三）有三张表：
    学生(学号, 姓名, 性别, 出生日期)                       6 行
    社团(编号, 名称, 活动地点, 负责人编号)                 3 行
    参加社团(社团号, 学号, 加入时间)                       8 行
和 10 个 SQL 查询。

学完机器学习以后，在不动原来三张表和 10 个查询的前提下，做了这几件事：
  1. 把三张表原样搬进 SQLite（同样的主键、联合主键、外键、CHECK、级联）；
  2. 照原来的表结构补了 300 个模拟学生和 3 个新社团，并加了一张“数据划分”表；
  3. 加了两张表：模型记录（模型编号、名称、特征、样本数、准确率、备注）、
     预测结果（学号 + 模型编号、预测标签“活跃/一般”、得分）；
  4. 加了一个视图 v_学生特征：用 SQL 从原表算出年龄、参加社团数、首次加入月份、
     第一个社团这些特征（刘洋出生日期为空，年龄就是 NULL）；
  5. 做了一个很小的 K-means（原来 6 个真实学生，k=2）和一个很小的决策树
     （300 个模拟学生，预测“活跃”，即参加社团数 >= 2）；
  6. 把两个模型的结果写回数据库，再用 SQL 查询、复核。

运行（在 club_db_ml 目录下）：
    D:\\miniforge3\\envs\\ml-labs\\python.exe club_db_ml.py

产物（都在本目录）：
    club_ml.db        SQLite 数据库
    schema.sql        建表 / 视图语句
    queries.sql       实验用到的 SQL 查询
    results.md        所有 SQL 查询结果 + 决策树规则
    results.json      结构化结果
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "club_ml.db"
SCHEMA_PATH = BASE_DIR / "schema.sql"
QUERIES_PATH = BASE_DIR / "queries.sql"
RESULTS_MD_PATH = BASE_DIR / "results.md"
RESULTS_JSON_PATH = BASE_DIR / "results.json"
FIG_DIR = BASE_DIR / "figures"

TODAY = "2026-12-27"  # 计算年龄用的固定日期，保证结果可复现（与数据库实验时的年份 2026 一致）

# ---------------------------------------------------------------------------
# 0. 原数据库大作业里的真实数据（来自实验报告“表 5 / 表 6 / 表 7”）
# ---------------------------------------------------------------------------
REAL_STUDENTS = [
    ("2021001", "张丽", "女", "1990-05-12"),
    ("2021002", "王强", "男", "1993-11-03"),
    ("2021003", "李娜", "女", "2004-03-15"),
    ("2021004", "张伟", "男", "2004-08-20"),
    ("2021005", "刘洋", "男", None),
    ("2021006", "陈静", "女", "2005-01-10"),
]
REAL_CLUBS = [
    ("S001", "篮球社", "东区篮球场", "2021001"),
    ("S002", "文学社", "图书馆302", "2021003"),
    ("S003", "计算机协会", "实验楼A401", "2021004"),
]
REAL_PARTICIPATION = [
    ("S001", "2021001", "2021-09-10"),
    ("S001", "2021002", "2021-09-12"),
    ("S001", "2021003", "2022-03-01"),
    ("S002", "2021003", "2021-10-01"),
    ("S002", "2021004", "2022-09-15"),
    ("S002", "2021006", "2021-10-08"),
    ("S003", "2021004", "2021-09-20"),
    ("S003", "2021005", "2021-11-05"),
]

# 300 个模拟学生用的社团：原来的 3 个 + 补的 3 个
ALL_CLUBS = ["S001", "S002", "S003", "S004", "S005", "S006"]
NEW_CLUBS = [
    ("S004", "羽毛球社", "体育馆"),
    ("S005", "摄影社", "艺术楼展厅"),
    ("S006", "志愿者协会", "学生活动中心"),
]
SIM_START = 2021101  # 模拟学生学号 2021101 ~ 2021400，和原来的 2021001~2021006 不冲突
N_SIM = 300
REAL_RANGE = ("2021001", "2021006")
SIM_RANGE = ("2021101", "2021400")

CLUB_NAME = {c[0]: c[1] for c in REAL_CLUBS + NEW_CLUBS}


# ---------------------------------------------------------------------------
# 1. 模拟 300 个学生（论文里会写明：模拟数据，只为演示流程）
# ---------------------------------------------------------------------------
def simulate_students():
    """生成 300 个模拟学生的学生表、参加社团表数据。

    造数据的规律（故意写得很简单）：
      - 每个学生先加入 1 个社团；
      - 开学季（9、10 月）加入、并且是女生、或者第一个社团是文学社/计算机协会的，
        更可能再加入一个社团（约 5% 的随机翻转）；
      - “活跃” = 参加社团数 >= 2。
    前 7 次抽样是决定规律的，随机种子 0；姓名、日期等细节用另一个种子 1。
    """
    rng = np.random.default_rng(0)
    N = N_SIM
    female = rng.choice([True, False], size=N, p=[0.5, 0.5])
    age = 2026 - rng.integers(2003, 2006, size=N)
    first_club = rng.choice(ALL_CLUBS, size=N, p=[0.24, 0.2, 0.16, 0.14, 0.14, 0.12])
    early = rng.random(N) < 0.55
    first_month = np.where(early, rng.integers(9, 11, size=N), rng.choice([3, 4, 11, 12], size=N))
    good = np.isin(first_club, ["S002", "S003"])
    label = (early & (female | good)) ^ (rng.random(N) < 0.05)
    count = np.where(label, rng.choice([2, 3], size=N, p=[0.85, 0.15]), 1)

    rng2 = np.random.default_rng(1)
    surnames = list("赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许")
    given_names = [
        "子涵", "雨轩", "浩然", "欣怡", "梓萱", "思远", "嘉怡", "宇航", "诗涵", "俊杰",
        "梦琪", "博文", "静怡", "明轩", "可馨", "天佑", "佳琪", "一鸣", "雅静", "泽宇",
    ]
    club_p = np.array([0.24, 0.2, 0.16, 0.14, 0.14, 0.12])

    students, participation = [], []
    for i in range(N):
        sid = str(SIM_START + i)
        name = surnames[rng2.integers(len(surnames))] + given_names[rng2.integers(len(given_names))]
        sex = "女" if female[i] else "男"
        month, day = int(rng2.integers(1, 13)), int(rng2.integers(1, 29))
        bday = f"{2026 - int(age[i]):04d}-{month:02d}-{day:02d}"
        students.append((sid, name, sex, bday))

        # 第一次加入
        year = 2021 if first_month[i] >= 9 else 2022
        d = f"{year}-{int(first_month[i]):02d}-{int(rng2.integers(1, 29)):02d}"
        participation.append((first_club[i], sid, d))
        chosen = [ALL_CLUBS.index(first_club[i])]

        # 第二次加入：2022 年 9–12 月
        if count[i] >= 2:
            p = club_p.copy()
            p[chosen] = 0
            p = p / p.sum()
            second = int(rng2.choice(6, p=p))
            chosen.append(second)
            d = f"2022-{int(rng2.integers(9, 13)):02d}-{int(rng2.integers(1, 29)):02d}"
            participation.append((ALL_CLUBS[second], sid, d))

        # 第三次加入：2023 年 3 月或 9 月
        if count[i] >= 3:
            p = club_p.copy()
            p[chosen] = 0
            p = p / p.sum()
            third = int(rng2.choice(6, p=p))
            chosen.append(third)
            m = int(rng2.choice([3, 9]))
            d = f"2023-{m:02d}-{int(rng2.integers(1, 29)):02d}"
            participation.append((ALL_CLUBS[third], sid, d))

    # 新社团的负责人：取第一个加入该社团的模拟学生
    leaders = {}
    for club in ["S004", "S005", "S006"]:
        for club_id, sid, _ in participation:
            if club_id == club:
                leaders[club] = sid
                break
    new_clubs = [(cid, cname, place, leaders[cid]) for cid, cname, place in NEW_CLUBS]

    meta = {
        "n_students": int(N),
        "n_active": int((count >= 2).sum()),
        "active_rate": float((count >= 2).mean()),
        "n_records": int(count.sum()),
        "count_1": int((count == 1).sum()),
        "count_2": int((count == 2).sum()),
        "count_3": int((count == 3).sum()),
    }
    return students, new_clubs, participation, meta


# ---------------------------------------------------------------------------
# 2. 建库
# ---------------------------------------------------------------------------
def schema_sql() -> str:
    return f"""-- 数据库大作业的小改编：“社团-学生”数据库 + 机器学习
-- SQLite；由 club_db_ml.py 生成

PRAGMA foreign_keys = ON;

-- ---------- 原来的三张表（与 Access 实验一相同的关系） ----------
CREATE TABLE 学生 (
    学号     TEXT PRIMARY KEY,
    姓名     TEXT NOT NULL,
    性别     TEXT NOT NULL CHECK (性别 IN ('男', '女')),
    出生日期 TEXT
);

CREATE TABLE 社团 (
    编号       TEXT PRIMARY KEY,
    名称       TEXT NOT NULL UNIQUE,
    活动地点   TEXT NOT NULL,
    负责人编号 TEXT REFERENCES 学生(学号)
);

CREATE TABLE 参加社团 (
    社团号   TEXT NOT NULL REFERENCES 社团(编号) ON UPDATE CASCADE ON DELETE CASCADE,
    学号     TEXT NOT NULL REFERENCES 学生(学号) ON UPDATE CASCADE ON DELETE CASCADE,
    加入时间 TEXT NOT NULL,
    PRIMARY KEY (社团号, 学号)
);

-- ---------- 学完机器学习以后加的三张表 ----------
-- 模型记录：一次训练一行
CREATE TABLE 模型记录 (
    模型编号     TEXT PRIMARY KEY,
    模型名称     TEXT NOT NULL,
    用到的特征   TEXT NOT NULL,
    训练样本数   INTEGER,
    测试样本数   INTEGER,
    测试集准确率 REAL CHECK (测试集准确率 IS NULL OR (测试集准确率 BETWEEN 0 AND 1)),
    备注         TEXT
);

-- 预测结果：一行 = 某个模型对某个学生的判断
CREATE TABLE 预测结果 (
    学号     TEXT NOT NULL REFERENCES 学生(学号),
    模型编号 TEXT NOT NULL REFERENCES 模型记录(模型编号),
    预测标签 TEXT NOT NULL CHECK (预测标签 IN ('活跃', '一般')),
    得分     REAL NOT NULL CHECK (得分 BETWEEN 0 AND 1),
    PRIMARY KEY (学号, 模型编号)
);

-- 数据划分：300 个模拟学生里，谁用来训练、谁用来测试
CREATE TABLE 数据划分 (
    学号 TEXT PRIMARY KEY REFERENCES 学生(学号),
    划分 TEXT NOT NULL CHECK (划分 IN ('训练', '测试'))
);

-- ---------- 一个视图：用 SQL 把原来的表算成特征 ----------
-- 年龄 = 2026 - 出生年份；刘洋出生日期为空，年龄就是 NULL
CREATE VIEW v_学生特征 AS
SELECT s.学号,
       s.姓名,
       s.性别,
       CAST(strftime('%Y', '{TODAY}') AS INTEGER) - CAST(strftime('%Y', s.出生日期) AS INTEGER) AS 年龄,
       COALESCE(a.参加社团数, 0) AS 参加社团数,
       a.首次加入时间,
       CAST(strftime('%m', a.首次加入时间) AS INTEGER) AS 首次加入月份,
       a.第一个社团
FROM 学生 AS s
LEFT JOIN (
    SELECT 学号,
           COUNT(*) AS 参加社团数,
           MIN(加入时间) AS 首次加入时间,
           (SELECT g.社团号 FROM 参加社团 AS g
             WHERE g.学号 = a.学号
             ORDER BY g.加入时间, g.社团号
             LIMIT 1) AS 第一个社团
    FROM 参加社团 AS a
    GROUP BY 学号
) AS a ON a.学号 = s.学号;
"""


def df_to_md(df: pd.DataFrame) -> str:
    if df.empty:
        return "（空）\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def main():
    if DB_PATH.exists():
        DB_PATH.unlink()

    # ---- 2.1 造数据 + 建库 ----
    sim_students, new_clubs, sim_participation, sim_meta = simulate_students()

    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(schema_sql())
    SCHEMA_PATH.write_text(schema_sql(), encoding="utf-8")

    con.executemany("INSERT INTO 学生 VALUES (?, ?, ?, ?)", REAL_STUDENTS + sim_students)
    con.executemany("INSERT INTO 社团 VALUES (?, ?, ?, ?)", REAL_CLUBS + new_clubs)
    con.executemany("INSERT INTO 参加社团 VALUES (?, ?, ?)", REAL_PARTICIPATION + sim_participation)
    con.commit()

    print("== 数据 ==")
    print("模拟学生 %d 人，其中活跃 %d 人（%.1f%%），参加记录 %d 条" % (
        sim_meta["n_students"], sim_meta["n_active"], sim_meta["active_rate"] * 100, sim_meta["n_records"]))

    # ---- 2.2 K-means：原来 6 个真实学生 ----
    real_feat = pd.read_sql_query(
        f"SELECT 学号, 姓名, 参加社团数 FROM v_学生特征 "
        f"WHERE 学号 BETWEEN '{REAL_RANGE[0]}' AND '{REAL_RANGE[1]}' ORDER BY 学号", con)
    X_km = StandardScaler().fit_transform(real_feat[["参加社团数"]].values.astype(float))
    km = KMeans(n_clusters=2, random_state=0, n_init=10).fit(X_km)
    # 中心值大的那一簇叫“活跃”，另一簇叫“一般”
    center_clubs = {}
    for c in [0, 1]:
        center_clubs[c] = real_feat.loc[km.labels_ == c, "参加社团数"].mean()
    active_cluster = max(center_clubs, key=center_clubs.get)
    km_label = ["活跃" if c == active_cluster else "一般" for c in km.labels_]
    km_score = np.minimum(real_feat["参加社团数"].values / 2.0, 1.0)

    con.execute(
        "INSERT INTO 模型记录 VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("K01", "K-means（k=2）", "参加社团数", len(real_feat), None, None,
         "无监督聚类；得分 = 参加社团数 ÷ 2（封顶 1）；只用了原来 6 个真实学生"))
    con.executemany(
        "INSERT INTO 预测结果 VALUES (?, ?, ?, ?)",
        [(sid, "K01", lab, float(sc)) for sid, lab, sc in
         zip(real_feat["学号"], km_label, km_score)])

    # ---- 2.3 决策树：300 个模拟学生 ----
    sim_feat = pd.read_sql_query(
        f"SELECT 学号, 性别, 年龄, 首次加入月份, 第一个社团, 参加社团数 FROM v_学生特征 "
        f"WHERE 学号 BETWEEN '{SIM_RANGE[0]}' AND '{SIM_RANGE[1]}' ORDER BY 学号", con)
    feature_cols = ["是否女生", "年龄", "首次加入月份"] + [f"首个社团={CLUB_NAME[c]}" for c in ALL_CLUBS]
    X = pd.DataFrame({
        "是否女生": (sim_feat["性别"] == "女").astype(int).values,
        "年龄": sim_feat["年龄"].astype(float).values,
        "首次加入月份": sim_feat["首次加入月份"].astype(float).values,
    })
    for c in ALL_CLUBS:
        X[f"首个社团={CLUB_NAME[c]}"] = (sim_feat["第一个社团"] == c).astype(int).values
    y = (sim_feat["参加社团数"].values >= 2).astype(int)

    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
        X, y, np.arange(len(X)), test_size=0.3, stratify=y, random_state=0)
    tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=8, random_state=0)
    tree.fit(X_tr, y_tr)
    train_acc = float(tree.score(X_tr, y_tr))
    test_acc = float(tree.score(X_te, y_te))
    test_correct = int(round(test_acc * len(y_te)))
    baseline_acc = float(max(y_te.mean(), 1 - y_te.mean()))
    baseline_correct = int(round(baseline_acc * len(y_te)))
    print("== 决策树（模拟 300 人）==")
    print("训练 %d / 测试 %d；训练集准确率 %.4f，测试集准确率 %.4f（%d/%d），多数类基线 %.4f（%d/%d）" % (
        len(X_tr), len(X_te), train_acc, test_acc, test_correct, len(y_te),
        baseline_acc, baseline_correct, len(y_te)))
    assert (len(X_tr), len(X_te)) == (210, 90)
    assert (test_correct, baseline_correct) == (79, 55)
    assert abs(train_acc - 0.9000) < 1e-4 and abs(test_acc - 0.8778) < 1e-4

    # 数据划分表
    split_rows = [(str(SIM_START + int(i)), "训练") for i in idx_tr] + \
                 [(str(SIM_START + int(i)), "测试") for i in idx_te]
    con.executemany("INSERT INTO 数据划分 VALUES (?, ?)", split_rows)

    # 对全部 306 个学生（300 模拟 + 6 真实）做预测；刘洋的年龄用训练集中位数填
    all_feat = pd.read_sql_query(
        "SELECT 学号, 姓名, 性别, 年龄, 首次加入月份, 第一个社团 FROM v_学生特征 ORDER BY 学号", con)
    age_median = float(np.median(X_tr["年龄"].values))
    X_all = pd.DataFrame({
        "是否女生": (all_feat["性别"] == "女").astype(int).values,
        "年龄": all_feat["年龄"].fillna(age_median).astype(float).values,
        "首次加入月份": all_feat["首次加入月份"].astype(float).values,
    })
    for c in ALL_CLUBS:
        X_all[f"首个社团={CLUB_NAME[c]}"] = (all_feat["第一个社团"] == c).astype(int).values
    pred_all = tree.predict(X_all)
    prob_all = tree.predict_proba(X_all)[:, 1]
    labels_all = ["活跃" if p == 1 else "一般" for p in pred_all]

    con.execute(
        "INSERT INTO 模型记录 VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("M01", "决策树（max_depth=4，min_samples_leaf=8）",
         "是否女生、年龄、首次加入月份、第一个社团（S001–S006 六列 0/1）",
         len(X_tr), len(X_te), round(test_acc, 4),
         f"模拟数据 300 人；测试集 {test_correct}/{len(y_te)}；多数类基线 {baseline_acc:.4f}；"
         f"刘洋出生日期为空，年龄用训练集中位数 {age_median:.0f} 填"))
    con.executemany(
        "INSERT INTO 预测结果 VALUES (?, ?, ?, ?)",
        [(sid, "M01", lab, float(pr)) for sid, lab, pr in zip(all_feat["学号"], labels_all, prob_all)])
    con.commit()

    print("\n== 决策树规则 ==")
    rules_text = export_text(tree, feature_names=feature_cols, decimals=2)
    print(rules_text)
    imp = pd.Series(tree.feature_importances_, index=feature_cols).sort_values(ascending=False)
    imp = imp[imp > 0].round(3)

    # 拿模拟模型去猜原来 6 个真实学生（预览）
    real_pred = [lab for sid, lab in zip(all_feat["学号"], labels_all) if REAL_RANGE[0] <= sid <= REAL_RANGE[1]]
    real_actual = ["活跃" if n >= 2 else "一般" for n in real_feat["参加社团数"]]
    real_ok = int(sum(a == b for a, b in zip(real_pred, real_actual)))
    print("模拟模型猜 6 个真实学生：%d/6 对" % real_ok)

    # ---- 2.4 SQL 查询 ----
    analysis = []

    def add(key, title, sql):
        analysis.append((key, title, sql.strip(), pd.read_sql_query(sql, con)))

    add("Q0_overview", "Q0 数据总览（各表行数）", """
        SELECT '学生' AS 表名, COUNT(*) AS 行数 FROM 学生
        UNION ALL SELECT '社团', COUNT(*) FROM 社团
        UNION ALL SELECT '参加社团', COUNT(*) FROM 参加社团
        UNION ALL SELECT '模型记录', COUNT(*) FROM 模型记录
        UNION ALL SELECT '预测结果', COUNT(*) FROM 预测结果
        UNION ALL SELECT '数据划分', COUNT(*) FROM 数据划分;""")

    add("Q1_origin_q9", "Q1 原来的第 9 题：统计每个学生参加社团的数目（真实 6 人）", f"""
        SELECT s.学号, s.姓名, COUNT(c.社团号) AS 参加社团数
        FROM 学生 AS s
        JOIN 参加社团 AS c ON c.学号 = s.学号
        WHERE s.学号 BETWEEN '{REAL_RANGE[0]}' AND '{REAL_RANGE[1]}'
        GROUP BY s.学号, s.姓名
        ORDER BY s.学号;""")

    add("Q2_origin_q10", "Q2 原来的第 10 题：统计每个社团的学生人数（含新增的 3 个社团）", """
        SELECT 社.编号, 社.名称, COUNT(c.学号) AS 学生人数
        FROM 社团 AS 社
        INNER JOIN 参加社团 AS c ON 社.编号 = c.社团号
        GROUP BY 社.编号, 社.名称
        ORDER BY 社.编号;""")

    add("Q3_view_real", "Q3 新视图 v_学生特征：原来 6 个真实学生变成了特征", f"""
        SELECT 学号, 姓名, 性别, 年龄, 参加社团数, 首次加入月份, 第一个社团
        FROM v_学生特征
        WHERE 学号 BETWEEN '{REAL_RANGE[0]}' AND '{REAL_RANGE[1]}'
        ORDER BY 学号;""")

    add("Q4_model_table", "Q4 模型记录表", """
        SELECT 模型编号, 模型名称, 用到的特征, 训练样本数, 测试样本数,
               ROUND(测试集准确率, 4) AS 测试集准确率, 备注
        FROM 模型记录
        ORDER BY 模型编号;""")

    add("Q5_kmeans_result", "Q5 K-means 分群结果（模型 K01，6 个真实学生）", """
        SELECT f.学号, f.姓名, f.参加社团数, p.预测标签, p.得分
        FROM 预测结果 AS p
        JOIN v_学生特征 AS f ON f.学号 = p.学号
        WHERE p.模型编号 = 'K01'
        ORDER BY f.学号;""")

    add("Q6_club_active", "Q6 每个社团里的活跃人数（模型 K01）", """
        SELECT 社.编号, 社.名称, COUNT(*) AS 成员数,
               SUM(CASE WHEN p.预测标签 = '活跃' THEN 1 ELSE 0 END) AS 活跃人数
        FROM 参加社团 AS c
        JOIN 社团 AS 社 ON 社.编号 = c.社团号
        JOIN 预测结果 AS p ON p.学号 = c.学号 AND p.模型编号 = 'K01'
        GROUP BY 社.编号, 社.名称
        ORDER BY 社.编号;""")

    add("Q7_tree_dist", "Q7 决策树 M01 在 300 个模拟学生上的预测分布", f"""
        SELECT p.预测标签, COUNT(*) AS 人数
        FROM 预测结果 AS p
        JOIN 学生 AS s ON s.学号 = p.学号
        WHERE p.模型编号 = 'M01' AND s.学号 BETWEEN '{SIM_RANGE[0]}' AND '{SIM_RANGE[1]}'
        GROUP BY p.预测标签
        ORDER BY p.预测标签;""")

    add("Q8_sql_accuracy", "Q8 用 SQL 复核测试集准确率（靠“数据划分”表）", """
        WITH 实际 AS (
            SELECT 学号, CASE WHEN COUNT(*) >= 2 THEN '活跃' ELSE '一般' END AS 实际标签
            FROM 参加社团
            GROUP BY 学号
        )
        SELECT COUNT(*) AS 测试人数,
               SUM(CASE WHEN p.预测标签 = 实.实际标签 THEN 1 ELSE 0 END) AS 预测正确,
               ROUND(AVG(CASE WHEN p.预测标签 = 实.实际标签 THEN 1.0 ELSE 0.0 END), 4) AS 准确率,
               SUM(CASE WHEN 实.实际标签 = '一般' THEN 1 ELSE 0 END) AS 全猜一般正确数,
               ROUND(AVG(CASE WHEN 实.实际标签 = '一般' THEN 1.0 ELSE 0.0 END), 4) AS 基线准确率
        FROM 预测结果 AS p
        JOIN 数据划分 AS d ON d.学号 = p.学号
        JOIN 实际 AS 实 ON 实.学号 = p.学号
        WHERE p.模型编号 = 'M01' AND d.划分 = '测试';""")

    add("Q9_first_club_rate", "Q9 按“第一个社团”统计预测活跃率（模型 M01，模拟 300 人）", f"""
        SELECT f.第一个社团, 社.名称, COUNT(*) AS 人数,
               SUM(CASE WHEN p.预测标签 = '活跃' THEN 1 ELSE 0 END) AS 预测活跃人数,
               ROUND(AVG(CASE WHEN p.预测标签 = '活跃' THEN 1.0 ELSE 0.0 END), 4) AS 预测活跃率
        FROM 预测结果 AS p
        JOIN v_学生特征 AS f ON f.学号 = p.学号
        JOIN 社团 AS 社 ON 社.编号 = f.第一个社团
        WHERE p.模型编号 = 'M01' AND f.学号 BETWEEN '{SIM_RANGE[0]}' AND '{SIM_RANGE[1]}'
        GROUP BY f.第一个社团, 社.名称
        ORDER BY 预测活跃率 DESC, f.第一个社团;""")

    add("Q10_tree_on_real", "Q10 拿模拟数据训练出来的 M01 去猜原来 6 个真实学生", """
        WITH 实际 AS (
            SELECT 学号, CASE WHEN COUNT(*) >= 2 THEN '活跃' ELSE '一般' END AS 实际标签
            FROM 参加社团
            GROUP BY 学号
        )
        SELECT s.学号, s.姓名, p.预测标签, 实.实际标签,
               CASE WHEN p.预测标签 = 实.实际标签 THEN '对' ELSE '错' END AS 是否猜对
        FROM 预测结果 AS p
        JOIN 学生 AS s ON s.学号 = p.学号
        JOIN 实际 AS 实 ON 实.学号 = p.学号
        WHERE p.模型编号 = 'M01' AND s.学号 BETWEEN '2021001' AND '2021006'
        ORDER BY s.学号;""")

    add("Q11_tree_on_real_sum", "Q11 上一题汇总：猜对几个", """
        WITH 实际 AS (
            SELECT 学号, CASE WHEN COUNT(*) >= 2 THEN '活跃' ELSE '一般' END AS 实际标签
            FROM 参加社团
            GROUP BY 学号
        )
        SELECT COUNT(*) AS 真实学生数,
               SUM(CASE WHEN p.预测标签 = 实.实际标签 THEN 1 ELSE 0 END) AS 猜对人数
        FROM 预测结果 AS p
        JOIN 学生 AS s ON s.学号 = p.学号
        JOIN 实际 AS 实 ON 实.学号 = p.学号
        WHERE p.模型编号 = 'M01' AND s.学号 BETWEEN '2021001' AND '2021006';""")

    # 断言：SQL 复核的准确率和 Python 算的一致
    q8 = dict((k, v) for k, _, _, v in analysis)["Q8_sql_accuracy"]
    assert int(q8.loc[0, "测试人数"]) == 90
    assert int(q8.loc[0, "预测正确"]) == test_correct
    assert abs(float(q8.loc[0, "准确率"]) - round(test_acc, 4)) < 1e-9
    q11 = dict((k, v) for k, _, _, v in analysis)["Q11_tree_on_real_sum"]
    assert int(q11.loc[0, "猜对人数"]) == real_ok

    # ---- 2.5 写 results.md / results.json / queries.sql ----
    md = ["# 数据库大作业的小改编：SQL 查询结果", "",
          "> 由 `club_db_ml.py` 自动生成。数据库：`club_ml.db`（SQLite）。", "",
          "## 模拟数据",
          "",
          f"- 300 个模拟学生：学号 2021101–2021400；活跃 {sim_meta['n_active']} 人"
          f"（{sim_meta['active_rate']*100:.1f}%）；参加记录 {sim_meta['n_records']} 条"
          f"（1 个社团 {sim_meta['count_1']} 人，2 个 {sim_meta['count_2']} 人，3 个 {sim_meta['count_3']} 人）",
          f"- 决策树：训练 210 / 测试 90；训练集准确率 {train_acc:.4f}，测试集准确率 {test_acc:.4f}"
          f"（{test_correct}/90），多数类基线 {baseline_acc:.4f}（{baseline_correct}/90）",
          "- 模拟模型猜原来 6 个真实学生：%d/6 对" % real_ok,
          "",
          "## 决策树规则（sklearn export_text）",
          "",
          "```text",
          rules_text.rstrip(),
          "```",
          "",
          "特征重要性：",
          "",
          df_to_md(imp.rename("重要性").reset_index().rename(columns={"index": "特征"})),
          ""]
    json_out = {
        "sim_meta": sim_meta,
        "tree": {"train_acc": train_acc, "test_acc": test_acc, "test_correct": test_correct,
                 "n_test": len(y_te), "baseline_acc": baseline_acc, "baseline_correct": baseline_correct,
                 "n_train": len(X_tr), "age_median": age_median,
                 "rules_text": rules_text, "feature_importance": imp.to_dict()},
        "real_ok": real_ok,
    }
    sql_lines = ["-- 数据库大作业的小改编：“社团-学生”数据库 + 机器学习 · SQL 查询清单（由 club_db_ml.py 生成）", ""]
    for key, title, sql, res in analysis:
        md.append(f"## {title}")
        md.append("")
        md.append(df_to_md(res))
        md.append("```sql")
        md.append(sql)
        md.append("```")
        md.append("")
        sql_lines.append(f"-- {title}")
        sql_lines.append(sql)
        sql_lines.append("")
        json_out[key] = res.to_dict(orient="records")

    RESULTS_MD_PATH.write_text("\n".join(md), encoding="utf-8")
    QUERIES_PATH.write_text("\n".join(sql_lines), encoding="utf-8")
    RESULTS_JSON_PATH.write_text(json.dumps(json_out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    # ---- 2.6 画图（论文用） ----
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # 图 1：决策树 M01
    fig, ax = plt.subplots(figsize=(12, 6.8), dpi=160)
    plot_tree(tree, feature_names=feature_cols, class_names=["一般", "活跃"],
              filled=True, rounded=True, fontsize=8, ax=ax, precision=1)
    ax.set_title("决策树 M01（max_depth=4，min_samples_leaf=8）")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_decision_tree.png", bbox_inches="tight")
    plt.close(fig)

    # 图 2：按“第一个社团”的预测活跃率（Q9）
    q9 = dict((k, v) for k, _, _, v in analysis)["Q9_first_club_rate"]
    fig, ax = plt.subplots(figsize=(7.8, 4.0), dpi=160)
    names = q9["名称"].tolist()
    vals = q9["预测活跃率"].astype(float).values * 100
    bars = ax.bar(names, vals, color="#4C72B0")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.2f}%", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 62)
    ax.set_ylabel("预测活跃率（%）")
    ax.set_title("按“第一个社团”统计的预测活跃率（模型 M01，300 名模拟学生）")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_active_rate_by_club.png")
    plt.close(fig)

    con.close()
    print("\n== 完成 ==")
    print("数据库:", DB_PATH)
    print("结果:", RESULTS_MD_PATH)
    print("SQL:", QUERIES_PATH)
    print("图:", sorted(p.name for p in FIG_DIR.glob("*.png")))


if __name__ == "__main__":
    main()

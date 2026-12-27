-- 数据库大作业的小改编：“社团-学生”数据库 + 机器学习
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
       CAST(strftime('%Y', '2026-12-27') AS INTEGER) - CAST(strftime('%Y', s.出生日期) AS INTEGER) AS 年龄,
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

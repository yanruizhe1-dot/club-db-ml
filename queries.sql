-- 数据库大作业的小改编：“社团-学生”数据库 + 机器学习 · SQL 查询清单（由 club_db_ml.py 生成）

-- Q0 数据总览（各表行数）
SELECT '学生' AS 表名, COUNT(*) AS 行数 FROM 学生
        UNION ALL SELECT '社团', COUNT(*) FROM 社团
        UNION ALL SELECT '参加社团', COUNT(*) FROM 参加社团
        UNION ALL SELECT '模型记录', COUNT(*) FROM 模型记录
        UNION ALL SELECT '预测结果', COUNT(*) FROM 预测结果
        UNION ALL SELECT '数据划分', COUNT(*) FROM 数据划分;

-- Q1 原来的第 9 题：统计每个学生参加社团的数目（真实 6 人）
SELECT s.学号, s.姓名, COUNT(c.社团号) AS 参加社团数
        FROM 学生 AS s
        JOIN 参加社团 AS c ON c.学号 = s.学号
        WHERE s.学号 BETWEEN '2021001' AND '2021006'
        GROUP BY s.学号, s.姓名
        ORDER BY s.学号;

-- Q2 原来的第 10 题：统计每个社团的学生人数（含新增的 3 个社团）
SELECT 社.编号, 社.名称, COUNT(c.学号) AS 学生人数
        FROM 社团 AS 社
        INNER JOIN 参加社团 AS c ON 社.编号 = c.社团号
        GROUP BY 社.编号, 社.名称
        ORDER BY 社.编号;

-- Q3 新视图 v_学生特征：原来 6 个真实学生变成了特征
SELECT 学号, 姓名, 性别, 年龄, 参加社团数, 首次加入月份, 第一个社团
        FROM v_学生特征
        WHERE 学号 BETWEEN '2021001' AND '2021006'
        ORDER BY 学号;

-- Q4 模型记录表
SELECT 模型编号, 模型名称, 用到的特征, 训练样本数, 测试样本数,
               ROUND(测试集准确率, 4) AS 测试集准确率, 备注
        FROM 模型记录
        ORDER BY 模型编号;

-- Q5 K-means 分群结果（模型 K01，6 个真实学生）
SELECT f.学号, f.姓名, f.参加社团数, p.预测标签, p.得分
        FROM 预测结果 AS p
        JOIN v_学生特征 AS f ON f.学号 = p.学号
        WHERE p.模型编号 = 'K01'
        ORDER BY f.学号;

-- Q6 每个社团里的活跃人数（模型 K01）
SELECT 社.编号, 社.名称, COUNT(*) AS 成员数,
               SUM(CASE WHEN p.预测标签 = '活跃' THEN 1 ELSE 0 END) AS 活跃人数
        FROM 参加社团 AS c
        JOIN 社团 AS 社 ON 社.编号 = c.社团号
        JOIN 预测结果 AS p ON p.学号 = c.学号 AND p.模型编号 = 'K01'
        GROUP BY 社.编号, 社.名称
        ORDER BY 社.编号;

-- Q7 决策树 M01 在 300 个模拟学生上的预测分布
SELECT p.预测标签, COUNT(*) AS 人数
        FROM 预测结果 AS p
        JOIN 学生 AS s ON s.学号 = p.学号
        WHERE p.模型编号 = 'M01' AND s.学号 BETWEEN '2021101' AND '2021400'
        GROUP BY p.预测标签
        ORDER BY p.预测标签;

-- Q8 用 SQL 复核测试集准确率（靠“数据划分”表）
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
        WHERE p.模型编号 = 'M01' AND d.划分 = '测试';

-- Q9 按“第一个社团”统计预测活跃率（模型 M01，模拟 300 人）
SELECT f.第一个社团, 社.名称, COUNT(*) AS 人数,
               SUM(CASE WHEN p.预测标签 = '活跃' THEN 1 ELSE 0 END) AS 预测活跃人数,
               ROUND(AVG(CASE WHEN p.预测标签 = '活跃' THEN 1.0 ELSE 0.0 END), 4) AS 预测活跃率
        FROM 预测结果 AS p
        JOIN v_学生特征 AS f ON f.学号 = p.学号
        JOIN 社团 AS 社 ON 社.编号 = f.第一个社团
        WHERE p.模型编号 = 'M01' AND f.学号 BETWEEN '2021101' AND '2021400'
        GROUP BY f.第一个社团, 社.名称
        ORDER BY 预测活跃率 DESC, f.第一个社团;

-- Q10 拿模拟数据训练出来的 M01 去猜原来 6 个真实学生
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
        ORDER BY s.学号;

-- Q11 上一题汇总：猜对几个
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
        WHERE p.模型编号 = 'M01' AND s.学号 BETWEEN '2021001' AND '2021006';

"""Общие правила ноутбуков 1911: этапы_по_обвинениям.ipynb (ЭПО) и free-jail.ipynb.

Здесь только правила (даты, SEED, словари признаков), не данные. Данные передаются от ЭПО к следующим ноутбукам
через pickle в папке данные_этапы_по_обвинениям/ (clean/*.pkl, event_table.pkl, free_episodes.pkl, split.pkl).
После правки файла ядро Jupyter нужно перезапустить: модуль импортируется один раз.
"""
import numpy as np
import pandas as pd

# --- даты ---
WINDOW_START = pd.Timestamp("2013-01-01")   # начало окна графа: до 2013 в базе почти нет арестов и обвинений
STUDY_END = pd.Timestamp("2016-04-01")      # конец наблюдения (последние даты в данных - 2016-03-30)
PLACEHOLDER = pd.Timestamp("2020-01-01")    # заглушка «ещё сидит» в out_custody

SEED = 42                                   # разбиение людей на обучение / тест и модели
START = "START"                             # фиктивное начальное состояние графа

# --- признаки объекта и события (ЭПО 3.1, free-jail 2.2) ---
# раса: опорная категория - Caucasian; Asian и Native American объединены с Other (как в 1711)
RACE_MAP = {"African-American": "AfricanAmerican", "Caucasian": "Caucasian", "Hispanic": "Hispanic",
            "Other": "Other", "Asian": "Other", "Native American": "Other"}
RACE_LEVELS = ["AfricanAmerican", "Hispanic", "Other"]

# тяжесть - укрупнённая самая тяжёлая степень обвинения заключения (deg_rank этапа 0.13), опорная F3 (самая частая):
# 1-2 F1-F2 | 3 F3 | 4 прочие felony (F5-F7) | 5 M1 | 6-7 M2 и MO3 | 8-9 нет степени (гражданские, CO, TC... и нет обвинений)
DEG_GROUP = {1: "F1_F2", 2: "F1_F2", 3: "F3", 4: "F_other", 5: "M1", 6: "M2_MO3", 7: "M2_MO3", 8: "none", 9: "none"}
DEG_LEVELS = ["F1_F2", "F_other", "M1", "M2_MO3", "none"]


def race_dummies(race):
    """race (столбец people.race) -> столбцы race_<уровень> (0/1); Caucasian - все нули"""
    g = race.map(RACE_MAP)
    return pd.DataFrame({f"race_{lv}": (g == lv).astype(int) for lv in RACE_LEVELS}, index=race.index)


def deg_dummies(deg_rank):
    """deg_rank (1-9, этап 0.13) -> столбцы deg_<группа> (0/1); F3 - все нули"""
    assert deg_rank.isin(DEG_GROUP.keys()).all(), "неизвестный deg_rank"
    g = deg_rank.map(DEG_GROUP)
    return pd.DataFrame({f"deg_{lv}": (g == lv).astype(int) for lv in DEG_LEVELS}, index=deg_rank.index)


# --- обвинения (решение 26.11, пункт 19) ---
def case_year(case_number):
    """год заведения дела по номеру (YY в начале: 13011352CF10A -> 2013; 74-99 -> 19YY); номер без цифр - NaN.
    Защита от будущего: обвинение с годом дела позже года момента t в признаки на момент t не входит."""
    yy = pd.to_numeric(pd.Series(case_number).astype(str).str[:2], errors="coerce")
    return pd.Series(np.where(yy >= 70, 1900 + yy, 2000 + yy), index=pd.Series(case_number).index)

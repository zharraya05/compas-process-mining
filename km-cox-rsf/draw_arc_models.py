"""Рисунок графа переходов с моделью M на каждой дуге (ЭПО 2.4, доска п. 6).
Вход: arc_time_models.csv и time_distributions.csv из папки результатов этапов ЭПО.
На дуге: p (вероятность перехода), медиана дней у перешедших (median_obs_days) и лучшее по AIC распределение.
Медиана модели (median_model_days) не подписывается: она часто за горизонтом наблюдения.
Запуск: python draw_arc_models.py <папка с csv> [min_p]
Выход: arc_models_graph_full.png (все дуги) и arc_models_graph_main.png (дуги с p >= min_p, по умолчанию 0.05)."""
import sys
from pathlib import Path
import pandas as pd
import graphviz

DIST = {"lognorm": "LN", "weibull": "W", "exp": "Exp"}
OTHER = "прочее"


def node_label(s, td):
    if s in td.index:
        r = td.loc[s]
        med = "не достиг." if r["km_median_days"] == float("inf") else f"{r['km_median_days']:.0f} дн."
        return f"{s}\nэпизодов {int(r['episodes'])}\nмедиана KM {med}"
    return s


def draw(arcs, td, path, title):
    g = graphviz.Digraph(format="png", graph_attr=dict(rankdir="LR", dpi="150", label=title, labelloc="t",
                                                       fontsize="16", fontname="DejaVu Sans", nodesep="0.35",
                                                       ranksep="1.1"),
                         node_attr=dict(shape="box", style="rounded,filled", fillcolor="#e8eef7",
                                        fontname="DejaVu Sans", fontsize="10"),
                         edge_attr=dict(fontname="DejaVu Sans", fontsize="8"))
    states = [s for s in td.index if s in set(arcs["src"]) | set(arcs["dst"])]
    for s in states:
        g.node(s, node_label(s, td))
    for _, r in arcs.iterrows():
        a, b = r["src"], r["dst"]
        if b == OTHER:                                   # ветка «прочее» (старая версия 2.4) - своя у каждого состояния
            b = f"{a}__other"
            members = r.get("members")
            g.node(b, f"{OTHER}\n({members})" if isinstance(members, str) else OTHER,
                   shape="note", fillcolor="#eeeeee", fontsize="8")
        best = r.get("best")
        if pd.isna(r.get("median_obs_days")) or not isinstance(best, str) or best == "—":
            lab = f"p={r['p']:.2f}\nбез модели"
        else:
            lab = f"p={r['p']:.2f}\n{r['median_obs_days']:.0f} дн., {DIST.get(best, best)}"
        few = str(r.get("model", "")).startswith("exp (")    # мало переходов - только экспоненциальное
        g.edge(a, b, label=lab, penwidth=f"{0.6 + 6 * r['p']:.2f}", style="dashed" if few else "solid",
               color="#b3473b" if a == b else ("#999999" if r["dst"] == OTHER else "#3b6db3"))
    out = g.render(str(path), cleanup=True)
    return out


if __name__ == "__main__":
    d = Path(sys.argv[1])
    min_p = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
    arcs = pd.read_csv(d / "arc_time_models.csv")
    td = pd.read_csv(d / "time_distributions.csv").set_index("state")
    td = td[~td.index.isin(["все", "первый эпизод", "повторные эпизоды"])]
    note = ("на дуге: p · медиана дней у перешедших · распределение (LN - логнорм., W - Вейбулл, Exp - экспон.); "
            "пунктир - мало переходов, только Exp")
    print(draw(arcs, td, d / "arc_models_graph_full", f"Все переходы ({len(arcs)} дуг)\n{note}"))
    main = arcs[arcs["p"] >= min_p]
    print(draw(main, td, d / "arc_models_graph_main", f"Переходы с p ≥ {min_p} ({len(main)} из {len(arcs)})\n{note}"))

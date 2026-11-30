"""Функции этапа 1 (PM4Py, граф переходов, причины) - общие для этапы_по_обвинениям.ipynb (вариант B) и ЭПО_А.ipynb
(вариант A). Только функции, данные передаются через pickle (steps.pkl, stage1_B.pkl).
После правки файла ядро Jupyter нужно перезапустить: модуль импортируется один раз."""
import os, time, warnings
from pathlib import Path
os.environ["TQDM_DISABLE"] = "1"                                   # без полос прогресса
os.environ["PM4PY_SHOW_PROGRESS_BAR"] = "False"
if Path(r"D:\Graphviz\bin").exists() and "Graphviz" not in os.environ["PATH"]:
    os.environ["PATH"] += os.pathsep + r"D:\Graphviz\bin"          # dot для рисунков PM4Py / graphviz
import numpy as np, pandas as pd
import pm4py
from PIL import Image as PILImage
from IPython.display import Image, display
from common import START


def show(path, max_px=1400):
    """показать рисунок, уменьшив до max_px по большей стороне (файл на диске - в полном размере)"""
    im = PILImage.open(path)
    im.thumbnail((max_px, max_px))
    small = Path(path).with_name(Path(path).stem + "_small.png")
    im.save(small, optimize=True)
    display(Image(str(small)))


# ---------------- 1.2. Модели PM4Py и качество ----------------
#   fitness   - token replay (pm4py.fitness_token_based_replay): насколько трассы теста воспроизводятся моделью;
#   precision - ETConformance (pm4py.precision_token_based_replay): насколько модель не разрешает лишнего;
#   missing / remaining tokens - недостающие и оставшиеся фишки при воспроизведении;
#   потерянные переходы - пары «тип -> следующий тип» теста, которых нет в графе модели (доля от всех пар теста);
#   лишние переходы     - дуги графа модели, которые в тесте ни разу не встретились
#                         (для DFG и эвристической сети; у индуктивной модели графа дуг нет - только фишки).
def dfg_filter(dfg, thr):
    out = pd.Series(dfg).groupby(level=0).sum()
    return {k: v for k, v in dfg.items() if v / out[k[0]] >= thr}


def lost_extra(model_arcs, test_dfg):
    model_arcs, total = set(model_arcs), sum(test_dfg.values())
    lost = sum(v for k, v in test_dfg.items() if k not in model_arcs)
    return dict(lost_pairs=lost, lost_share=round(lost / total, 4), extra_arcs=len(model_arcs - set(test_dfg)),
                model_arcs=len(model_arcs))


def discover_models(train):
    """модели на обучении; extra - стартовые типы, эвристическая сеть и дерево индуктивной модели (для 1.2 и 1.3)"""
    dfg, sa, ea = pm4py.discover_dfg(train)
    ms, gs = {}, {}
    for thr in (0.0, 0.02, 0.05, 0.10):
        d = dfg_filter(dfg, thr)
        ms[f"DFG p>={thr}"] = pm4py.convert_to_petri_net(d, sa, ea)
        gs[f"DFG p>={thr}"] = d.keys()
    h = pm4py.discover_heuristics_net(train, dependency_threshold=0.9)
    ms["Heuristics dep=0.9"] = pm4py.discover_petri_net_heuristics(train, dependency_threshold=0.9)
    gs["Heuristics dep=0.9"] = [(a, b) for a, node in h.nodes.items() for b in (x.node_name for x in node.output_connections)]
    tree = pm4py.discover_process_tree_inductive(train, noise_threshold=0.2)
    ms["Inductive noise=0.2"] = pm4py.convert_to_petri_net(tree)          # как в discover_petri_net_inductive
    return ms, gs, dict(start=sa, heuristics=h, tree=tree)


def evaluate(ms, gs, test):
    test_dfg, _, _ = pm4py.discover_dfg(test)
    rows = []
    for name, (net, im, fm) in ms.items():
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = pm4py.fitness_token_based_replay(test, net, im, fm)["log_fitness"]
            prec = pm4py.precision_token_based_replay(test, net, im, fm)
            diag = pm4py.conformance_diagnostics_token_based_replay(test, net, im, fm)
        r = dict(model=name, fitness=round(fit, 4), precision=round(prec, 4), f1=round(2 * fit * prec / (fit + prec), 4),
                 missing_tokens=sum(x["missing_tokens"] for x in diag), remaining_tokens=sum(x["remaining_tokens"] for x in diag),
                 fit_traces=round(np.mean([x["trace_is_fit"] for x in diag]), 4))
        if name in gs:
            r.update(lost_extra(gs[name], test_dfg))
        r["sec"] = round(time.time() - t0, 1)
        rows.append(r)
    return pd.DataFrame(rows).set_index("model")


def best_dfg(quality):
    """модель DFG с лучшим f1 на тесте (таблица evaluate) и её порог: по ним строится граф переходов этапа 1"""
    name = quality[quality.index.str.startswith("DFG")]["f1"].idxmax()
    return name, float(name.split(">=")[1])


# ---------------- 1.3. Граф переходов ----------------
def transition_pairs(s):
    """пары типов переходов S_k -> S_{k+1} (и START -> первый шаг) с весом 1 / (|S_k| |S_{k+1}|); tr_id - номер перехода"""
    d = s[s["next_types"].notna()].copy()
    d["tr_id"] = np.arange(len(d))
    d["w"] = 1.0 / (d["type_list"].str.len() * d["next_types"].str.len())
    d = d.assign(src=d["type_list"]).explode("src").assign(dst=lambda x: x["next_types"]).explode("dst")
    first = s[s["event_idx"] == 1]
    st0 = first.assign(src=START, dst=first["type_list"], w=1.0 / first["type_list"].str.len(),
                       tr_id=-1 - np.arange(len(first))).explode("dst")
    return pd.concat([st0, d], ignore_index=True)


def transition_matrix(s, order):
    """пары переходов, матрица вероятностей P (строки - START и типы, столбцы - типы) и число пар N.
    При развилках каждая пара типов (a из S_k, b из S_{k+1}) получает вес 1 / (|S_k| |S_{k+1}|), переход весит 1;
    p(a -> b) = вес / вес всех переходов из a. Последний шаг человека цензурирован и в вероятности не входит."""
    pairs = transition_pairs(s)
    W = pd.crosstab(pairs["src"], pairs["dst"], values=pairs["w"], aggfunc="sum").fillna(0)
    W = W.reindex(index=[START] + order, columns=order, fill_value=0)
    P = W.div(W.sum(axis=1), axis=0)
    N = pd.crosstab(pairs["src"], pairs["dst"]).reindex(index=[START] + order, columns=order, fill_value=0)
    return pairs, P, N


def draw_graph(P, path, min_p=0.10, counts=None):
    import graphviz
    g = graphviz.Digraph(format="png", graph_attr=dict(rankdir="LR", dpi="130"),
                         node_attr=dict(shape="box", style="rounded,filled", fillcolor="#e8eef7"),
                         edge_attr=dict(fontsize="9"))
    g.node(START, shape="circle", fillcolor="#cfe8cf")
    if counts is not None:
        for a, n in counts.items():
            g.node(a, f"{a}\n{n}")
    for a in P.index:
        for b in P.columns:
            p = P.loc[a, b]
            if p >= min_p:
                g.edge(a, b, label=f"{p:.2f}", penwidth=f"{0.5 + 5 * p:.2f}", color="#b3473b" if a == b else "#3b6db3")
    g.render(str(path), cleanup=True)
    return str(path) + ".png"


def show_graphs(P, counts, heuristics_net, inductive, out_dir, suffix="", min_p=0.10):
    """граф переходов (дуги с p >= min_p), эвристическая сеть и индуктивная сеть Петри (файлы - в out_dir)"""
    out_dir = Path(out_dir)
    try:
        show(draw_graph(P, out_dir / f"transition_graph{suffix}", min_p=min_p, counts=counts))
        pm4py.save_vis_heuristics_net(heuristics_net, str(out_dir / f"heuristics_net{suffix}.png"))
        show(out_dir / f"heuristics_net{suffix}.png")
        pm4py.save_vis_petri_net(*inductive, str(out_dir / f"petri_inductive{suffix}.png"))
        show(out_dir / f"petri_inductive{suffix}.png")
    except Exception as e:                                                  # нет graphviz / dot
        print("рисунок не построен:", e)


# ---------------- 1.4. Причины переходов ----------------
def reason_tables(pairs, steps, P, order, n_top=15):
    """причина следующего заключения по текущему состоянию (доли по весу переходов) и профиль n_top частых дуг:
    p, число переходов, медиана дней на свободе и средние по эпизодам-источникам, взвешенные по переходам (без балла COMPAS)"""
    reasons = pairs[pairs["src"] != START].copy()
    reasons["next_reason"] = reasons["next_reason"].fillna("не привязано")
    by_state = (pd.crosstab(reasons["src"], reasons["next_reason"], values=reasons["w"], aggfunc="sum", normalize="index")
                  .reindex(order).dropna(how="all"))
    src_ep = steps.drop_duplicates(["id", "ep_row"], keep="last").set_index(["id", "ep_row"])
    r = reasons.join(src_ep[["deg_rank", "dur"]].rename(columns=lambda c: "src_" + c), on=["id", "ep_row"])
    r["male"] = (r["sex"] == "Male").astype(float)
    r["felony"] = (r["src_deg_rank"] <= 4).astype(float)
    wsum = r.groupby(["src", "dst"])["w"].sum()
    top_arcs = wsum.nlargest(n_top).index
    wavg = lambda g, c: np.average(g[c], weights=g["w"])
    arc_profile = pd.DataFrame({
        "p": [P.loc[a, b] for a, b in top_arcs],
        "переходов (вес)": wsum.loc[top_arcs].round(0).values,
        "медиана дней": [r[(r["src"] == a) & (r["dst"] == b)]["gap_next"].median() for a, b in top_arcs],
        **{name: [wavg(r[(r["src"] == a) & (r["dst"] == b)], c) for a, b in top_arcs]
           for name, c in [("возраст", "age"), ("доля мужчин", "male"),
                           ("доля felony", "felony"), ("дней в заключении", "src_dur")]}},
        index=top_arcs).round(3)
    return by_state, arc_profile

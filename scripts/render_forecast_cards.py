"""Render the README's four animated cards from the framework's own backtest."""

from argparse import ArgumentParser
from functools import lru_cache
from math import ceil, floor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from mfg_forecast.core import _fit_forest, _rf_features, backtest, load_history
from parcel_sprite import parcel, scene_palette
from render_planning_stories import font


ROOT = Path(__file__).resolve().parents[1]
SIZE = (1064, 514)
SCALE = 2
ITEM = "DEMO-04"
PAPER, INK, MUTED = "#F8F6EF", "#173A39", "#465F58"
DARK, GRID, WHITE = "#153F3B", "#41625C", "#FFFBEC"
MINT, GOLD, BLUE = "#8CE5B9", "#FFC380", "#9DC9E7"
SOFT, RUST = "#E9EEE4", "#94462A"
MODELS = {
    "random_forest": ("Forest", MINT, "ring"),
    "ridge": ("Ridge", GOLD, "square"),
    "seasonal_naive": ("Last year", BLUE, "triangle"),
}
ACTUAL = ("Actual", WHITE, "dot")


class Card:
    """Draw at twice the output resolution, including text and moving markers."""

    def __init__(self, chapter, title, subtitle):
        self.image = Image.new("RGB", tuple(v*SCALE for v in SIZE), PAPER)
        self.draw = ImageDraw.Draw(self.image)
        self.text(28, 25, "DEMAND FORECAST LAB", 15, MUTED, "bold")
        self.text(1036, 25, chapter, 16, MUTED, "mono", "rm")
        self.text(26, 74, title, 43, INK, "title")
        self.text(28, 119, subtitle, 20)
        self.box((24, 150, 750, 438), DARK, 18)
        self.box((762, 150, 1040, 438), SOFT, 18)

    def text(self, x, y, words, size=18, color=INK, face="normal", anchor="lm"):
        self.draw.text((x*SCALE, y*SCALE), str(words), font=font(size*SCALE, face),
                       fill=color, anchor=anchor)

    def line(self, points, color, width=2):
        if len(points) > 1:
            self.draw.line([(round(x*SCALE), round(y*SCALE)) for x, y in points],
                           fill=color, width=width*SCALE, joint="curve")

    def box(self, bounds, color, radius=0):
        self.draw.rounded_rectangle(tuple(round(v*SCALE) for v in bounds),
                                    radius=radius*SCALE, fill=color)

    def mark(self, x, y, color, shape="dot", r=5):
        bounds = tuple(round(n*SCALE) for n in (x-r, y-r, x+r, y+r))
        if shape == "triangle":
            self.draw.polygon([(round(a*SCALE), round(b*SCALE)) for a, b in
                               [(x, y-r), (x-r, y+r), (x+r, y+r)]], fill=color)
        elif shape == "square":
            self.draw.rectangle(bounds, fill=color)
        else:
            self.draw.ellipse(bounds, fill=DARK if shape == "ring" else color,
                              outline=color, width=2*SCALE)

    def halo(self, x, y, radius, color):
        bounds = (x-radius, y-radius, x+radius, y+radius)
        self.draw.ellipse(tuple(round(v*SCALE) for v in bounds), outline=color, width=2*SCALE)

    def legend(self, series):
        x = 54
        for name, color, shape in series:
            self.line([(x, 178), (x+24, 178)], color)
            self.mark(x+12, 178, color, shape, 4)
            self.text(x+31, 178, name, 16, WHITE)
            x += 156

    def rail(self, caption, value, detail, y):
        self.text(783, y, caption, 16, MUTED)
        self.text(782, y+33, value, 32, INK, "bold")
        self.text(784, y+65, detail, 17, MUTED)

    def finish(self, note, source, progress):
        self.text(28, 466, note, 18, INK, "bold")
        self.text(28, 494, source, 15, MUTED)
        self.box((769, 496, 1038, 500), "#CFD9D0", 2)
        self.box((769, 496, 770+268*progress, 500), "#267665", 2)
        parcel(self.image, ((785 + 238*progress)*SCALE, 495*SCALE), 32*SCALE, 4*progress, energy=.55)
        return self.image.resize(SIZE, Image.Resampling.LANCZOS)


class Plot:
    def __init__(self, card, low, high, ticks, labels):
        self.card, self.low, self.high = card, low, high
        self.n = len(labels)
        for v in ticks:
            y = self.y(v)
            card.line([(93, y), (717, y)], GRID, 1)
            card.text(84, y, f"{v:g}", 15, WHITE, "mono", "rm")
        for i, label in enumerate(labels):
            card.text(self.x(i), 411, label, 14, WHITE, anchor="mm")

    def x(self, i):
        return 95 + 620*i/(self.n-1)

    def y(self, v):
        return 384 - 170*(v-self.low)/(self.high-self.low)

    def trace(self, values, position, color, shape, *, dots=True):
        if position < 0:
            return
        end = min(position, len(values)-1)
        index = int(end)
        points = [(self.x(i), self.y(values[i])) for i in range(index+1)]
        if end > index:
            value = values[index] + (values[index+1]-values[index])*(end-index)
            points.append((self.x(end), self.y(value)))
        self.card.line(points, color, 3)
        if dots:
            for x, y in points[:index+1]:
                self.card.mark(x, y, color, shape, 3.5)
        self.card.mark(*points[-1], color, shape, 6)


@lru_cache
def replay():
    history = load_history(ROOT / "examples/synthetic_rf_demo.csv")
    rows = backtest(history, models=tuple(MODELS), horizon=1, origins=12)
    rows["miss"] = (rows.forecast_qty - rows.actual_qty).abs()
    item = rows[rows.item_id == ITEM]
    series = item.pivot(index="target_month", columns="model", values="forecast_qty")
    series["actual"] = item.drop_duplicates("target_month").set_index("target_month").actual_qty
    return history, rows, series


def forest_clip():
    history, rows, series = replay()
    origin = rows.origin_month.min()
    pipe = _fit_forest(history, origin, 1)
    quantities = history.loc[(history.item_id == ITEM) & (history.month <= origin), "quantity"]
    features = _rf_features(ITEM, quantities.to_numpy(), origin, 1)
    encoder = pipe.named_steps["encode"]
    vector = encoder.transform(pd.DataFrame([features]))
    trees = pipe.named_steps["forest"].estimators_
    estimates = np.array([t.predict(vector)[0] for t in trees])
    means = estimates.cumsum() / np.arange(1, len(trees)+1)
    np.testing.assert_allclose(means[-1], series.random_forest.iloc[0])
    tree = trees[0]
    first_nodes = tree.decision_path(vector).indices[:2]
    split_labels = []
    for node in first_nodes:
        field = tree.tree_.feature[node]
        key = encoder.get_feature_names_out()[field].split("__")[-1]
        feature = f"{key[4:]} months ago" if key.startswith("lag_") else key
        value, threshold = vector[0, field], tree.tree_.threshold[node]
        relation = "≤" if value <= threshold else ">"
        split_labels.append((feature, f"{value:g} {relation} {threshold:g}"))
    low, high = 20*floor(estimates.min()/20), 20*ceil(estimates.max()/20)
    n = len(trees)
    title = "How does a forest get to one number?"
    subtitle = f"{ITEM}   ·   January 2025 forecast   ·   Cases of packaging"

    def frame(t):
        c = Card("01  /  INSIDE THE MODEL", title, subtitle)
        if t < .30:
            p = min(1., t/.22)
            c.text(49, 180, "TREE 1   /   FIRST TWO SPLITS AND FINAL LEAF", 17, MINT, "mono")
            for i, (key, value) in enumerate([*split_labels, ("Leaf estimate", f"{estimates[0]:.1f}")]):
                x = 53+i*225
                if i:
                    left, right = x-46, x-6
                    reach = min(1., max(0., p*3-i+1))
                    if reach:
                        c.line([(left, 288), (left+(right-left)*reach, 288)], MINT, 3)
                if p*3 >= i:
                    c.box((x, 238, x+179, 338), "#2B5650", 10)
                    c.text(x+12, 260, key, 17, WHITE)
                    c.text(x+12, 306, value, 24, MINT, "bold")
            c.text(53, 391, "The leaf averages demand in similar training examples.", 18, WHITE)
            c.rail("History available", origin.strftime("%b %Y"), "Last observed month", 198)
            c.rail("Forecast due", series.index[0].strftime("%b %Y"), "Before sales are known", 316)
            note = "Follow one tree using only information available at the forecast date."
        else:
            p = min(1., (t-.30)/.62)
            index = int(p*(n-1))
            c.legend([("Tree estimate", BLUE, "dot"), ("Forest mean", MINT, "ring")])
            labels = [str(i+1) if i in (0, 29, 59, 89, n-1) else "" for i in range(n)]
            chart = Plot(c, low, high, range(low, high+1, 20), labels)
            for i in range(index+1):
                c.mark(chart.x(i), chart.y(estimates[i]), BLUE, r=3)
            chart.trace(means, p*(n-1), MINT, "ring", dots=False)
            c.rail("Trees included", f"{index+1} / {n}", "Each dot is one estimate", 198)
            c.rail("Average estimate", f"{means[index]:.1f}", "Cases for next month", 316)
            note = "The final forecast averages all trees. Their spread shows disagreement."
        return c.finish(note, "Fictional seasonal data  /  Same fitted forest as the backtest", t)
    return frame


def month_phase(t, n):
    moment = min(t*n, n-.000001)
    i = int(moment)
    return i, moment-i


def forecast_clip():
    _, _, series = replay()
    months = series.index
    low, high = 50*floor(series.min().min()/50), 50*ceil(series.max().max()/50)

    def frame(t):
        i, phase = month_phase(t, len(months))
        c = Card("02  /  FORECAST REPLAY", "What did we expect to sell?",
                 f"{ITEM}   ·   Three one-month-ahead forecasts   ·   Demand in cases")
        c.legend([*MODELS.values(), ACTUAL])
        chart = Plot(c, low, high, range(low, high+1, 50), months.strftime("%b"))
        x = chart.x(i)
        c.box((x-10, 205, x+10, 390), "#285550", 8)
        c.line([(x, 207), (x, 386)], "#6D8D7E", 1)
        for key, (_, color, shape) in MODELS.items():
            chart.trace(series[key].to_numpy(), i-1+min(1., phase/.36) if i else 0, color, shape)
        seen = phase >= .68
        actual_pos = i-1 + np.clip((phase-.44)/.24, 0, 1)
        chart.trace(series.actual.to_numpy(), actual_pos if i or seen else -1, WHITE, "dot")
        c.text(783, 180, months[i].strftime("%B %Y"), 23, INK, "bold")
        row = series.iloc[i]
        for j, (key, (name, _, _)) in enumerate(MODELS.items()):
            c.text(784, 230+32*j, name, 18)
            c.text(1014, 230+32*j, f"{row[key]:.1f}", 21, INK, "mono", "rm")
        c.line([(784, 315), (1014, 315)], "#B1C2B6", 1)
        c.text(784, 345, "Actual", 20, INK, "bold")
        c.text(1014, 345, f"{row.actual:.0f}" if seen else "Pending", 23, INK, "bold", "rm")
        best = min(MODELS, key=lambda key: abs(row[key]-row.actual))
        c.text(783, 401, f"Closest · {MODELS[best][0]}" if seen else "Forecasts come first", 18, MUTED)
        note = "Watch the colored estimates arrive before the white demand dot."
        if not seen and months[i].month in (6, 10):
            note = f"{months[i]:%B}  /  You need to book packaging. Which estimate would you take to the buyer?"
        if seen:
            c.halo(x, chart.y(row.actual), 9+5*(phase-.68)/.32, WHITE)
            note = (f"{months[i]:%B}  /  {MODELS[best][0]} came closest. "
                    f"Estimated {row[best]:.1f} cases. Customers needed {row.actual:.0f}.")
        return c.finish(note,
                        "Fictional seasonal data  /  Lines connect monthly quantities", t)
    return frame


def backtest_clip():
    _, rows, series = replay()
    months = series.index
    errors = rows.groupby(["target_month", "model"]).miss.sum().unstack().cumsum()
    scores = {key: np.r_[0., errors[key]] for key in MODELS}
    counts = rows.groupby("target_month").item_id.nunique().cumsum()
    high = 500*ceil(errors.max().max()/500)

    def frame(t):
        i, phase = month_phase(t, len(months))
        c = Card("03  /  ROLLING BACKTEST", "Could we have known that then?",
                 "Six products per month   ·   Total absolute error in cases   ·   Lower is better")
        c.legend(list(MODELS.values()))
        chart = Plot(c, 0, high, range(0, high+1, 500), ["Start", *months.strftime("%b")])
        x = chart.x(i+1)
        c.box((x-9, 205, x+9, 390), "#285550", 8)
        position = i + np.clip((phase-.32)/.42, 0, 1)
        for key, (_, color, shape) in MODELS.items():
            chart.trace(scores[key], position, color, shape)
        origin = months[i] - pd.DateOffset(months=1)
        c.text(784, 182, "Train through", 17, MUTED)
        c.text(783, 215, origin.strftime("%b %Y"), 29, INK, "bold")
        c.text(784, 263, "Forecast next", 17, MUTED)
        c.text(783, 296, months[i].strftime("%b %Y"), 29, INK, "bold")
        complete = int(counts.iloc[i]) if phase >= .74 else (int(counts.iloc[i-1]) if i else 0)
        c.text(784, 351, "Item-months scored", 17, MUTED)
        c.text(783, 388, f"{complete} / {counts.iloc[-1]}", 31, INK, "bold")
        note = "Fit through the cutoff, forecast the next month, then count each miss once."
        if complete == counts.iloc[-1]:
            c.box((762, 150, 1040, 438), SOFT, 18)
            c.text(783, 181, f"All {complete} outcomes", 22, INK, "bold")
            c.text(783, 218, "Total cases of error", 18, MUTED)
            for j, key in enumerate(errors.iloc[-1].sort_values().index):
                name, color, shape = MODELS[key]
                y = 271+51*j
                c.box((781, y-13, 806, y+13), DARK, 6)
                c.mark(794, y, color, shape, 5)
                c.text(816, y, name, 18, INK)
                c.text(1020, y, f"{scores[key][-1]:,.0f}", 23, INK, "mono", "rm")
            note = "Ridge had the smallest total miss across these six fictional products."
        return c.finish(note,
                        "Fictional seasonal data  /  All three methods face the same 72 outcomes", t)
    return frame


def time_clip():
    reps, before, upkeep = 10, 60, 1  # Illustrative minutes per rep and monthly support hours.
    minutes = (15, 30, 45)
    hours = [(before-review)*reps/60-upkeep for review in minutes]
    months = np.arange(13)
    styles = [(f"{m} min review", color, shape) for m, color, shape in zip(minutes,
              (MINT, GOLD, BLUE), ("ring", "square", "triangle"))]

    def frame(t):
        position = 12*t
        c = Card("04  /  PLANNING TIME", "What could the team do with the time?",
                 "Example budget   ·   Cumulative hours available for customer work over 12 cycles")
        c.legend(styles)
        chart = Plot(c, 0, 80, range(0, 81, 20), ["Start", *map(str, months[1:])])
        for rate, (_, color, shape) in zip(hours, styles):
            chart.trace(months*rate, position, color, shape)
        c.rail("Current monthly effort", f"{reps} hours", f"{reps} reps × {before} minutes", 193)
        c.rail("At 30 min per rep", f"{hours[1]*int(position):.0f} hours", "After completed cycles", 314)
        return c.finish("Each new cycle includes one extra hour to prepare and maintain the forecast.",
                        "Illustrative capacity estimate  /  Measure entry, review and upkeep in a pilot", t)
    return frame


CLIPS = {"forest": forest_clip, "forecasts": forecast_clip, "backtest": backtest_clip, "time": time_clip}


def render(name):
    frame = CLIPS[name]()
    # Sample early, middle and final colors once to avoid palette flicker on the chart.
    sample = Image.new("RGB", (532, 257*6))
    for i, t in enumerate((0., .18, .37, .66, .88, 1.)):
        sample.paste(frame(t).resize((532, 257)), (0, i*257))
    palette = scene_palette(sample, 192)
    steps = 144 if name in ("forecasts", "backtest") else 100
    frames = [frame(i/steps).quantize(palette=palette, dither=Image.Dither.NONE) for i in range(steps+1)]
    durations = [80] * len(frames)
    durations[0], durations[-1] = 650, 2600
    if name == "forest":
        durations[26] = 1600
    if name in ("forecasts", "backtest"):
        for idx in (11, 71, 119):
            durations[idx] = 800
    if name == "forecasts":
        # Leave time to choose an estimate, then read the outcome in June and October.
        for month_index in (5, 9):
            start = month_index * (steps // 12)
            durations[start+5] = 1800
            durations[start+11] = 2000
    path = ROOT / "docs" / f"forecast-card-{name}.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], loop=0, disposal=1,
                   duration=durations, optimize=True)
    print(f"{path.name}  {path.stat().st_size:,} bytes", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--card", choices=CLIPS, help="Render a single card")
    selected = parser.parse_args().card
    for name in ([selected] if selected else CLIPS):
        render(name)

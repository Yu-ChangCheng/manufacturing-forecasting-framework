"""Render the two README stories from the public fixtures. Run from the repo root."""

from functools import lru_cache
from math import ceil, floor
from pathlib import Path

import matplotlib
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from mfg_forecast.core import backtest, load_history
from mfg_forecast.pilot import score_pilot


ROOT = Path(__file__).resolve().parents[1]
SIZE = (1024, 464)
INK, PAPER, GREEN, MINT = "#173A39", "#FAF8F1", "#124C48", "#AFE6C0"
RUST, PEACH, MUTED = "#844329", "#F5CAA6", "#506765"
FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"


@lru_cache(maxsize=None)
def font(size, face):
    file = {"normal": "DejaVuSans", "bold": "DejaVuSans-Bold",
            "title": "DejaVuSerif", "mono": "DejaVuSansMono"}[face]
    return ImageFont.truetype(str(FONT_DIR / (file + ".ttf")), size)


def label(draw, x, y, words, size=20, color=INK, face="normal", anchor="la"):
    draw.text((x, y), words, font=font(size, face), fill=color, anchor=anchor)


def stage(section, heading, lines, scene, progress, *, pilot=False):
    image = Image.new("RGB", SIZE, PAPER)
    d = ImageDraw.Draw(image)
    accent = RUST if pilot else GREEN
    d.rounded_rectangle((465, 20, 1003, 409), radius=23, fill=PEACH if pilot else GREEN)
    label(d, 36, 35, "DEMAND FORECAST LAB", 15, accent, "bold")
    label(d, 36, 80, section, 16, accent, "mono")
    for i, row in enumerate(heading):
        label(d, 33, 114 + 55*i, row, 43, INK, "title")
    for i, row in enumerate(lines):
        label(d, 36, 256 + 30*i, row, 21)
    d.line((36, 414, 433, 414), fill="#CCD5CD", width=1)
    label(d, 36, 427, "Fictional purchasing pilot" if pilot else "Fictional packaging demand", 16, MUTED)
    for i in range(3):
        x = 805 + i*68
        d.rounded_rectangle((x, 437, x+58, 441), radius=2, fill="#D8DED7")
        fraction = 1 if i < scene else progress if i == scene else 0
        if fraction:
            d.rounded_rectangle((x, 437, x + max(1, round(58*fraction)), 441), radius=2, fill=accent)
    return image, d


def carton(d, x, y, n):
    # The three faces share edges so their tape and item labels travel with the belt.
    d.polygon([(x,y),(x+30,y-14),(x+79,y-3),(x+50,y+12)], fill="#F4D1A1")
    d.polygon([(x,y),(x+50,y+12),(x+50,y+62),(x,y+49)], fill="#D5A876")
    d.polygon([(x+50,y+12),(x+79,y-3),(x+79,y+47),(x+50,y+62)], fill="#AF7E56")
    d.polygon([(x+19,y+5),(x+28,y+7),(x+58,y-8),(x+49,y-10)], fill="#FCEDD4")
    d.polygon([(x+19,y+5),(x+28,y+7),(x+28,y+22),(x+19,y+20)], fill="#F1E4CE")
    label(d, x+5, y+20, f"{n:02}", 16, "#483925", "bold")


def belt(d, p):
    label(d, 495, 48, "PACKING LINE", 17, MINT, "mono")
    # Roof lights, loading bays, and the moving belt give the opening a physical setting.
    for x in (520, 674, 828):
        d.line((x+40, 88, x+40, 112), fill="#78A69A", width=2)
        d.polygon([(x+20, 122),(x+30,111),(x+52,111),(x+62,122)], fill="#93B9A8")
        d.line((x+24,125,x+58,125), fill="#F1DBA4", width=3)
        d.rounded_rectangle((x,153,x+102,220), radius=4, fill="#255D55")
        d.line((x+51,153,x+51,220), fill=GREEN, width=4)
    d.rounded_rectangle((489,304,980,339), radius=17, fill="#92B5A7")
    d.rounded_rectangle((495,310,974,333), radius=12, fill="#285F58")
    for i in range(19):
        x=503+i*25
        d.ellipse((x,316,x+10,326), fill="#A0C4B0")
    for x in (530, 722, 923):
        d.line((x,340,x,367), fill="#86A99C", width=5)
    for i in range(4):
        carton(d, 494+108*i+round(58*p), 243, i+1)
    label(d, 495, 373, "Next month's order is still open.", 17, "#E2EEE2")


def draw_series(d, coords, p, color, width):
    edge = p * (len(coords)-1)
    points = coords[:int(edge)+1]
    if int(edge) < len(coords)-1:
        x, y = coords[int(edge)]
        xx, yy = coords[int(edge)+1]
        frac = edge-int(edge)
        points = points + [(x + frac*(xx-x), y + frac*(yy-y))]
    if len(points) >= 2:
        d.line(points, fill=color, width=width, joint="curve")
    x, y = points[-1]
    d.ellipse((x-4,y-4,x+4,y+4), fill=color)


def buying_story():
    history = load_history(ROOT / "examples/synthetic_rf_demo.csv")
    results = backtest(history, models=("seasonal_naive", "random_forest"), origins=6)
    results["miss"] = (results.actual_qty - results.forecast_qty).abs()
    total = results.groupby("model").miss.sum()
    item = results[results.item_id == "DEMO-01"]
    miss = item.groupby("model").miss.sum()
    series = item.pivot(index="target_month", columns="model", values="forecast_qty")
    series["actual"] = item.drop_duplicates("target_month").set_index("target_month").actual_qty
    def frame(scene, p):
        if scene == 0:
            page, d = stage("At the packing line", ["Would you switch", "all six products?"],
                            ["A buyer plans one month ahead.", "She replays six past months before",
                             "changing the forecast she uses."], scene, p)
            belt(d, p)
        elif scene == 1:
            page, d = stage("The first answer", ["The forest wins", "across the plant."],
                            ["Add up the misses across all six", "products. The new method looks",
                             "worth trying. But which item?"], scene, p)
            label(d, 495, 50, "TOTAL CASES MISSED", 18, MINT, "mono")
            for i, (model, name, color) in enumerate([("seasonal_naive","Same month last year",PEACH),
                                                     ("random_forest","Random Forest",MINT)]):
                y = 117 + i*104
                label(d, 495, y, name, 22, PAPER)
                label(d, 964, y-8, f"{total[model]:.0f}", 30, color, "bold", "ra")
                d.rounded_rectangle((495,y+46,962,y+62), radius=8, fill="#34655E")
                width = max(2, round(467*total[model]/total.max()*p))
                d.rounded_rectangle((495,y+46,495+width,y+62), radius=8, fill=color)
            label(d, 495, 348, "Shorter bar = fewer missed cases", 18, "#D5E7DD")
        else:
            page, d = stage("The item on the order", ["Keep last year’s", "rule for this one."],
                            ["On DEMO-01 the rule missed by", f"{miss['seasonal_naive']:.0f} cases. The forest missed by {miss['random_forest']:.0f}.",
                             "The buyer keeps the closer forecast", "for this product’s next trial."], scene, p)
            label(d, 495, 49, "DEMO-01  /  CASES PER MONTH", 17, MINT, "mono")
            low = floor(series.min().min()/20)*20
            high = ceil(series.max().max()/20)*20
            def ordinate(value):
                return 287 - 156*(value-low)/(high-low)
            for value in range(low, high+1, 20):
                y = ordinate(value)
                d.line((543,y,961,y),fill="#3A6C63")
                label(d,532,y,str(value),14,"#C9DED2","mono","rm")
            for i, month in enumerate(series.index):
                label(d,543+83*i,305,month.strftime("%b"),15,"#CBDFD3","normal","ma")
            lines = [("actual","Demand",PAPER), ("seasonal_naive","Last year",PEACH),
                     ("random_forest","Forest",MINT)]
            for i, (column, name, color) in enumerate(lines):
                points = [(543+83*j, ordinate(v)) for j,v in enumerate(series[column])]
                draw_series(d, points, p, color, 4 if i else 7)
                x = 495+i*163
                d.line((x,365,x+20,365),fill=color,width=4)
                label(d,x+28,365,name,17,color,anchor="lm")
        return page
    return frame


def tally_cartons(d, row, p):
    count = round(row.actual_qty * p)
    label(d, 501, 47, "CARTONS REQUESTED", 18, RUST, "mono")
    label(d, 499, 75, str(count), 59, INK, "bold")
    label(d, 501, 157, "Each full block represents 10 cartons", 18)
    for i in range(ceil(row.actual_qty / 10)):
        x, y = 502 + 78*(i % 6), 210 + 50*(i // 6)
        d.rounded_rectangle((x,y,x+60,y+37), radius=4, fill="#FAE8D3", outline="#AA7657", width=1)
        fraction = max(0, min((count - 10*i) / 10, 1))
        if fraction:
            d.rounded_rectangle((x,y,x+round(60*fraction),y+37), radius=4, fill=RUST)
            if fraction >= .55:
                d.rectangle((x+25,y,x+32,y+11),fill="#E9C499")
    if p == 1:
        label(d, 501, 345, f"Last year’s miss: {row.reference_error:.0f}", 21, INK, "bold")
        label(d, 765, 345, f"Model’s miss: {row.challenger_error:.0f}", 21, INK, "bold")


def pilot_story():
    pilot = score_pilot(pd.read_csv(ROOT / "examples/packaging_pilot.csv")).set_index("item_id")
    carton_row, tray = pilot.loc["Carton A"], pilot.loc["Tray B"]
    def frame(scene, p):
        if scene == 0:
            page, d = stage("Before orders close", ["What would you", "put on the order?"],
                            [f"Last year suggests {carton_row.reference_qty:.0f} cartons.", f"The model suggests {carton_row.challenger_qty:.0f}.",
                             "The buyer saves both estimates."], scene, p, pilot=True)
            title, product = "Forecast sheet", "Carton A"
            entries = [("Last year", carton_row.reference_qty), ("Model", carton_row.challenger_qty),
                       ("Units ordered", carton_row.order_qty)]
        elif scene == 1:
            page, d = stage("At month end", ["The orders", "come in."],
                            [f"Customers needed {carton_row.actual_qty:.0f} cartons.",
                             "The buyer opens the saved sheet", "and checks both forecasts."], scene, p, pilot=True)
            tally_cartons(d, carton_row, p)
            return page
        else:
            page, d = stage("At the next meeting", ["The tray changes", "the conversation."],
                            [f"The model helped by {carton_row.error_reduction:.0f} units on", f"cartons. It missed by {abs(tray.error_reduction):.0f} more on trays.",
                             "Which item would you pilot again?"], scene, p, pilot=True)
            title, product = "Change in error", "Positive = fewer units missed"
            entries = [("Carton A",carton_row.error_reduction), ("Tray B",tray.error_reduction),
                       ("Combined",pilot.error_reduction.sum())]
        # A single sheet feeds upward, then the entries appear in reading order.
        top = 42 + round(14*(1-p)**3)
        d.rounded_rectangle((508,top+8,968,top+342),radius=9,fill="#DDAE8D")
        d.rounded_rectangle((502,top,962,top+334),radius=8,fill="#FFFCF3")
        for x in range(506,960,14):
            d.polygon([(x,top+335),(x+6,top+329),(x+12,top+335)],fill=PEACH)
        label(d, 529, top+19, "DECEMBER 2025", 16, RUST, "mono")
        label(d, 528, top+48, title, 32, INK, "title")
        label(d, 530, top+99, product, 18, MUTED)
        for x in range(530,929,15):
            d.line((x,top+138,x+7,top+138),fill="#B8BDB0",width=2)
        for i, (name, value) in enumerate(entries):
            y = top+155+55*i
            label(d, 530, y+4, name, 21, INK)
            if p >= (i+1)*.18:
                text = f"{value:+.0f}" if scene == 2 else f"{value:.0f}"
                label(d, 931, y-2, text, 28, GREEN if value >= 0 else RUST, "bold", "ra")
            else:
                d.line((900,y+24,930,y+24),fill="#BEC3B7",width=2)
        return page
    return frame


def save_story(filename, renderer):
    frames, durations = [], []
    for scene in range(3):
        for index in range(21):
            frames.append(renderer(scene, index / 20))
            durations.append(100 if index < 20 else 4200)
    # A shared palette keeps the text and line colors stable between frames.
    sample = Image.new("RGB", (512, 232*3))
    for i in range(3):
        sample.paste(frames[21*i+20].resize((512,232)), (0,i*232))
    palette = sample.quantize(colors=160)
    frames = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in frames]
    frames[0].save(ROOT / "docs" / filename, save_all=True, append_images=frames[1:],
                   duration=durations, loop=0, optimize=True, disposal=1)


if __name__ == "__main__":
    save_story("packing-line-story.gif", buying_story())
    save_story("purchasing-pilot-story.gif", pilot_story())

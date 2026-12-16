"""Render the two README stories from the public fixtures. Run from the repo root."""

from functools import lru_cache
from math import ceil, floor
from pathlib import Path

import matplotlib
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from mfg_forecast.core import backtest, load_history
from mfg_forecast.pilot import score_pilot
from mfg_forecast.order_check import COST_COLORS, DEMO_ASSUMPTIONS, STEPS, order_scenarios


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
    steps = 6 if pilot else 5
    label(d, 36, 80, f"{scene + 1}/{steps}   {section}", 17, accent, "mono")
    for i, row in enumerate(heading):
        label(d, 33, 114 + 55*i, row, 43, INK, "title")
    for i, row in enumerate(lines):
        label(d, 36, 256 + 30*i, row, 21)
    d.line((36, 414, 433, 414), fill="#CCD5CD", width=1)
    label(d, 36, 427, "Fictional purchasing pilot" if pilot else "Fictional packaging demand", 16, MUTED)
    for i in range(steps):
        x = 996 - (steps-i)*44
        d.rounded_rectangle((x, 437, x+36, 441), radius=2, fill="#D8DED7")
        fraction = 1 if i < scene else progress if i == scene else 0
        if fraction:
            d.rounded_rectangle((x, 437, x + max(1, round(36*fraction)), 441), radius=2, fill=accent)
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
    by_item = results.groupby(["item_id", "model"]).miss.sum().unstack()
    gain = by_item.seasonal_naive - by_item.random_forest
    def frame(scene, p):
        if scene == 0:
            page, d = stage("At the packing line", ["Would you switch", "all six products?"],
                            ["Replay six monthly orders."], scene, p)
            belt(d, p)
        elif scene == 1:
            page, d = stage("The first answer", ["The forest wins", "across the plant."],
                            [f"{total['seasonal_naive']-total['random_forest']:.0f} fewer cases missed.", "Now check each product."], scene, p)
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
        elif scene == 2:
            page, d = stage("Check coverage", ["Who actually", "improved?"],
                            [f"Only {gain.gt(0).sum()} of {len(gain)} products.", "Look closer at DEMO-01."], scene, p)
            label(d, 495, 50, "CASES OF ERROR AVOIDED", 18, MINT, "mono")
            for i,(sku,value) in enumerate(gain.items()):
                x, y = 495 + 160*(i%3), 117 + 105*(i//3)
                picked = i == 0 and p > .45
                d.rounded_rectangle((x,y,x+143,y+86), 9, fill="#295D55", outline=PAPER if picked else "#47756B", width=3)
                label(d,x+12,y+8,sku,16,PAPER)
                if p >= i/12:
                    label(d,x+12,y+34,f"{value:+.0f}",26,MINT if value>0 else PEACH,"bold")
            label(d,495,351,"+  Forest closer       −  Last year closer",19,PAPER)
        elif scene == 3:
            page, d = stage("Inspect DEMO-01", ["Follow the", "monthly orders."],
                            ["Which line stays closer", "to actual demand?"], scene, p)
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
        else:
            page, d = stage("Choose the trial", ["Keep last year’s", "rule for DEMO-01."],
                            [f"{miss['random_forest']-miss['seasonal_naive']:.0f} fewer cases missed.", "Save both forecasts next cycle."], scene, p)
            label(d,495,52,"DEMO-01  /  TOTAL MISS",18,MINT,"mono")
            for i,(method,name) in enumerate([("random_forest","Random Forest"),("seasonal_naive","Last year")]):
                y=122+i*103
                picked=i==1 and p>.36
                d.rounded_rectangle((493,y,974,y+77),12,fill=MINT if picked else "#285C55")
                color=INK if picked else PAPER
                label(d,515,y+22,name,23,color)
                label(d,950,y+16,f"{miss[method]:.0f} cases",28,color,"bold","ra")
        return page
    return frame


def receipt_rows(d, title, entries, p, selected):
    label(d, 499, 50, title, 18, RUST, "mono")
    for i, (name, value) in enumerate(entries):
        y = 107 + i * 88
        active = i == selected and p > .48
        d.rounded_rectangle((493, y, 975, y+69), 10, fill=GREEN if active else "#FFFAEE")
        color = PAPER if active else INK
        label(d, 511, y+19, name, 21, color)
        if p >= .12*i:
            label(d, 952, y+12, value, 29, color, "bold", "ra")


def cost_bars(d, rows, p):
    label(d, 499, 52, "MODELED COST THIS CYCLE", 18, RUST, "mono")
    scale = 453 / max(row.cost for _, row in rows)
    for i, (name, row) in enumerate(rows):
        y = 117 + i*104
        label(d, 501, y, name, 22)
        label(d, 958, y-6, f"${row.cost:.0f}", 29, INK, "bold", "ra")
        x = 502
        for column, color in COST_COLORS.items():
            width = row[column]*scale*p
            if width >= 1:
                d.rectangle((x, y+44, x+width, y+61), fill=color)
            x += width
    for i, (color, name) in enumerate(zip(COST_COLORS.values(), ["Stock left", "Shortage", "Freight"])):
        x = 502 + i*156
        d.rectangle((x, 345, x+14, 359), fill=color)
        label(d, x+20, 340, name, 16)


def shipment(d, delayed, short, p):
    label(d, 499, 49, "DELIVERY WINDOW", 18, RUST, "mono")
    x = 513 + round(237*p)
    y = 182
    d.line((503,y+45,959,y+45), fill="#97765D", width=3)
    d.rounded_rectangle((x,y-18,x+53,y+20), 4, fill=GREEN)
    d.polygon([(x+54,y-6),(x+71,y-6),(x+81,y+7),(x+81,y+20),(x+54,y+20)], fill=INK)
    for wheel in (x+12, x+62):
        d.ellipse((wheel,y+12,wheel+15,y+27), fill=INK)
    d.line((865,128,865,248),width=3,fill=RUST)
    label(d,865,95,"Order due",18,RUST,"bold","ma")
    label(d,505,277,f"{delayed:.0f} units delayed",25,INK)
    if p > .45:
        d.rounded_rectangle((501,329,960,382),10,fill=RUST)
        label(d,520,340,f"{short:.0f} units short this cycle",23,PAPER,"bold")


def pilot_story():
    pilot = score_pilot(pd.read_csv(ROOT / "examples/packaging_pilot.csv")).set_index("item_id")
    carton_row = pilot.loc["Carton A"]
    forecast, demand = carton_row.challenger_qty, carton_row.actual_qty
    assumptions = DEMO_ASSUMPTIONS
    stock, inbound = assumptions["on_hand"], assumptions["inbound"]
    table = order_scenarios(forecast, demand, **assumptions)
    full, net, late, rush = (table.loc[s] for s in STEPS)
    breakeven = (late.cost - rush.holding_cost - rush.shortage_cost) / rush.expedited

    def frame(scene, p):
        if scene == 0:
            page, d = stage("Forecast", ["How many cartons", "should we buy?"],
                            ["Start with the saved estimate."], scene, p, pilot=True)
            receipt_rows(d, "CARTON A  /  BEFORE ORDERING",
                         [("Last year", f"{carton_row.reference_qty:.0f}"), ("Model", f"{forecast:.0f}"), ("Actual demand", "Pending")], p, 1)
        elif scene == 1:
            page, d = stage("Count supply", ["Order the gap."],
                            [f"{forecast:.0f} forecast − {stock} on hand", f"− {inbound} due = {net.ordered:.0f} to buy."], scene, p, pilot=True)
            receipt_rows(d, "PURCHASE ORDER", [("In stock",str(stock)), ("Receipt due",str(inbound)),
                         ("New order",f"{net.ordered:.0f}")], p, 2)
        elif scene == 2:
            page, d = stage("Check excess", ["Less stock", "to carry."],
                            [f"Test demand of {demand:.0f} cartons.", f"Closing stock costs ${assumptions['holding']:g} per unit."], scene, p, pilot=True)
            cost_bars(d, [(f"Buy {full.ordered:.0f} · {full.left:.0f} left", full),
                          (f"Buy {net.ordered:.0f} · {net.left:.0f} left", net)], p)
        elif scene == 3:
            page, d = stage("Stress the receipt", ["The shipment", "slips."],
                            [f"The {net.ordered:.0f}-unit order is fixed.", f"Only {late.available:.0f} units are available."], scene, p, pilot=True)
            shipment(d, assumptions["delayed"], late.short, p)
        elif scene == 4:
            page, d = stage("Price the options", ["Wait or expedite?"],
                            [f"${assumptions['shortage']:g} per unit short.", f"${assumptions['expedite']:g} extra per unit expedited.",
                             f"${assumptions['holding']:g} per unit left."], scene, p, pilot=True)
            cost_bars(d, [("Wait for receipt",late), (f"Expedite {rush.expedited:.0f} units",rush)], p)
        else:
            page, d = stage("Decide", ["Check the", "freight quote."],
                            [f"Below ${breakeven:g}/unit, expedite.", f"At ${breakeven:g}/unit, the costs tie."], scene, p, pilot=True)
            receipt_rows(d, "IF ALL DELAYED UNITS CAN ARRIVE",
                         [("Extra freight", f"${rush.expedite_cost:.0f}"), ("Stock left", f"${rush.holding_cost:.0f}"),
                          ("Less cost vs waiting", f"${late.cost-rush.cost:.0f}")], p, 2)
        return page
    return frame


def save_story(filename, renderer, scenes):
    frames, durations = [], []
    for scene in range(scenes):
        for index in range(21):
            frames.append(renderer(scene, index / 20))
            durations.append(100 if index < 20 else 2500)
    # A shared palette keeps the text and line colors stable between frames.
    sample = Image.new("RGB", (512, 232*scenes))
    for i in range(scenes):
        sample.paste(frames[21*i+20].resize((512,232)), (0,i*232))
    palette = sample.quantize(colors=160)
    frames = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in frames]
    frames[0].save(ROOT / "docs" / filename, save_all=True, append_images=frames[1:],
                   duration=durations, loop=0, optimize=True, disposal=1)


if __name__ == "__main__":
    save_story("packing-line-story.gif", buying_story(), 5)
    save_story("purchasing-pilot-story.gif", pilot_story(), 6)

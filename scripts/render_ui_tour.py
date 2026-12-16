"""After capture_ui_tour.cjs, run python scripts/render_ui_tour.py from the repository root."""

import json
from math import pi, sin

import pandas as pd
from PIL import Image, ImageDraw

from mfg_forecast.core import backtest, load_history
from mfg_forecast.diagnostics import paired_directional_misses
from mfg_forecast.order_check import DEMO_ASSUMPTIONS, order_scenarios
from mfg_forecast.selection import check_models, guided_models
from parcel_sprite import parcel
from render_planning_stories import GREEN, INK, MINT, MUTED, PAPER, PEACH, ROOT, RUST, label


CAPTURES = ROOT / "outputs/ui-tour"
DOCS = ROOT / "docs"
CREAM = "#FFFDF6"
TOUR = [
    ("workspace", "Start with the seasonal demo", "Run the example with six fictional packaging products."),
    ("item", "Pick the product you buy", "Choose DEMO-04. This selection follows you through the order check."),
    ("priority", "Price a low forecast", "At eight points per unit below demand, last year's rule comes out ahead."),
    ("reveal", "Make a call, then reveal demand", "In Past forecasts, turn on the monthly replay and reveal the actual quantity."),
    ("order", "Check the supplier's quote", "Order check prices waiting and expediting for the same demand and stock."),
    ("save", "Save the forecasts before orders close", "Open Future forecast, expand Save a pilot and download the sheet."),
    ("review", "Come back when the month closes", "In Pilot review, open that CSV and enter actual demand to score the forecasts."),
]


def save_loop(name, scene_count, render, steps=20, hold=2200):
    samples = [render(i, p) for i in range(scene_count) for p in (0., .6, 1.)]
    width, height = samples[0].size
    strip = Image.new("RGB", (width//2, height//2*len(samples)))
    for i, frame in enumerate(samples):
        strip.paste(frame.resize((width//2, height//2)), (0, i*(height//2)))
    palette = strip.quantize(colors=224)
    frames, times = [], []
    for i in range(scene_count):
        for step in range(steps+1):
            frame = render(i, step/steps)
            frames.append(frame.quantize(palette=palette, dither=Image.Dither.NONE))
            times.append(hold if step == steps else 80)
    path = DOCS / name
    frames[0].save(path, save_all=True, append_images=frames[1:], loop=0, disposal=1,
                   duration=times, optimize=True)
    print(f"{name}  {path.stat().st_size:,} bytes", flush=True)


def walkthrough():
    captures = {s["name"]: s for s in json.loads((CAPTURES / "scenes.json").read_text())}
    photos = []
    for name, _, _ in TOUR:
        top = captures[name]["top"]
        with Image.open(CAPTURES / f"{name}.png") as shot:
            photos.append(shot.convert("RGB").crop((20, top, 980, top+340)))

    def frame(i, p):
        name, title, caption = TOUR[i]
        scene = captures[name]
        page = Image.new("RGB", (1000, 506), PAPER)
        d = ImageDraw.Draw(page)
        label(d, 21, 17, "DEMAND FORECAST LAB   /   APP WALKTHROUGH", 14, MUTED, "mono")
        label(d, 19, 39, title, 32, INK, "title")
        label(d, 975, 42, f"{i+1} / {len(TOUR)}", 18, MUTED, "mono", "ra")
        d.rounded_rectangle((17, 88, 983, 433), 8, fill="#CED8CD")
        page.paste(photos[i], (20, 91))
        b = scene["box"]
        x, y = b["x"], 91+b["y"]-scene["top"]
        end = min(x+b["width"], 977)
        d.rounded_rectangle((max(21, x-3), y-3, end, y+b["height"]+3), 6, outline="#BF6544", width=2)
        # The pointer approaches the active control and leaves its text visible.
        ease = 1-(1-min(1, p/.65))**3
        cx = max(x+7, end-min(36, b["width"]*.18)) + (1-ease)*17
        cy = y+b["height"]*.70 + (1-ease)*19
        if .35 < p < .78:
            r = 4+17*(p-.35)/.43
            d.ellipse((cx-r, cy-r, cx+r, cy+r), outline=RUST, width=2)
        d.polygon([(cx,cy),(cx+3,cy+18),(cx+8,cy+12),(cx+13,cy+21),
                   (cx+17,cy+19),(cx+12,cy+10),(cx+20,cy+8)], fill=GREEN, outline=CREAM)
        label(d, 22, 450, caption, 19, INK)
        for j in range(len(TOUR)):
            xdot = 24+j*18
            d.ellipse((xdot, 486, xdot+8, 494), fill=GREEN if j <= i else "#CED9CE")
        parcel(page, (919+35*ease, 469), 57, p)
        return page
    return frame


def mini(title, context, setting):
    page = Image.new("RGB", (760, 316), PAPER)
    d = ImageDraw.Draw(page)
    label(d, 20, 14, context, 14, MUTED, "mono")
    label(d, 18, 37, title, 32, INK, "title")
    d.rounded_rectangle((18, 92, 300, 253), 15, fill=GREEN)
    label(d, 34, 107, setting, 19, MINT, "bold")
    d.rounded_rectangle((312, 92, 742, 253), 15, fill="#E9EEE3")
    return page, d


def score_bars(d, entries, maximum, p):
    for j, (name, value, formatted) in enumerate(entries):
        y = 108+72*j
        label(d, 329, y, name, 18, INK)
        label(d, 723, y-3, formatted, 21, INK, "bold", "ra")
        d.rounded_rectangle((330, y+32, 723, y+43), 5, fill="#D0D9CC")
        length = (1-(1-p)**3)*393*value/maximum
        if length >= 2:
            d.rounded_rectangle((330, y+32, 330+length, y+43), 5,
                                fill=("#52816F", "#A75B38")[j])


def priority_loop():
    history = load_history(ROOT / "examples/synthetic_rf_demo.csv")
    models = guided_models(history.groupby("item_id").size(), 6, 1)
    rows = backtest(history, origins=6, models=("naive", "seasonal_naive", *models))
    check = check_models(rows)
    later = rows[rows.item_id.eq("DEMO-04") & rows.target_month.isin(check.errors.index)]
    misses, _ = paired_directional_misses(later, check.reference, check.candidate)
    labels = {"ridge": "Direct ridge", "seasonal_naive": "Same month last year"}
    weights = (1, 3, 8)
    maximum = (misses.below*max(weights) + misses.above).max()

    def frame(i, p):
        weight = weights[i]
        points = weight*misses.below + misses.above
        page, d = mini("Which forecast earns the lower score?", "DEMO-04   /   FICTIONAL CHECK MONTHS",
                       f"{weight}× for a unit too low")
        d.line((37, 231, 280, 231), fill="#71A896", width=2)
        parcel(page, (138+8*sin(pi*p), 191), 89, p)
        # One bead per penalty point makes the 1x, 3x and 8x settings visible.
        for k in range(weight):
            x = 225+15*(k%3)
            y = 218-15*(k//3)-round(12*(1-min(1, p*3)))
            if p*12 >= k:
                d.ellipse((x, y, x+11, y+11), fill=PEACH)
        score_bars(d, [(labels[m], v, f"{v:,.1f}") for m,v in points.items()], maximum, p)
        label(d, 20, 264, f"{labels[points.idxmin()]} has the lower penalty.", 22, INK, "bold")
        label(d, 20, 293, "One unit too high always costs one point. Lower total points wins.", 16, MUTED)
        return page
    return frame


def freight_loop():
    row = pd.read_csv(ROOT / "examples/packaging_pilot.csv").set_index("item_id").loc["Carton A"]
    quotes = (3, 6, 7)
    trials = [order_scenarios(row.challenger_qty, row.actual_qty,
                              **(DEMO_ASSUMPTIONS | {"expedite": q})).iloc[-2:] for q in quotes]
    maximum = max(t.cost.max() for t in trials)

    def frame(i, p):
        wait, rush = trials[i].iloc[0], trials[i].iloc[1]
        page, d = mini("Should the parcel catch the truck?", "CARTON A   /   FICTIONAL PURCHASING PILOT",
                       f"${quotes[i]} freight per carton")
        d.rounded_rectangle((234, 153, 282, 220), 4, fill="#88AD99")
        d.rectangle((242, 173, 274, 220), fill="#234E47")
        for y in (156, 162, 168):
            d.line((239,y,277,y), fill="#628A78", width=2)
        d.line((34, 223, 285, 223), fill="#8BAF9C", width=2)
        for x in range(40, 280, 22):
            d.line((x, 232, x+9, 232), fill="#668F7E", width=2)
        diff = wait.cost-rush.cost
        travel = 136*(p*p*(3-2*p)) if diff > 0 else 0
        parcel(page, (80+travel, 190), 74, 2*p, energy=1 if diff > 0 else .16)
        if diff < 0:
            label(d, 118, 153-round(7*p), "z", 17, MINT, "bold")
        entries = [("Wait for delivery", wait.cost, f"${wait.cost:.0f}"),
                   ("Expedite", rush.cost, f"${rush.cost:.0f}")]
        score_bars(d, entries, maximum, p)
        result = ("Either way costs the same." if abs(diff) < .005 else
                  f"{'Expediting' if diff > 0 else 'Waiting'} costs ${abs(diff):.0f} less.")
        label(d, 20, 264, result, 22, INK, "bold")
        label(d, 20, 293, "Same order and demand. Only the supplier’s freight quote changes.", 16, MUTED)
        return page
    return frame


if __name__ == "__main__":
    save_loop("forecasting-app-tour.gif", len(TOUR), walkthrough(), steps=16, hold=2300)
    save_loop("forecast-priority-tour.gif", 3, priority_loop())
    save_loop("parcel-freight-tour.gif", 3, freight_loop())

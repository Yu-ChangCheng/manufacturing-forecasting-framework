// With the local app running, use: node scripts/capture_ui_tour.cjs
// Optional maintainer dependency: Playwright with its Chromium browser installed.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");

const out = path.resolve(__dirname, "../outputs/ui-tour");

async function capture() {
  await fs.mkdir(out, { recursive: true });
  const browser = await chromium.launch({ executablePath: process.env.TOUR_CHROME || undefined,
    headless: true, args: ["--no-proxy-server"] });
  try {
    const page = await browser.newPage({ viewport: { width: 1000, height: 820 }, reducedMotion: "reduce" });
    page.setDefaultTimeout(45000);
    const text = value => page.getByText(value, { exact: true });
    const tab = name => page.getByRole("tab", { name, exact: true }).click();
    const scenes = [];
    async function shot(name, focus, offset = 115) {
      await page.evaluate(() => document.fonts.ready);
      // Let Streamlit finish opening its panel or menu before taking the still.
      await page.waitForTimeout(600);
      await focus.scrollIntoViewIfNeeded();
      await focus.evaluate(el => el.scrollIntoView({ block: "center", behavior: "instant" }));
      const box = await focus.boundingBox();
      assert.ok(box && box.width && box.height, name);
      const top = Math.max(0, Math.min(820 - 340, Math.round(box.y - offset)));
      assert.ok(box.y >= top && box.y + box.height <= top + 340, name + " must fit in the frame");
      // Crop the viewport screenshot, not the page. Streamlit has an inner scrolling container.
      await page.screenshot({ path: path.join(out, name + ".png"), caret: "hide", animations: "disabled" });
      scenes.push({ name, top, box });
    }
    await page.goto(process.env.TOUR_URL || "http://127.0.0.1:8501", { waitUntil: "domcontentloaded" });
    const launch = page.getByRole("button", { name: /Run seasonal demo/ });
    await shot("workspace", launch);
    await launch.click();
    await page.locator(".miss-table").waitFor();
    await page.getByRole("combobox", { name: "Planning item" }).click();
    const item = page.getByRole("option", { name: "DEMO-04", exact: true });
    await shot("item", item, 155);
    await item.click();
    await text("DEMO-04 · 3 paired months · Oct 2025 – Dec 2025").waitFor();
    await text("Custom").click();
    const weight = page.getByRole("spinbutton", { name: "Points per unit below demand" });
    await weight.fill("8");
    await weight.press("Enter");
    await page.getByText(/Same month last year had the lower penalty on this item/).waitFor();
    await shot("priority", weight, 126);
    await tab("Past forecasts");
    await text("Replay one month at a time").click();
    await text("Reveal actual demand").click();
    await page.getByText(/came closest, with an absolute error/).waitFor();
    await shot("reveal", text("Reveal actual demand"), 110);
    await tab("Order check");
    await page.getByRole("heading", { name: /DEMO-04.*order/ }).waitFor();
    const parcel = page.locator(".order-decision img.parcel-cart");
    await parcel.evaluate(img => img.decode());
    assert.ok(await parcel.evaluate(img => img.naturalWidth > 0 && getComputedStyle(img).animationName === "none"));
    await shot("order", page.locator(".order-decision"), 53);
    await tab("Future forecast");
    await text("Save a pilot").click();
    const save = page.getByText("Download pilot sheet", { exact: true });
    await shot("save", save, 220);
    const download = page.waitForEvent("download");
    await save.click();
    const sheet = path.join(out, "seasonal-pilot.csv");
    await (await download).saveAs(sheet);
    await page.getByTestId("stPageLink").filter({ hasText: "Pilot review" }).getByRole("link").click();
    await text("Open my sheet").click();
    await page.locator('input[type="file"]').setInputFiles(sheet);
    const pending = page.getByText("Results for 0 of 6 items", { exact: true });
    await shot("review", pending, 205);
    assert.equal(await page.getByTestId("stException").count(), 0);
    await fs.writeFile(path.join(out, "scenes.json"), JSON.stringify(scenes));
    console.log("Captured seven UI states and verified the downloaded pilot reopens.");
  } finally {
    await browser.close();
  }
}
capture().catch(error => { console.error(error); process.exitCode = 1; });

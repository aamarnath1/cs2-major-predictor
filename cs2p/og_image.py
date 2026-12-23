"""Link-preview image (web/og.png) for Reddit, Discord and X: title odds plus the current Pick'em card,
or the champion and the model's final scorecard once the event is over."""

import math

import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

WEB = Path(__file__).resolve().parent.parent / "web"
FONTS = [Path("C:/Windows/Fonts/bahnschrift.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")]
BG, PANEL, INK, MUTE, ACCENT = "#141412", "#1f1f1b", "#f1efe8", "#9a958a", "#ff7a2e"
SLOTS = [("3-0", "GO 3-0", "#51cf66"), ("3-1/3-2", "ADVANCE", "#4dabf7"), ("0-3", "GO 0-3", "#ff6b6b")]


def font(size: int) -> ImageFont.ImageFont:
    for f in FONTS:
        if f.exists():
            return ImageFont.truetype(str(f), size)
    return ImageFont.load_default(size)


def branding() -> dict[str, tuple[str, str]]:
    """team -> (logo asset, hex colour) parsed from team-branding.js."""
    text = (WEB / "team-branding.js").read_text(encoding="utf-8")
    rows = re.findall(r'^\s*"?([^":]+?)"?: \{ asset: "([^"]+)", color: "([^"]+)"', text, re.M)
    return {name: (asset, color) for name, asset, color in rows}


def logo(asset: str, size: int) -> Image.Image | None:
    path = WEB / "team-logos" / f"{asset}.webp"
    try:
        return Image.open(path).convert("RGBA").resize((size, size))
    except OSError:
        return None


def render(data: dict, out: Path = WEB / "og.png") -> Path:
    W, H = 1200, 630
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    brand = branding()
    d.text((48, 40), "PGL MAJOR SINGAPORE 2026 · CS2", font=font(26), fill=ACCENT)
    d.text((48, 74), "WE PLAYED THE MAJOR 5,000 TIMES", font=font(52), fill=INK)
    if all(s["status"] == "complete" for s in data["stages"]) and data["playoffs"].get("status") == "complete":
        render_final(img, d, data, brand)
        d.text((48, 580), f"Final · {data['generated']} UTC · aamarnath1.github.io/cs2-major-predictor", font=font(22), fill=MUTE)
        img.save(out, optimize=True)
        return out

    # left: title odds
    d.rounded_rectangle((48, 160, 548, 560), 18, fill=PANEL)
    d.text((72, 180), "CHANCE TO WIN IT ALL", font=font(24), fill=MUTE)
    top = [r for r in data["major"] if r["champion"] > 0][:5]  # eliminated teams drop off
    best = max(r["champion"] for r in top) or 1
    for i, r in enumerate(top):
        y = 232 + i * 62
        asset, color = brand.get(r["team"], (None, "#888888"))
        color = color if color.startswith("#") else "#bdb7ae"  # CSS-variable colours: neutral grey
        lg = logo(asset, 36) if asset else None
        if lg:
            img.paste(lg, (72, y - 4), lg)
        name_font = font(28) if d.textlength(r["team"], font=font(28)) <= 196 else font(22)
        d.text((120, y + (0 if name_font.size == 28 else 4)), r["team"], font=name_font, fill=INK)
        d.rounded_rectangle((322, y + 6, 322 + max(4, int(138 * r["champion"] / best)), y + 26), 5, fill=color)
        d.text((470, y), f"{round(100 * r['champion'])}%", font=font(28), fill=INK)

    # right: the current stage card
    st = next((s for s in data["stages"] if s["status"] != "complete" and s.get("picks")), None)
    if st:
        d.rounded_rectangle((580, 160, 1152, 560), 18, fill=PANEL)
        d.text((604, 180), f"STAGE {st['stage']} PICK'EM CARD", font=font(24), fill=MUTE)
        y = 224
        for slot, label, color in SLOTS:
            d.rectangle((604, y + 4, 610, y + 30), fill=color)
            d.text((622, y), label, font=font(26), fill=INK)
            names = st["picks"].get(slot, [])
            status = (st.get("pick_status") or {}).get(slot, {})
            y = draw_names(d, names, status, 622, y + 38, 1130) + 18
        d.text((604, 520), f"{round(100 * st['p_at_least_5'])}% chance of 5+ correct", font=font(24), fill=ACCENT)
    elif data["playoffs"].get("picks"):
        po = data["playoffs"]
        d.rounded_rectangle((580, 160, 1152, 560), 18, fill=PANEL)
        d.text((604, 180), "PLAYOFF PICK'EM BRACKET", font=font(24), fill=MUTE)
        rounds = [("QUARTER-FINALS", "#4dabf7", slice(0, 4)), ("SEMI-FINALS", "#51cf66", slice(4, 6)), ("CHAMPION", ACCENT, slice(6, 7))]
        y = 224
        for label, color, sl in rounds:
            d.rectangle((604, y + 4, 610, y + 30), fill=color)
            d.text((622, y), label, font=font(26), fill=INK)
            names, status = po["picks"][sl], po.get("pick_status", [])[sl]
            y = draw_names(d, names, dict(zip(names, status)), 622, y + 38, 1130) + 18
        if po.get("p_challenges") is not None:
            qf, sf, champ = (f"{round(100 * p)}%" for p in po["p_challenges"])
            d.text((604, 520), f"Chance to clear: QF {qf} · SF {sf} · champion {champ}", font=font(24), fill=ACCENT)

    d.text((48, 580), f"Updated {data['generated']} UTC · aamarnath1.github.io/cs2-major-predictor", font=font(22), fill=MUTE)
    img.save(out, optimize=True)
    return out


def render_final(img: Image.Image, d: ImageDraw.ImageDraw, data: dict, brand: dict) -> None:
    """End-of-event card: the champion on the left, how the forecasts scored on the right."""
    champ = next(r["team"] for r in data["major"] if r["champion"] == 1)
    d.rounded_rectangle((48, 160, 548, 560), 18, fill=PANEL)
    d.text((72, 180), "MAJOR CHAMPION", font=font(24), fill=MUTE)
    asset, _ = brand.get(champ, (None, None))
    lg = logo(asset, 150) if asset else None
    if lg:
        img.paste(lg, (223, 236), lg)
    d.text((298, 410), champ, font=font(56), fill=INK, anchor="mt")
    pre = sorted(data["history"][0]["champion"].items(), key=lambda kv: -kv[1]) if data.get("history") else []
    rank = next((i + 1 for i, (t, _) in enumerate(pre) if t == champ), None)
    if rank:
        d.text((298, 490), f"Ranked #{rank} before the event · {round(100 * dict(pre)[champ])}% to win", font=font(24), fill=MUTE, anchor="mt")

    d.rounded_rectangle((580, 160, 1152, 560), 18, fill=PANEL)
    d.text((604, 180), "HOW THE MODEL DID", font=font(24), fill=MUTE)
    done = [f for f in data.get("forecasts", []) if f.get("winner")]
    fav = sum((f["p_a"] >= 0.5) == (f["winner"] == f["a"]) for f in done)
    ll = -sum(math.log(f["p_a"] if f["winner"] == f["a"] else 1 - f["p_a"]) for f in done) / max(len(done), 1)
    rows = [(f"{fav}/{len(done)}", "favourites won"), (f"{ll:.3f}", "log-loss (coin flip 0.693)")]
    cards = [sum(v == "hit" for c in s["pick_status"].values() for v in c.values()) for s in data["stages"] if s.get("pick_status")]
    po = data["playoffs"].get("pick_status") or []
    rows.append((" · ".join([f"{c}/10" for c in cards] + ([f"{po.count('hit')}/7"] if po else [])), "Pick'em cards (5/10 passes)"))
    y = 230
    for big, small in rows:
        d.text((604, y), big, font=font(44), fill=ACCENT if y == 230 else INK)
        d.text((604, y + 52), small, font=font(24), fill=MUTE)
        y += 104


def draw_names(d: ImageDraw.ImageDraw, names: list[str], status: dict, x0: int, y: int, right: int) -> int:
    """Write team names left to right, wrapping at `right`; wrong picks struck through, correct ones green.

    Returns the y below the last line."""
    f, x, line_h = font(24), x0, 30
    for i, t in enumerate(names):
        text = t + ("," if i < len(names) - 1 else "")
        w = d.textlength(text + " ", font=f)
        if x + w > right and x > x0:
            x, y = x0, y + line_h
        st = status.get(t)
        d.text((x, y), text, font=f, fill="#64d979" if st == "hit" else MUTE if st == "miss" else INK)
        if st == "miss":
            d.line((x, y + 15, x + d.textlength(t, font=f), y + 15), fill=MUTE, width=2)
        x += w
    return y + line_h

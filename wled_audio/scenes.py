"""Concert scenes: how a lighting designer would rig a show for each kind of gig.

The detailed style (Discogs-EffNet/MAEST's 400 styles plus the online
MusicBrainz tags) picks a scene; a scene is a full Profile: its own effect rig,
palettes, cue choices for intro/breakdown/build/drop, crossfade times and
whether big moments get a blinder hit. Without a confident scene RAVE falls
back to the ten broad style profiles.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .director import Profile


@dataclass
class Scene(Profile):
    title: str = ""
    genre: str = "pop"                       # broad style it belongs to
    keywords: tuple = ()
    exclude: tuple = ()


def S(key, title, genre, keywords, effects, palettes, drop, breakdown, build, intro, exclude=(), bars=8,
      fade=0.6, speed=1.0, hits=True):
    return key, Scene(effects=effects, palettes=palettes, bars=bars, fade=fade, drop=drop, breakdown=breakdown,
                      build=build, intro=intro, speed=speed, hits=hits, title=title, genre=genre,
                      keywords=tuple(keywords), exclude=tuple(exclude))


SCENES: dict[str, Scene] = dict([
    # ---------------------------------------------------------------- electronic
    S("techno", "Techno warehouse", "edm", ("techno", "minimal", "industrial", "acid", "hard beat"),
      {"Strobe Bars": 3, "Lasers": 3, "Tunnel": 2, "Moving Heads": 2, "Truss Chase": 2, "Blocks": 1, "Scanner": 1},
      ["noir", "laser", "uv", "stage_red_blue", "toxic"], ["Strobe", "CO2 Jets", "Lasers"],
      ["Haze Beams", "Silhouette"], ["Beam Fan", "Riser"], ["Haze Beams", "Silhouette"], fade=0.3),
    S("house", "House club", "edm", ("house", "garage", "afro house", "deep house"),
      {"Moving Heads": 3, "Mirror Ball": 2, "Stage Wash": 2, "Ripples": 2, "Duo": 2, "Confetti": 1, "Truss Chase": 1},
      ["sunset", "golden_hour", "gold_purple", "candy", "carnival"], ["CO2 Jets", "Blinders", "Confetti"],
      ["Mirror Ball", "Haze Beams"], ["Beam Fan", "Riser"], ["Stage Wash", "Mirror Ball"], exclude=("garage rock",)),
    S("trance", "Trance festival", "edm", ("trance", "goa", "psy-trance", "hard trance"),
      {"Lasers": 3, "Beam Fan": 2, "Moving Heads": 2, "Tunnel": 2, "Aurora": 1, "Comets": 1},
      ["aurora", "ocean", "cyber", "uv", "deep_sea"], ["CO2 Jets", "Lasers", "Blinders"],
      ["Haze Beams", "Aurora", "Sunrise"], ["Beam Fan", "Riser"], ["Haze Beams", "Sunrise"], fade=0.8),
    S("bass", "Bass music rave", "edm", ("dubstep", "bass music", "brostep", "riddim", "future bass", "glitch hop"),
      {"Glitch": 3, "Strobe Bars": 2, "Bass Bloom": 2, "Lightning": 2, "Lasers": 1, "Silhouette": 1},
      ["toxic", "acid", "laser", "blood", "uv"], ["Strobe", "CO2 Jets", "Pyro", "Glitch"],
      ["Silhouette", "Haze Beams"], ["Riser", "Beam Fan"], ["Silhouette", "Haze Beams"], fade=0.2),
    S("dnb", "Drum & bass", "edm", ("drum n bass", "drum and bass", "jungle", "breakbeat", "breaks", "liquid funk"),
      {"Comets": 3, "Meteor Shower": 2, "Scanner": 2, "Tunnel": 2, "Strobe Bars": 1, "Truss Chase": 2},
      ["electric_lime", "cyber", "neon", "acid"], ["CO2 Jets", "Strobe Bars", "Comets"],
      ["Haze Beams", "Aurora"], ["Riser", "Beam Fan"], ["Haze Beams"], speed=1.3),
    S("synthwave", "Synthwave / electro", "edm", ("synthwave", "synth-pop", "synthpop", "electro", "italo", "new beat",
                                                    "darksynth", "electroclash"),
      {"Scanner": 3, "Tunnel": 2, "Moving Heads": 2, "Kaleidoscope": 1, "Waves": 1, "Truss Chase": 1},
      ["sunset", "uv", "cyber", "laser"], ["Blinders", "Lasers"], ["Sunrise", "Haze Beams"], ["Beam Fan", "Riser"],
      ["Sunrise", "Scanner"]),
    S("ambient", "Ambient / downtempo", "chill", ("ambient", "downtempo", "chillwave", "lo-fi", "new age", "drone",
                                                   "trip hop", "idm", "chillout", "dub techno"),
      {"Aurora": 3, "Haze Beams": 3, "Twinkle": 2, "Rain": 1, "Sunrise": 1},
      ["ocean", "deep_sea", "lavender", "midnight", "aurora"], ["Haze Beams", "Aurora"], ["Twinkle", "Aurora"],
      ["Sunrise"], ["Sunrise", "Twinkle"], bars=16, fade=3.5, speed=0.6, hits=False),
    S("disco", "Disco / funk", "pop", ("disco", "nu-disco", "funk", "boogie", "p.funk"),
      {"Mirror Ball": 3, "Truss Chase": 2, "Confetti": 2, "Moving Heads": 2, "Duo": 1, "Chase": 1},
      ["carnival", "golden_hour", "candy", "rainbow", "gold_purple"], ["Blinders", "Confetti", "Mirror Ball"],
      ["Mirror Ball", "Stage Wash"], ["Riser"], ["Mirror Ball"]),
    # ---------------------------------------------------------------- rock / metal
    S("postpunk", "Post-punk club", "rock", ("post-punk", "post punk", "new wave", "coldwave", "darkwave", "no wave",
                                             "goth rock", "dance-punk", "dance punk", "art punk", "dance-rock",
                                             "dance rock", "electropunk", "electro-punk", "ebm", "indie dance"),
      {"Strobe Bars": 3, "Silhouette": 3, "Spotlights": 2, "Duo": 2, "Moving Heads": 1, "Stage Wash": 1, "Blinders": 1},
      ["noir", "stage_red_blue", "ice_steel", "magma"], ["Blinders", "Strobe Bars", "CO2 Jets"],
      ["Silhouette", "Follow Spot"], ["Beam Fan"], ["Silhouette", "Follow Spot"], fade=0.25),
    S("punk", "Punk venue", "metal", ("punk", "garage rock", "garage punk", "hardcore", "oi", "riot grrrl"),
      {"Blinders": 3, "Strobe Bars": 2, "Beat Pulse": 2, "LED Bars": 2, "Lightning": 1, "Truss Chase": 1},
      ["blood", "rockstar", "noir", "magma"], ["Blinders", "Pyro", "Strobe"], ["Silhouette"], ["Beam Fan"],
      ["Silhouette", "Spotlights"], exclude=("post-punk", "post punk", "dance-punk", "art punk"), fade=0.15, speed=1.2),
    S("indie", "Indie stage", "rock", ("indie", "alternative", "britpop", "dream pop", "jangle", "emo"),
      {"Spotlights": 3, "Moving Heads": 2, "Stage Wash": 2, "Waves": 1, "Haze Beams": 1, "Follow Spot": 1},
      ["golden_hour", "mint_rose", "lavender", "sakura", "woodland"], ["Blinders", "Moving Heads"],
      ["Haze Beams", "Follow Spot"], ["Beam Fan"], ["Follow Spot", "Haze Beams"]),
    S("classicrock", "Rock arena", "rock", ("classic rock", "hard rock", "rock & roll", "rock and roll", "blues rock",
                                            "arena rock", "glam", "southern rock", "pub rock", "aor"),
      {"Moving Heads": 3, "Blinders": 2, "Spotlights": 2, "LED Bars": 1, "Fire": 1, "Truss Chase": 1},
      ["rockstar", "fire", "amber_night", "stage_red_blue", "golden_hour"], ["Pyro", "Blinders", "Fire"],
      ["Follow Spot", "Silhouette"], ["Beam Fan", "Riser"], ["Follow Spot", "Spotlights"]),
    S("psych", "Psychedelic / prog", "rock", ("psychedelic", "prog", "space rock", "krautrock", "stoner", "math rock",
                                              "art rock", "experimental rock"),
      {"Kaleidoscope": 3, "Plasma": 2, "Moving Heads": 2, "Aurora": 1, "Tunnel": 1, "Haze Beams": 1},
      ["uv", "aurora", "rainbow", "acid", "lavender"], ["Blinders", "Kaleidoscope"], ["Plasma", "Haze Beams"],
      ["Beam Fan"], ["Haze Beams", "Plasma"], fade=1.2),
    S("postrock", "Post-rock / shoegaze", "rock", ("post rock", "post-rock", "shoegaze", "slowcore"),
      {"Haze Beams": 3, "Aurora": 2, "Spotlights": 2, "Sunrise": 2, "Moving Heads": 1},
      ["midnight", "lavender", "deep_sea", "ivory_gold"], ["Blinders", "CO2 Jets"], ["Haze Beams", "Twinkle"],
      ["Sunrise", "Beam Fan"], ["Sunrise", "Haze Beams"], bars=16, fade=2.0),
    S("metal", "Metal stage", "metal", ("metal", "thrash", "doom", "death", "sludge", "grindcore", "metalcore", "djent"),
      {"Fire": 3, "Lightning": 2, "Strobe Bars": 2, "Blinders": 2, "Moving Heads": 1, "Pyro": 1},
      ["blood", "fire", "magma", "ice_steel", "noir"], ["Pyro", "Strobe", "CO2 Jets"], ["Silhouette", "Fire"],
      ["Beam Fan", "Riser"], ["Silhouette", "Fire"], fade=0.2),
    # ---------------------------------------------------------------- hip-hop / r&b
    S("trap", "Trap show", "hiphop", ("trap", "drill", "cloud rap", "phonk", "crunk"),
      {"Bass Bloom": 3, "Heartbeat": 2, "Strobe Bars": 2, "Silhouette": 2, "Glitch": 1, "Moving Heads": 1},
      ["royal", "magma", "uv", "noir", "gold_purple"], ["Pyro", "CO2 Jets", "Strobe Bars"],
      ["Silhouette", "Haze Beams"], ["Riser"], ["Silhouette"]),
    S("boombap", "Hip-hop stage", "hiphop", ("boom bap", "conscious", "jazzy hip-hop", "hip hop", "gangsta", "g-funk",
                                            "instrumental", "pop rap"),
      {"Spotlights": 2, "Heartbeat": 2, "Duo": 2, "Stage Wash": 2, "LED Bars": 1, "Follow Spot": 1},
      ["amber_night", "gold_purple", "smoky_blue", "stage_red_blue"], ["Blinders", "Beat Pulse"], ["Follow Spot"],
      ["Riser"], ["Follow Spot", "Stage Wash"], exclude=("trap", "drill")),
    S("rnb", "R&B / soul", "jazz", ("rnb", "r&b", "neo soul", "soul", "swingbeat", "contemporary r&b"),
      {"Stage Wash": 3, "Follow Spot": 2, "Heartbeat": 2, "Haze Beams": 1, "Candlelight": 1, "Twinkle": 1},
      ["wine", "royal", "golden_hour", "sakura", "lavender"], ["Blinders", "Stage Wash"],
      ["Candlelight", "Follow Spot"], ["Sunrise"], ["Follow Spot", "Candlelight"], fade=1.5),
    # ---------------------------------------------------------------- pop
    S("pop", "Pop arena", "pop", ("pop", "europop", "electropop", "teen pop", "indie pop"),
      {"Moving Heads": 3, "Confetti": 2, "Fireworks": 2, "Comets": 1, "Blocks": 1, "Spotlights": 1, "Truss Chase": 1},
      ["candy", "sakura", "mint_rose", "carnival", "golden_hour"], ["CO2 Jets", "Confetti", "Fireworks", "Blinders"],
      ["Spotlights", "Twinkle"], ["Beam Fan", "Riser"], ["Spotlights", "Sunrise"],
      exclude=("pop punk", "pop rock", "dream pop", "pop rap", "synth-pop", "synthpop")),
    S("dancepop", "Dance-pop show", "pop", ("dance-pop", "k-pop", "j-pop", "eurodance", "hi nrg", "euro house"),
      {"Blocks": 2, "Strobe Bars": 2, "Moving Heads": 2, "Confetti": 2, "Truss Chase": 2, "Lasers": 1},
      ["candy", "cyber", "rainbow", "neon"], ["CO2 Jets", "Strobe", "Confetti"], ["Mirror Ball", "Spotlights"],
      ["Beam Fan", "Riser"], ["Spotlights"]),
    S("ballad", "Ballad", "pop", ("ballad", "vocal", "chanson", "soft rock", "easy listening", "crooner", "torch song"),
      {"Lighters": 3, "Follow Spot": 3, "Candlelight": 2, "Twinkle": 1, "Stage Wash": 1, "Sunrise": 1},
      ["candle", "ivory_gold", "sakura", "golden_hour"], ["Blinders", "Sunrise"], ["Lighters", "Follow Spot"],
      ["Sunrise"], ["Follow Spot", "Candlelight"], bars=16, fade=2.5, speed=0.7, hits=False),
    # ---------------------------------------------------------------- jazz / blues / classical / folk / world
    S("jazz", "Jazz club", "jazz", ("jazz", "bop", "swing", "fusion", "big band", "smooth jazz", "cool jazz"),
      {"Follow Spot": 3, "Spotlights": 2, "Candlelight": 2, "Notes": 2, "Harmony": 1, "Haze Beams": 1},
      ["jazz_club", "smoky_blue", "wine", "candle"], ["Spotlights", "Notes"], ["Follow Spot", "Candlelight"],
      ["Sunrise"], ["Follow Spot"], fade=2.0, speed=0.8, hits=False),
    S("blues", "Blues bar", "jazz", ("blues", "delta", "chicago blues", "rhythm & blues", "electric blues"),
      {"Follow Spot": 3, "Candlelight": 2, "Stage Wash": 2, "Spotlights": 1, "Silhouette": 1},
      ["smoky_blue", "amber_night", "wine", "jazz_club"], ["Blinders", "Spotlights"], ["Follow Spot"], ["Sunrise"],
      ["Follow Spot", "Silhouette"], exclude=("blues rock",), fade=2.0),
    S("orchestral", "Concert hall", "classical", ("classical", "orchestral", "romantic", "baroque", "modern classical",
                                                  "score", "soundtrack", "opera", "choral", "neo-classical", "contemporary"),
      {"Harmony": 3, "Sunrise": 2, "Haze Beams": 2, "Notes": 2, "Stage Wash": 2, "Twinkle": 1},
      ["ivory_gold", "midnight", "golden_hour", "deep_sea", "wine"], ["Blinders", "Sunrise"], ["Haze Beams", "Twinkle"],
      ["Sunrise"], ["Sunrise", "Haze Beams"], bars=16, fade=3.5, speed=0.6, hits=False),
    S("folk", "Folk / country", "acoustic", ("folk", "country", "bluegrass", "americana", "singer-songwriter", "acoustic",
                                             "celtic", "cowpunk"),
      {"Lighters": 2, "Candlelight": 2, "Follow Spot": 2, "Sunrise": 1, "Waves": 1, "Stage Wash": 1},
      ["woodland", "golden_hour", "candle", "forest"], ["Blinders", "Lighters"], ["Candlelight", "Lighters"],
      ["Sunrise"], ["Follow Spot", "Candlelight"], fade=2.0, speed=0.8),
    S("reggae", "Reggae / dancehall", "latin", ("reggae", "dancehall", "ska", "roots", "rocksteady", "lovers rock"),
      {"Duo": 2, "Waves": 2, "Stage Wash": 2, "Truss Chase": 2, "Heartbeat": 1, "Haze Beams": 1},
      ["tropical", "golden_hour", "forest"], ["Blinders", "Duo"], ["Haze Beams", "Stage Wash"], ["Riser"],
      ["Stage Wash"], exclude=("dubstep",), fade=1.0, speed=0.8),
    S("latin", "Latin party", "latin", ("latin", "salsa", "reggaeton", "cumbia", "bachata", "samba", "bossa", "afrobeat",
                                        "merengue", "flamenco", "tango"),
      {"Confetti": 2, "Moving Heads": 2, "Truss Chase": 2, "Duo": 2, "Fireworks": 1, "Blocks": 1, "Mirror Ball": 1},
      ["carnival", "tropical", "sunset", "candy"], ["CO2 Jets", "Fireworks", "Confetti"],
      ["Stage Wash", "Mirror Ball"], ["Riser"], ["Stage Wash"]),
])


def _match(text: str, sc: Scene) -> bool:
    t = text.lower()
    return any(k in t for k in sc.keywords) and not any(x in t for x in sc.exclude)


def pick_scene(styles: list, online_tags: list, genre: str) -> str | None:
    """styles: [(Discogs 'Genre---Style', p)], online_tags: ['post-punk', ...] (most-voted first)."""
    score = {}
    for label, p in styles[:10]:
        style = label.split("---", 1)[-1]
        for key, sc in SCENES.items():
            if _match(style, sc):
                score[key] = score.get(key, 0.0) + float(p)
    for rank, tag in enumerate(online_tags[:6]):
        w = 0.5 * (0.8 ** rank)                     # online tags are strong evidence of what the act is
        for key, sc in SCENES.items():
            if _match(tag, sc):
                score[key] = score.get(key, 0.0) + w
    for key in score:                                # stay consistent with the broad style
        if SCENES[key].genre == genre:
            score[key] += 0.1
    if not score:
        return None
    best = max(score, key=score.get)
    return best if score[best] >= 0.2 else None

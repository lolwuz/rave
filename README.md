<p align="center">
  <img src="docs/banner.png" alt="RAVE: RAVE Ain't a Visualizer, Exactly" width="100%">
</p>

<p align="center">
  <img src="docs/icon.png" alt="RAVE app icon: a neon R made of an LED strip" width="88"><br><br>
  <b>A concert light show for your WLED strips, run from your Windows PC.</b><br>
  It listens to your music (or watches your screen) and lights the room like a stage.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Windows-11-0078D4?logo=windows11&logoColor=white">
  <img src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/WLED-realtime%20UDP-ff6a00">
  <img src="https://img.shields.io/badge/53-effects-c84bff">
</p>

<p align="center">
  <img src="docs/home.png" alt="RAVE home page with the LED strip, song map and style detection" width="88%">
</p>

## What it does

- **Knows what's playing.** A local AI model (Discogs-EffNet, 400 styles) plus MusicBrainz tags recognise the music, and RAVE picks one of **27 concert scenes**: post-punk club, techno warehouse, jazz club, metal stage and more.
- **One show per song.** Each song gets its own colours and cues for intro, verse, chorus, breakdown, build-up and drop, and it remembers them.
- **Learns songs.** After one listen it knows the beat grid, bar lines, structure and colour movements (beats and bars by the **Beat This!** model), and plays them **ahead of time**, so drops land on the beat.
- **Wears the album cover.** A song's lights take the colours of its cover art, so the room matches what's on screen.
- **Feels the mood.** Mood models tell a party track from a sad ballad: colours and energy follow, and calm songs get no strobes.
- **Pre-listens.** New songs: the official 30-s preview gives the style, tempo and colours within ~2 s, and that part plays in sync when it comes up.
- **Pre-learns whole songs** (opt-in). It fetches the album version from YouTube Music (or, when you're watching YouTube, that very video), learns all of it in ~10 s and deletes the audio, so even the first play runs the full learned show.
- **Screen mode.** HyperHDR-style ambient light from your monitor, with real **HDR** capture, black-bar and taskbar detection.
- **PC RGB joins in.** Graphics card, motherboard, fans and RAM follow the show through OpenRGB (or go dark).
- **The whole house joins in.** Hue, IKEA, WiZ and every other light in **Home Assistant** take the show's colours room by room and swell with the song (or go dark), and get their own state back afterwards.
- **GPU visualizer.** A Direct3D view of the light show for a second screen or full screen, in 10 looks: stage haze, light wall, tunnel, liquid, curtain, light floor, LED EQ, hive, scope (the sound as a line of light) and sparks (kicks and snares throw bursts). It follows the song like the lights do, and **Auto** picks a look per song and changes it on drops. The **light wall** plays a show of its own: 16 tile patterns, lit by the strip's light on a dark wall, that return more intense through the song, wind up in a build-up and burst out on the drop.

<p align="center">
  <img src="docs/visualizer.png" alt="GPU visualizer, stage haze look" width="49%">
  <img src="docs/screen.png" alt="Screen / ambient light settings" width="49%">
</p>

## Look and feel

A Windows 11 app that stays out of the way of the light it makes.

- **Follows Windows.** Light or dark mode, your accent colour and the Mica window background, like the Settings app.
- **Glass, not glare.** Frosted cards with a fine light edge. The background stays dark (kind to OLED screens).
- **The strip as it really looks.** LEDs sit in a frosted diffuser channel, with light spilling along it. The song map and spectrum use the same glassy style.
- **Calm, clear status.** Single-colour line icons instead of emoji, and small status pills (green: in sync, accent: learning, amber: finding the position).
- **Type.** Segoe UI Variable for text, **Space Grotesk** for headings and BPM, **Geist Mono** for live numbers so they don't jitter. Both fonts ship with the app.
- **Icon.** The R of RAVE as one glowing LED strip, drawn for every size from the tray (16 px) up.

## Install

Download **RAVE-Setup-&lt;version&gt;.exe** from the [latest release](https://github.com/lolwuz/rave/releases/latest) and run it. No Python and no admin rights needed: RAVE installs for your user, with a Start menu shortcut and an uninstaller. Tick **OpenRGB** in the setup to also install it (asks for admin), so your PC's RGB can join the show.

Windows may show a SmartScreen warning because the installer isn't code-signed: choose **More info → Run anyway**.

Then:

1. **Devices:** pick your audio output and press **Find WLEDs**.
2. Choose **Screen**, **Music** or **Off** in the title bar.
3. The genre model downloads from **Settings → Genre model** (18 MB) if it isn't there yet.

Needs Windows 10/11 and one or more [WLED](https://kno.wled.ge) strips on your network (realtime UDP on, which is the WLED default).

## Run from source

```powershell
pip install -r requirements.txt
python RAVE.pyw
```

Needs Python 3.13. For a Start menu or desktop shortcut, point it at `pythonw.exe "…\RAVE.pyw"` and set its icon to `wled_audio\RAVE.ico` (rebuild that file with `python tools/make_icon.py` after changing the icon).

To build the installer yourself: `pip install pyinstaller`, install [Inno Setup 6](https://jrsoftware.org/isinfo.php) and run `powershell -ExecutionPolicy Bypass -File installer\build.ps1`. The setup lands in `installer\Output\`.

## More

The full story (the analysis, learning, sync, scenes and every setting) is in **[docs/DETAILS.md](docs/DETAILS.md)**.

<sub>Genre and mood models: Discogs-EffNet, MAEST and the mood heads by the MTG / Universitat Pompeu Fabra (Essentia), CC BY-NC-SA 4.0, non-commercial use. Beat tracking: Beat This! by CPJKU (JKU Linz), MIT. Genre tags from MusicBrainz, previews from the Deezer API, optional whole-song pre-learn with yt-dlp. Fonts: Space Grotesk (The Space Grotesk Project Authors) and Geist Mono (The Geist Project Authors), SIL Open Font License 1.1. Not affiliated with WLED, Spotify, Deezer or YouTube.</sub>

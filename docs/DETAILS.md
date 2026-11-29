# RAVE

**RAVE Ain't a Visualizer, Exactly.** It's a light show for WLED, driven from this PC.

Music-reactive lights for a WLED strip, driven from this PC. It listens to what Windows plays (or a mic), recognises the song style, and picks effects, colours and transitions to match. Frames go to WLED over UDP at 60 fps.

Start: double-click **`RAVE.pyw`** (or the RAVE shortcut on the desktop / in the Start menu). The title bar has a **Screen / Music / Off** selector; RAVE starts on **Screen**.

## What it does

| Part | How |
|---|---|
| Audio | WASAPI loopback (PyAudioWPatch): any speaker or headset output, or any microphone. Pick it in the UI. |
| Analysis (100 Hz) | 24-band spectrum with auto-gain, bass/mid/treble, kick/snare/hi-hat onsets, BPM and a phase-locked beat, chroma (which notes sound), song-relative intensity, and **breakdown → build-up → drop** detection. |
| Song style | **Discogs-EffNet** (default, 18 MB, ~25 ms per check) from the MTG / Essentia team recognises **400 Discogs styles** (Rock › Post-Punk, Electronic › Minimal Techno…) from the last 10 s; **MAEST** (348 MB, 30 s transformer) is the optional most-accurate model; the old AudioSet AST stays as a fallback. Pick it in Settings. The models are CC BY-NC-SA (non-commercial). The input mel spectrogram is a numpy port of Essentia's TensorflowInputMusiCNN, checked against torchaudio's Slaney mel. Genre, instrument and mood labels are mapped to 10 styles: EDM, hip-hop/R&B, pop, rock, metal, chill, classical, jazz/blues/soul, acoustic/folk/country and latin/reggae/world. Speech and videos switch to a calm mode. The result is smoothed with hysteresis and reset when the song changes (Windows now-playing info, or a gap of silence). Without the model it falls back to tempo/timbre heuristics. **Online lookup** (on by default): when a song starts, RAVE asks MusicBrainz (Deezer as backup) for the artist's community genre tags, e.g. Viagra Boys = post-punk, garage punk, art punk. These are mapped to the 10 styles and count 75% against what the AI hears, so a band the AI mishears (Viagra Boys sounded like EDM to it) still gets Rock. Only artist + title are sent, once per artist; answers are cached in `%APPDATA%\WLEDAudio\online_genres.json`. Stored themes and learned songs with a wrong first guess are corrected. |
| Concert scenes | The detailed style (Discogs styles + online tags) picks one of **27 concert scenes**, each a lighting rig for that kind of gig: post-punk club, punk venue, indie stage, rock arena, psychedelic/prog, post-rock, metal stage, techno warehouse, house club, trance festival, bass rave, drum & bass, synthwave, ambient, disco/funk, trap show, hip-hop stage, R&B/soul, pop arena, dance-pop, ballad, jazz club, blues bar, concert hall, folk/country, reggae, latin party. **Concert rig effects:** Moving Heads, Blinders, Follow Spot, Haze Beams, Mirror Ball, Sunrise, Beam Fan, CO2 Jets, Truss Chase, Silhouette. Big moments get a warm blinder hit (chorus in, drop), except in calm scenes. |
| Song themes | Every song gets its own show, like a concert. One palette (chosen for style and mood) stays for the whole song, plus a cue list: which effect plays in the **intro, verse, chorus, breakdown, build-up and drop**. Verse and chorus are detected from the song's own loudness and cymbal energy, so each chorus looks like that song's chorus. Verses run a bit dimmer so choruses and drops hit harder. The theme settles in the first ~25 s and is then fixed. Themes are remembered per song (`%APPDATA%\WLEDAudio\themes.json`), so a song looks the same every time. **Next look** (replace the current part's effect), **New colours** and **New theme** edit the saved theme. |
| Effects (53) | Spectrum, Spectrum Flow, Waterfall, VU Meter, Beat Pulse, Ripples, Fire, Sparkle, Comets, Strobe, Aurora, Waves, Bounce, Notes, Harmony, Lightning, Scanner, Blocks, Bass Bloom, Rain, Plasma, Riser, Chase, Idle Glow, plus the concert set: Spotlights, Lasers, Pyro, Fireworks, Confetti, Lighters, Heartbeat, Code Rain, Glitch, Meteor Shower, Kaleidoscope, Stage Wash, Duo, Converge, Tunnel, Twinkle, Candlelight, LED Bars, Strobe Bars, plus the rig: Moving Heads, Blinders, Follow Spot, Haze Beams, Mirror Ball, Sunrise, Beam Fan, CO2 Jets, Truss Chase, Silhouette |
| Song learning | **First play:** RAVE records the song 100×/s (spectrum, volume, kick/snare/hi-hat hits) and keeps every AI genre check. **After the song:** an offline analysis that can look ahead builds an exact beat grid (dynamic-programming beat tracker), downbeats (bar lines found where the music changes), and the structure (intro / verse / chorus / breakdown / build-up / drop, snapped to bars, drops snapped to the exact beat). The genre comes from the *whole* song, not the first 18 s. **Next plays:** style and theme are right from second 0. RAVE locks onto the song position (Spotify's playback position as a hint, refined by matching the live audio against the stored song to ~10 ms; works without a hint too, e.g. YouTube) and plays the learned show *ahead of time*, compensating the measured lag (analysis + engine + WLED − audio output), so beats and drops land exactly. There's a one-beat blackout right before every learned drop. **Movements & colours:** the analysis also finds the song's movements: sudden changes in character (bar-level self-similarity novelty on spectral shape, kick/snare/hi-hat density and loudness). Parts that sound alike share a colour group (max 6), and long crescendos or fade-downs become 2–4 step colour journeys (blended palettes). Each group gets its own palette from the theme's family: the most-played part keeps the main palette, other parts get clearly different hues (darker when quieter, brighter when louder). Sudden changes snap in ~0.3 s and re-cue the effect, journey steps glide, and loudness accents get blinder hits. *New colours* during a learned song recolours only the current movement. Partly heard songs are relearned until complete. **Light timing** (Settings) fine-tunes the offset. Learned songs live in `%APPDATA%\WLEDAudio\songs`. |
| Pre-listen | For songs RAVE hasn't learned yet, it downloads the song's official **30-second preview** (Deezer's public API, no account; cached in `%APPDATA%\WLEDAudio\previews`) and analyses it in about a second: style and scene from clean audio (EffNet/MAEST), tempo (the live beat tracker starts at the right BPM), beat grid, drops, accents and **landmarks** (unique jumps in raw loudness or bass that the preview contains once and the song repeats exactly there). During the first play RAVE listens for the previewed part; it locks on only when the live audio shows the same landmark change at the same moment (repeating loops can't fool it) and then plays those ~30 s predictively like a learned song. The full song is still learned in parallel. Only artist + title are sent. |
| Screen (ambient light) | Like HyperHDR: the bottom of the screen lights the strip. Uses DXGI Desktop Duplication (`DuplicateOutput1`) and asks for **FP16 scRGB frames**, so on an HDR desktop it gets real HDR values instead of a washed-out 8-bit copy. It tone-maps them with the monitor's Windows "SDR content brightness" (read through DisplayConfig) and rolls off highlights softly. Only ~40 rows are copied off the GPU per frame, so 4K HDR at 60 fps is cheap. It also detects and skips letterbox bars, skips the taskbar while it's visible (fullscreen games and videos use the real bottom edge), averages each LED's zone in linear light, and has HyperHDR-style smoothing, gamma and saturation. **Tame white text & UI** (on by default) keeps text, menus and grey UI from lighting the strip. It looks at colour, the share of a zone that is bright, and how many sharp edges it has (text is lots of thin strokes, a bright scene is one solid area). Anything brighter than SDR white on an HDR screen always counts as real light. **Both** mode keeps the screen colours but lets the music drive the brightness and kicks. |
| Output | WLED realtime UDP (DRGB/DNRGB, port 21324) with a 2 s timeout, so WLED returns to its own effect when the app stops or hands back. Several WLEDs can be listed, separated by commas, and frames are stretched to each strip's length. |

## Settings

- **Auto / Style / Effect**: fully automatic, lock a style, or lock one effect (optionally with a fixed palette).
- **Sync delay**: delays the lights to line up with wireless headphones or speakers that lag.
- **When there is no sound**: hand back to WLED (default), dim idle glow, or fade to black.
- Settings are saved in `%APPDATA%\WLEDAudio\settings.json`.

## Install

```
pip install -r requirements.txt
```

The AI model (`models/ast_audioset_q8.onnx`, 87 MB) comes from Hugging Face (`Xenova/ast-finetuned-audioset-10-10-0.4593`). If it's missing, the app has a download button.

## Files

- `wled_audio/audio.py`: device listing and capture
- `wled_audio/analysis.py`: spectrum, onsets, beat tracking, sections, chroma
- `wled_audio/genre.py`: AST feature extraction (a numpy port of Kaldi fbank, checked against torchaudio), classifier, label mapping, smoothing
- `wled_audio/effects.py` and `palettes.py`: effects and colours
- `wled_audio/preview.py`: pre-listen (Deezer 30 s previews: fetch, analyse, landmarks)
- `wled_audio/learn.py`: song learning (recorder, offline analysis, sync, predictive playback)
- `wled_audio/discogs.py`: Discogs-EffNet / MAEST models and their mel input
- `wled_audio/scenes.py`: concert scenes and scene picking
- `wled_audio/theme.py`: song themes (generation and memory)
- `wled_audio/director.py`: style profiles and cueing the theme by song part
- `wled_audio/screen.py`: HDR screen capture and ambient-light processing
- `wled_audio/output.py`: WLED UDP
- `wled_audio/nowplaying.py`: Windows media session (song title, song changes)
- `wled_audio/engine.py` and `ui.py`: main loop and the Windows 11 style UI (PySide6 + Fluent widgets: Mica, accent colour, light/dark)

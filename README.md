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

- **Song data.** Browse a learned song or import a local recording. Inspect the arrangement, chords and inversions, overlapping notes, bassline, keys, instruments, vocal passages, solos, drum hits, swing, mood, stems and lyrics at any point in time. Export the raw measurements and estimates as JSON. [Setup, data format and limits](docs/SONG_DATA.md).
- **Knows what's playing.** A local AI model (Discogs-EffNet, 400 styles) plus MusicBrainz tags recognise the music, and RAVE picks one of **27 concert scenes**: post-punk club, techno warehouse, jazz club, metal stage and more.
- **One show per song.** Each song gets its own colours and cues for intro, verse, chorus, breakdown, build-up and drop, and it remembers them.
- **Learns songs and keeps listening.** RAVE uses the saved arrangement and **Beat This!** grid to prepare colours, builds and drops. The sound playing now drives the spectrum, dynamics and drum fills. If the timing drifts, the show follows the live beat while it finds its place again.
- **Recognises returning songs by ear.** If the player gives no title or an unreliable one, RAVE checks the rhythm and 24 frequency bands against your learned songs on this PC. It waits for two matches that agree on the track and its position.
- **Wears the album cover.** A song's lights take the colours of its cover art, so the room matches what's on screen.
- **Feels the mood.** Mood models tell a party track from a sad ballad: colours and energy follow, and calm songs get no strobes.
- **Pre-listens.** New songs: the official 30-s preview gives the style, tempo and colours within ~2 s, and that part plays in sync when it comes up.
- **Pre-learns whole songs** (opt-in). RAVE fetches the album version from YouTube Music or the video you're watching and learns the show from that recording. Play Along can use the same audio to follow the hooks during the first play. With HDemucs available, choose **Song data › Prepare hooks** to prepare an older song before playing it. RAVE deletes the temporary audio. The Windows installer includes a private copy of Node.js for this feature.
- **Screen mode.** HyperHDR-style ambient light from your monitor, with real **HDR** capture, black-bar and taskbar detection.
- **PC RGB joins in.** Graphics card, motherboard, fans and RAM follow the show through OpenRGB (or go dark).
- **The whole house joins in.** Hue, IKEA, WiZ and every other light in **Home Assistant** take the show's colours room by room and swell with the song (or go dark), and get their own state back afterwards.
- **Play the lights yourself.** A MIDI controller (made for the Akai MPK mini Plus) plays on top of the show: pads play effects made for the hand (blinders, strobes, CO2 jets, fireworks, a shockwave, a riser you wind up and let go) or pick a look, knobs turn brightness, hue and more, the keys are a light piano, and the hits you record come back by themselves the next time the song plays. **Play › Controller** shows what every pad, knob and key does.
- **Play the song on the pads.** **Play › Pad game** turns a learned song into a game: follow the tune, the drums or both on four lanes over your choice of visualizer. Notes keep the timing of the recording, including swung beats and offbeat riffs. Hold the long notes and play linked notes together. Hit them on time for score, runs and a grade; the strip flashes with every hit, a good run fills a meter that fires *show time* (double points, the lights turned up), and the background reacts to your hits. You hear what you play (the tune's own notes on keys, guitar, synth or bass, drum hits as drums), and the music itself dips when you miss. Also as a drum kit, on the keys, or two players against each other.
- **Play Along.** Choose **Play › Pad game › Play Along** and press **Start**. Play the vocal hook or instrumental riff on pads **1–4** or **D F J K**. When the hook comes back, the same fingers play it. With **Teach riffs** on, RAVE demonstrates the pattern and turns its guide down as you take over. By the fourth pass you can improvise and land on the last note. The pads stay playable between riffs and while RAVE looks for a melody.
- **Bassline (B).** Follow bass pitches in a moving ribbon of light. Play it on **Play › Pad game › Bass**, or choose Harmony, Vocals, Director or Band. [Controls, practice and timing](docs/SONG_DATA.md#playing-the-analysis).
- **GPU visualizer.** Sixteen abstract looks follow the melody, drums and arrangement in the song’s colours. In **Horizon (H)**, two banks of light rise to the spectrum and a bass return sends a sweep across the floor. **Afterimage** can fall away to a single singing line. **Mirage** hangs an aurora over a lake. **Auto (A)** chooses a recurring set of looks for the song, holds a scene through the build and brings it back for each chorus.
- **Light wall.** A room of LEDs wraps 16 patterns across the walls, ceiling and floor. Choose a pattern or let the music drive the sequence. The wall also doubles as the stage for the pad game.

<p align="center">
  <img src="docs/looks.jpg" alt="Horizon, Mirage, Mercury and Swarm in four song palettes" width="49%">
  <img src="docs/screen.png" alt="Screen / ambient light settings" width="49%">
</p>

## Look and feel

A dark app that stays out of the way of the light it makes: the Stage look.

- **Colour only where there is light.** The window stays near-black, like a stage at night. Colour appears only where something is lit: the LED strip, the spectrum, a lamp on the current page and the chosen option, the beat.
- **The colour follows the song.** Buttons, sliders and lamps take the clearest colour of the song's palette and glide to the next song's colour. Before the first song, and for palettes without a clear colour, it is stage pink.
- **LEDs everywhere.** The spectrum is an LED dot matrix with a glowing top row, levels are rows of LED segments, and four lamps under the BPM show the beat in the bar. The strip's LEDs sit in a diffuser channel, with light spilling along it.
- **Calm, clear status.** Single-colour line icons instead of emoji, and small status pills with a lit dot (accent: in sync or learning, amber: finding the position).
- **Type.** Segoe UI Variable for text, **Space Grotesk** for headings and BPM, **Geist Mono** for live numbers so they don't jitter. Both fonts ship with the app.
- **Icon.** The R of RAVE as one glowing LED strip, drawn for every size from the tray (16 px) up.

## Simple and accessible

- **Six pages.** Now playing, Visualizer, Show, Play (Controller, Pad game) and Setup (Strips & audio, Screen, PC & house lights) as tabs, and Settings.
- **One place for each choice.** The title bar picks what drives the lights (Music, Screen, Screen + music, MIDI, Off). Now playing picks Auto, a style or one effect.
- **Fine-tune folds.** Settings you rarely touch sit in a fold. A **Changed** mark shows when something in it differs from the default, and **Reset** puts it back.
- **Short texts.** One line per setting. The **(i)** button next to it opens the longer explanation.
- **Keyboard.** Tab moves through the menu, the title bar and the page; arrow keys change a choice; Enter and Space press. A white ring shows where you are, and tooltips also open on keyboard focus.
- **Narrator.** Every control has a name and a role, icon-only buttons included.
- **Windows text size.** The app follows *Settings → Accessibility → Text size*.
- **Never colour alone.** A chosen option or a changed fold also has a lamp, a shape or a word.

## Install

Download **RAVE-Setup-&lt;version&gt;.exe** from the [latest release](https://github.com/lolwuz/rave/releases/latest) and run it. No Python and no admin rights needed: RAVE installs for your user, with a Start menu shortcut and an uninstaller. Tick **OpenRGB** in the setup to also install it (asks for admin), so your PC's RGB can join the show.

Windows may show a SmartScreen warning because the installer isn't code-signed: choose **More info → Run anyway**.

Then:

1. **Setup › Strips & audio:** pick your audio output and press **Find WLEDs**.
2. Choose what drives the lights in the title bar: **Music**, **Screen**, **Screen + music**, **MIDI** or **Off**.
3. The genre model downloads from **Settings → Genre model** (18 MB) if it isn't there yet.

Needs Windows 10/11 and one or more [WLED](https://kno.wled.ge) strips on your network (realtime UDP on, which is the WLED default).

### Updates

If you're on 1.5.0 or earlier, install 1.5.1 or later once using the setup file. The installed app then checks GitHub for stable releases at startup and once a day while running. Change this or check manually under **Settings → About**. Source builds skip these checks.

Choose **Update and restart** when you're ready to pause the lights. After you confirm, RAVE downloads the installer, checks its size and SHA-256 against the GitHub release, saves your settings and restarts in the same folder. Downloaded models stay in place. If a genre model download previously failed, retry it under **Settings → Genre model**.

## Run from source

```powershell
pip install -r requirements.txt
python RAVE.pyw
```

For optional local instrument recognition, vocal transcription, lyric interpretation and HDemucs separation, see [Song data](docs/SONG_DATA.md).

Needs Python 3.13. For a Start menu or desktop shortcut, point it at `pythonw.exe "…\RAVE.pyw"` and set its icon to `wled_audio\RAVE.ico` (rebuild that file with `python tools/make_icon.py` after changing the icon).

When running from source, optional whole-song pre-learning needs Node.js 22+ or Deno 2.3+.

To build the installer yourself, run `pip install pyinstaller`, install [Inno Setup 6](https://jrsoftware.org/isinfo.php) and run `powershell -ExecutionPolicy Bypass -File installer\build.ps1`. The build downloads and verifies the pinned Windows x64 Node.js archive on first use and caches it in `build/node`. The setup lands in `installer\Output\`.

For the updater, publish a stable GitHub release tagged `vX.Y.Z` matching `wled_audio/__init__.py`, attach `RAVE-Setup-X.Y.Z.exe` and mark it as latest. RAVE requires the SHA-256 digest GitHub supplies for the uploaded asset.

To try the show, choose **Music** in the title bar and open **Visualizer**. Pick a look to keep it on screen or turn on **Auto** to follow the sections of the song. **F11** opens fullscreen. Adjust **Show → Speed** to change how quickly the camera and patterns move. This also changes the speed of the LED effects. Leave **Learn songs** on in Settings to recognise returning tracks by sound. Turn on **Song map** or press **M** in the visualizer to follow a learned song’s sections, colours, drops and playback position on a slim frosted strip at the top of the picture.

With Windows HDR on, leave **HDR** and **HDR10+** enabled to try **HDR10+ Gaming** in fullscreen on a compatible NVIDIA HDMI display. RAVE adapts highlights to the surrounding light and the display’s peak brightness. If the driver cannot confirm Gaming mode, RAVE keeps regular HDR. Press **Esc** and check **Last fullscreen** in the status line to see which mode ran. Switching away from RAVE or leaving fullscreen releases the display override.

## Check the show

Run `python -m unittest discover` for the audio, recognition and timing tests. Run `python tools/render_show.py --check` to exercise the effects without connected LEDs. On a Direct3D 11 PC, `python tools/render_vis.py --check` renders all sixteen looks during a verse, build, drop and chorus to `vis.png`. It checks detail, clipping, individual hits, camera movement and the response to different frequencies at the same volume. It repeats the same passage in Fire, Ocean and monochrome to check the colours. A separate test changes just the lead pitch and checks that every look except the Light wall responds. It also checks how Marble, Culture, Afterimage, Swarm and Mercury handle seeks and transitions.

The rhythm check holds the camera, spectrum and latest drum hit still. For the 15 looks that follow individual beats, it compares two points in the beat with and without a reliable tempo. It also compares a build with the return of the bass at the same volume. Swarm follows the bar. The 12 looks with separate motion for the backing and the melody have an extra check. It removes brightness and contrast differences to verify that the shapes change when the backing falls away.

To focus on Mirage and Mercury, including their overlapping waves at 90 and 150 BPM, use `python tools/render_vis.py --check --looks mirage,mercury`. The test also checks that a weak first kick leaves a smaller wave in Mercury when the second kick is loud.

To review a passage from a local audio file, run `python tools/replay_vis.py song.flac --look afterimage --genre rock --start 77 --seconds 12 --out test.mp4`. This uses the live analyzer and records the sound with the picture at 60 fps. Add `--compare-ms 250` to see the same picture a quarter second late on the right, half a beat at 120 BPM. Use a new output filename for each take. The tool requires PyAV and Direct3D 11.

## More

The full story (the analysis, learning, sync, scenes and every setting) is in **[docs/DETAILS.md](docs/DETAILS.md)**.

<sub>Genre and mood models: Discogs-EffNet, MAEST and the mood heads by the MTG / Universitat Pompeu Fabra (Essentia), CC BY-NC-SA 4.0, non-commercial use. Optional CLAP music model by LAION (checkpoint CC0). Beat tracking: Beat This! by CPJKU (JKU Linz), MIT. Genre tags from MusicBrainz, previews from the Deezer API, optional whole-song pre-learn with yt-dlp. Optional pad game sounds from Surge XT (Surge Synth Team, GPL-3.0), hosted with pedalboard (Spotify, GPL-3.0). Fonts: Space Grotesk (The Space Grotesk Project Authors) and Geist Mono (The Geist Project Authors), SIL Open Font License 1.1. Not affiliated with WLED, Spotify, Deezer or YouTube.</sub>

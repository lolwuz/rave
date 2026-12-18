# Song data

Open **Song data** in the left navigation. With **Learn songs** on, play a named track from the start and let it finish. The base map appears first. Background analysis adds detail as each stage finishes. Replay an older song from the start to fill in missing analysis. RAVE needs the original sound to do this. Seeking interrupts learning, and a live recording needs at least 40 seconds. An incomplete job can be retried on the next play.

**Prepare hooks** adds missing Play Along notes or refreshes an older version of the lead analysis. The button appears for eligible songs with HDemucs installed and **Learn songs** and **Pre-learn whole songs** on. Select a song and let the job finish before playback. RAVE verifies a temporary download against the saved song and preserves the existing drum track, lyrics and timing. **Play Along leads** lists the separate vocal and instrumental notes. The game selects one line for the four pads and can also follow a prominent bass riff during instrumental passages.

**Import audio** analyzes a local file between 3 seconds and 15 minutes long. Each import is identified by its decoded audio, so two versions with the same filename can coexist. Import the file again to reanalyze it. This creates a separate library entry from a player-reported song with the same title.

Choose a song, click or drag on the intensity graph, and pick a measurement or an event type. The cursor moves through the data without seeking the player. A dash means no estimate at that instant. The arrows step through events. Times start at the beginning of the captured audio.

**Import lyrics** accepts a UTF-8 LRC or TXT file up to 1 MB. LRC line timestamps are aligned to the capture. Plain text receives evenly spaced estimated times. The import takes precedence for lyrics and interpretation. The original transcription remains under **Transcription**.

## Local models

For a source installation with the main requirements already installed, run these once from the repository root.

```powershell
python -m pip install -r requirements-song-data.txt
python tools/setup_song_models.py
```

For just the two music models, install `huggingface_hub` and run `python tools/setup_song_models.py --music-only` with the main app requirements installed. Both setup options download optional weights. Analysis uses local files. The song data analysis itself does not send audio or lyrics to a service. RAVE's existing preview, online tag and YouTube pre-learning options have separate network settings.

| Model | Use | When missing |
|---|---|---|
| [CREMA ONNX](https://huggingface.co/thebluescreen/crema-chords-onnx) | Chord quality, root and bass estimates at about 93 ms intervals | Spectral chord templates |
| [MTG-Jamendo instruments](https://essentia.upf.edu/models/classification-heads/mtg_jamendo_instrument/) on Discogs-EffNet | Simultaneous instrument families, with 40 tag scores in JSON | AudioSet or spectral estimates |
| [YAMNet ONNX](https://huggingface.co/audiomagic/yamnet-onnx) | Instrument and voice scores at 0.48 s intervals with overlapping audio | Local AudioSet AST over 8 s windows, then broad spectral cues |
| [Whisper Base](https://huggingface.co/openai/whisper-base) | Estimated sung or spoken words with timestamps | Import LRC or TXT |
| [Multilingual MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) | Compares passages with 14 possible themes | English and Dutch keyword matching |
| TorchAudio HDemucs | Four mono sources at the input rate | Approximate spectral split that can confuse lead instruments with voices |
| Discogs-EffNet and mood heads from RAVE's genre settings | Six-second mood estimates including energy and valence | Relative loudness and brightness proxy |

The installer includes CREMA and YAMNet when their files and notices are present at build time. It excludes Torch, Transformers, the multilingual tokenizer and the optional Essentia models. Use the source setup above to install these. See the [Essentia model terms](https://essentia.upf.edu/models.html) before using or distributing the instrument models. Model files are outside Git.

## What the estimates mean

- Chord events include a root, quality, tones, bass and inversion. CREMA estimates 14 chord qualities on the mix. RAVE smooths rapid changes and checks for nearby pitched notes. A slash chord requires sustained support for another chord tone in the bass. Otherwise the label defaults to root position (inversion zero). Check `bass_confidence` for the strength of the selected bass pitch. The spectral fallback can also show a non-chord bass (−1). It pools staggered notes over 600 ms and stays active for clean, sustained voicings. Fast changes may blend together. Weak or ambiguous frames can leave gaps. Polyphonic pitches are simultaneous candidates from the mix. Dense arrangements can hide notes or produce overtones.
- Instrument events list simultaneous families every 0.48 seconds. Each prediction uses a 2.048-second patch with neighboring predictions for stability. Short appearances can be missed and boundaries are approximate. The percentage is the strongest displayed tag score. The export includes all median-filtered tag scores under `scores` and the smoothed strength of each displayed family under `evidence`. The classifier can confuse synth pads with strings or guitar. Drums include programmed percussion. Bass does not identify a specific bass instrument.
- Keys are estimated over moving windows. A guitar or piano solo needs instrument evidence and a changing lead over multiple frames. Both instrument tags and solo labels are estimates. Drums are classified from attacks and decay in the mix. Swing measures where repeated offbeats fall between beats, with straight eighths near 50% and triplet swing near 67%.
- The detailed arrangement estimates pre-choruses, bridges and outros while keeping the original lighting roles intact. The visualizer and game use these estimates to shape movement and select playable parts.
- Transcription can include speech, misses and invented words. RAVE filters long repetition loops from Whisper, which may also suppress repeated chants. Imported lyrics bypass this filter. Meaning shows possible readings for the opening, middle and closing passages with supporting evidence. Sentiment uses an English and Dutch word list. Confidence values measure model scores or acoustic evidence and are not calibrated accuracy percentages.

## Playing the analysis

All 17 visualizer looks use the same timeline automatically when playback is synchronized to a learned song with matching analysis. The live sound still supplies the timing and dynamics. The selected palette stays in place. Switching looks during a song keeps both sides of the transition on the same phrase. When sync is lost the picture follows live input alone.

The model separates guitar, keys, strings, synth, winds, bass and drums for these effects. Related instruments share a gesture, including piano and organ for keys and saxophone and brass for winds. Chord roots move around the circle of fifths. Some looks also use individual chord tones, chord quality or inversions.

A saved solo lasting at least two seconds with confidence of 0.35 or more gets the strongest focus. A quieter effect follows a moving instrumental phrase when one family stands out, the voice is absent and the backing is audible. These estimates affect the picture only. They never add solo labels or change scores.

| Look | Instrument response | Chords | Lead or solo |
|---|---|---|---|
| Mirage | Guitar ripples the hem and keys add pleats | Roots shift the folds | The middle of the curtain rises |
| Light wall | Separate columns glow for each player | Twelve banks show chord tones | Outer tiles dim around a moving spotlight |
| Undertow | Guitar winds the coil and keys send rings through it | Harmony rotates the tunnel | The inner current veers toward the lead |
| Marble | Strings widen the brush and keys press the nib | Roots move the whirlpools | The brush draws a thicker, curved stroke |
| Glitch | Instruments pull alternating slices apart | Chord tones pick out bright rows | Slices align around the lead waveform |
| Moiré | Players shift the two layers of fabric | Harmony separates the lenses | One rib rises above the others |
| Spectral | Families light different registers | Chord tones lift two banks of reeds | A narrow group of reeds follows the melody |
| Culture | Keys help split cells and strings expand them | Roots turn the colony | Nuclei gather around the lead |
| Phase | Guitar and keys excite different oscillators | Harmony changes their relative phase | The ellipse opens and tilts |
| Scatter | Guitar and keys cut different sizes of teeth | Roots turn the fracture | Glass opens along the melodic seam |
| Recursion | Players reshape the fractal boundary | The chord shifts the Julia constant | The view dives into the pattern |
| Kaleido | Guitar and keys counter-rotate the mirrors | Major and minor change the symmetry | The inner facets pivot |
| Afterimage | Guitar adds ripples and strings widen the ribbon | Chords twist the silk | The folds narrow into a raised line |
| Swarm | Each melodic family lifts a bank of particles | Harmony changes the banks’ angles | The banks gather around a shared curve |
| Mercury | Guitar cuts ripples and keys shift the wake | Harmony moves the reflected light | A glint follows the central channel |
| Horizon | Mirrored beam pairs follow the players | Twelve beams light up by chord tone | Beams converge on the soloist |
| Bassline | The low part drives the ribbon while guitar and synth twist the strands | Inversions and extensions change the spread and twist | A second line answers the bass |

Choose **Visualizer › Bassline** or press **B** with the picture focused. The ribbon bends at the current note. Its recent pitch history travels outwards, so you can see short runs, sustained notes and rests. The song palette stays in place. Chord changes and inversions bend the strands, the voice gets a separate line, and drum hits drive pulses and sparks. The live low end fills in without a match. Auto may select Bassline when a section has a busy bass part.

**Play › Pad game › Background** lets you choose any of the 17 looks. **Mode default** uses Bassline for Bass, Harmony, Vocals, Director and Band, and Light wall for the other modes. **Follow visualizer** uses your regular selection, including Auto. With the game running, select a look in the visualizer or press **←** or **→** to change the saved game background without interrupting your run. Your regular look stays separate.

**Play › Pad game** offers five difficulties from Beginner to Expert. Start with **Bass** on Easy or Normal. Use the four keys **D F J K** in the visualizer or bank A pads **1–4**. Release a long note at the end of its tail. With **Teach riffs** on, listen to the first occurrence of a repeating phrase, join the guide on the second and take over as it fades. Turn teaching off to score the full part. **Let RAVE play** demonstrates the chart without saving a score.

| Mode | What to play |
|---|---|
| Bass | Follow the recorded bass pitch and rhythm. A gap is a rest. Holds and successful runs brighten the ribbon. |
| Play Along | Follow a sung hook or instrumental riff. Existing maps combine pitch tracking and overlapping notes where available. New HDemucs studies also save separate vocal and instrumental pitches in `melody`, even when stem audio is discarded. |
| Harmony | Improvise on four chord tones. Beginner and Easy score roots. Higher levels add pairs and Expert can ask for three simultaneous keys. |
| Vocals | Follow the lead during estimated vocal passages. The chart can include backing instruments and excludes songs with very little detected singing. No microphone or lyric recognition is involved. |
| Director | Watch for the next part beside the lanes. The chart changes between lead, drums and bass at section or phrase boundaries. |
| Band | Bank A or **D F J K** plays bass. Bank B or **1 2 3 4** plays drums. Both players get a shared ×2 bonus while each has a run of ten or more. Two players remains the competitive mode. |

The five new modes use completed Song Data. RAVE checks that the saved analysis matches the learned recording and loads it in the background. Captures that start partway through a song retain their time offset. Without a reliable part, a guided mode offers free play. The game synthesizes pad sounds. It cannot remove an instrument from your music player's audio.

**Practice** can loop a section, a nearby recognized riff, a chorus, the busiest eight seconds or a cluster of misses. These controls need a player that supports seeking. Practice, autoplay and two-player rounds do not update best scores.

For read-only regression checks, run `python tools/check_performance.py`. Add `--play --jitter` and one or more eight-character map IDs to simulate all new modes and human timing variation. Add `--out build/results.csv` for per-song statistics. The test uses recorded measurements without sending MIDI, changing volume or playing audio. The tests measure playability and timing, not musical transcription accuracy.

Run `python tools/check_hook_audio.py --pairs` to compare Play Along notes with cached audio previews. The tool reports where the **first sample** of each matched preview falls on the player's clock. It skips two seconds of analyzer warm-up when matching, subtracts that interval from the match position and adds the map's capture offset once. A preview may begin before a partial capture.

Run `python tools/check_along_timing.py --per-song` for attack timing and fingering checks. Add `--contains "Adult DVD"` to select matching titles. The tool compares each cue with rises in its pitch or second harmonic in the recording. A nearby rise can belong to a different instrument. The check cannot measure display or speaker delay.

## Reanalyzing a learned library

Run `python tools/reanalyze_library.py` from the source directory to count the learned maps. Add `--apply` to download and analyze matching recordings. The tool uses the saved YouTube IDs first. For missing or unavailable IDs it may send the saved artist and title to YouTube search. It compares audio onsets with the map at multiple points, trims the recording to the captured timeline and skips uncertain matches. The downloader's 14-minute limit still applies. No audio files are kept.

The batch saves completed analyses alongside their original maps and keeps the first replaced analysis in `%APPDATA%\WLEDAudio\reanalysis\previous`. Existing song maps and imported lyrics stay in place. The progress report is `%APPDATA%\WLEDAudio\reanalysis\results.csv`. The report and backups are separate from the song library and can contain private titles and previous transcriptions.

Two songs run in parallel by default. With CUDA-enabled PyTorch and TorchAudio installed, `--workers 4 --cuda` enables four jobs and GPU transcription and separation. Downloads are limited to two at a time. Creating an empty file named `pause` in the reanalysis directory lets in-flight jobs finish and pauses the rest. Use `--apply --resume` to continue or retry after interruption. Use `--apply --recover` for a second pass over unmatched items. This can temporarily download longer uploads up to one hour to check a partial capture near the beginning. Current analyses are skipped in either mode.

To replace incomplete maps, run `python tools/reanalyze_library.py --apply --repair` separately. This mode requires a cached preview for the same artist and title and an independent player duration. A candidate must match the preview audio and come within three seconds of the player duration. RAVE can also shorten an overlong capture if at least 90% of adjacent onset measurements repeat and the preview provider confirms the track length.

RAVE stages the new full map and analysis together and backs up the earlier files under `%APPDATA%\WLEDAudio\reanalysis\maps`. Successful replacements also update the timing grid used by the lighting engine. Local imports, songs with retained audio stems and imported lyric files stay untouched. In the results file, **Rebuilt** means a full map replaced the capture. **Saved** means the analysis covers the existing map, which may be shorter than the song. **Unmatched** leaves the original files in place. A video ID for an unmatched entry only identifies a candidate.

## Files and retention

**Export JSON** includes the original song metadata, the 100 Hz measurement arrays, individual beats and bar lines, the time offset, and the new analysis. Each event has start and end times in seconds and a label, plus available confidence and measurement fields. Full instrument scores and topic similarities are in the export. An imported lyric file replaces the displayed lyrics in the export while preserving the Whisper segments.

With HDemucs, RAVE checks vocal levels against the backing every quarter second. It needs half a second of clear voice for a vocal section and at least one second in total for transcription. Lines outside those sections are dropped. Quiet singers and processed vocal samples can be missed, and a lead instrument can leak into the vocal track. YAMNet also checks the isolated accompaniment for instruments it missed in the mix.

When HDemucs finds audible drums, RAVE repeats pitch analysis with the drums removed. It checks the isolated drums and bass, suppressing hits and bass notes where those sources are too faint. The export includes the source method and the original observations under a `mix_` prefix. When the music models replace a track, its earlier observations remain under `previous_chords` or `previous_instruments`. A new complete capture or local import refreshes older analysis without changing imported lyrics.

RAVE stores the song map and its analysis under `%APPDATA%\WLEDAudio\songs`. Files with the same eight-character prefix belong together. The original map stays in `.npz`, detailed events in `.analysis.json`, completion information in `.ready.json`, and imported lyrics in `.lyrics.json`.

**Keep FLAC stems** is off by default. Enable it before a live play or local import to save vocals, bass, drums and other accompaniment as four 24-bit mono FLAC files. These contain recognizable audio, including any other sound picked up during recording. **Open folder** selects the vocal file. All four use the same gain to avoid clipping. The export records that gain and the original per-second levels in dBFS. YouTube pre-learning retains only analysis. Replay the song live with stem saving enabled to collect audio. Turning saving off leaves existing files in place.

**Settings → Song learning → Forget all** removes the learned maps, derived data, imported lyrics and retained stems. Original files, exports, preview cache and lighting themes are separate.

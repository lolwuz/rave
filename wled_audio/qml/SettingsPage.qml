// Settings: song recognition, behaviour, what RAVE has learned.
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

PageView {
    id: page
    title: "Settings"

    SettingGroup {
        title: "Song recognition"
        SwitchCard { glyph: "robot"; title: "AI genre model"; content: "Runs locally on this PC"; key: "use_ai" }
        SwitchCard {
            glyph: "color"; title: "Colours from the album cover"
            content: "A song's lights take the colours of its cover art, unless you picked colours for it yourself. Covers without colour keep the style's palette"
            key: "cover_colours"
        }
        SwitchCard {
            glyph: "headphone"; title: "Pre-listen to song previews"
            content: "New songs: RAVE analyses the official 30 s preview (Deezer) right away for style, tempo and colours, and plays that part in sync when it comes up"
            key: "prelisten"
        }
        SwitchCard {
            glyph: "download"; title: "Pre-learn whole songs (YouTube)"
            content: "New songs: RAVE fetches the album version from YouTube Music, learns all of it in ~10 s and deletes the audio, so the first play is already in sync. Checked against the official preview. Uses yt-dlp; downloading is against YouTube's terms, so it's off by default"
            key: "prelearn_full"
        }
        SwitchCard {
            glyph: "globe"; title: "Look up genres online"
            content: "Asks MusicBrainz (and Deezer as backup) what the artist plays. Only artist and title are sent, once per artist, then cached"
            key: "online_genres"
        }
        SettingCard {
            glyph: "download"; title: "Genre model"; content: L.st_model
            ProgressBar { visible: L.st_dl_bar; from: 0; to: 100; value: L.st_dl_value; implicitWidth: 140 }
            AppButton {
                visible: L.st_dl_show
                primary: true; glyph: "download"
                text: L.st_dl_text
                enabled: L.st_dl_enabled
                onClicked: backend.downloadModel()
            }
            KeyCombo { key: "genre_model"; options: K.models; implicitWidth: 320 }
        }
    }

    SettingGroup {
        title: "Behaviour"
        SettingCard {
            glyph: "pause"; title: "When there is no sound"; content: "What the strip does during silence"
            KeyCombo { key: "silence"; options: K.silence; implicitWidth: 220 }
        }
        SettingCard {
            glyph: "power"; title: "Start with Windows"; content: "RAVE starts quietly in the system tray when you sign in"
            Caption { text: L.st_autostart ? "On" : "Off"; color: Theme.text2 }
            Switch { checked: L.st_autostart; onToggled: backend.setAutostart(checked) }
        }
        SwitchCard {
            glyph: "minimize"; title: "Close to the tray"
            content: "The window's close button keeps the lights running in the tray; quit from the tray icon's menu"
            key: "close_to_tray"
        }
    }

    SettingGroup {
        title: "Song learning"
        SwitchCard {
            glyph: "education"; title: "Learn songs"
            content: "First play: RAVE studies the song. Next plays: style known instantly and the show runs ahead of time, exactly on beats and drops"
            key: "learn_songs"
        }
        SliderCard {
            glyph: "sync"; title: "Light timing"
            content: "0 = automatic lag compensation. + = lights later (slow speakers), - = even earlier"
            key: "sync_ms"; lo: -150; hi: 300; scale: 1; fmt: "sms"
        }
        SettingCard {
            glyph: "library"; title: "Learned songs"; content: L.st_learned
            AppButton {
                glyph: "delete"; text: "Forget all"
                onClicked: {
                    var n = backend.learnedCount()
                    ApplicationWindow.window.confirm("Forget all learned songs?",
                        n + " learned song" + (n !== 1 ? "s" : "") + " will be studied again the next time they play.",
                        function() { backend.forgetLearned() })
                }
            }
        }
    }

    SettingGroup {
        title: "Song themes"
        SettingCard {
            glyph: "library"; title: "Remembered songs"; content: L.st_themes
            AppButton {
                glyph: "delete"; text: "Forget all"
                onClicked: ApplicationWindow.window.confirm("Forget all song themes?",
                    backend.themeCount() + " songs will get a freshly designed show next time they play.",
                    function() { backend.forgetThemes() })
            }
        }
    }

    SettingGroup {
        title: "About"
        SettingCard { glyph: "info"; title: "RAVE"; content: L.st_about }
    }
}

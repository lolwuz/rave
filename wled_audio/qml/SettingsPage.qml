// Settings: song recognition (on this PC, and what uses the internet), learning, behaviour.
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

PageView {
    id: page
    title: "Settings"

    SettingGroup {
        title: "Song recognition on this PC"
        SwitchCard { glyph: "robot"; title: "AI genre model"; content: "Recognises the style; runs on this PC"; key: "use_ai" }
        SettingCard {
            glyph: "download"; title: "Genre model"; content: L.st_model
            ProgressBar { visible: L.st_dl_bar; from: 0; to: 100; value: L.st_dl_value; implicitWidth: 140; Accessible.name: "Download" }
            AppButton {
                visible: L.st_dl_show
                primary: true; glyph: "download"
                text: L.st_dl_text
                enabled: L.st_dl_enabled
                onClicked: backend.downloadModel()
            }
            KeyCombo { key: "genre_model"; options: K.models; implicitWidth: 320 }
        }
        SwitchCard {
            glyph: "color"; title: "Colours from the album cover"; content: "A song's lights take the colours of its cover"
            info: "Not when you picked colours for the song yourself. Covers without colour keep the style's palette. The cover comes from Windows' media controls, so nothing is sent anywhere."
            key: "cover_colours"
        }
    }

    // everything here sends something to another service: off-switches in one place
    SettingGroup {
        title: "Song recognition that uses the internet"
        SwitchCard {
            glyph: "headphone"; title: "Pre-listen to song previews"; content: "New songs: in sync from the start, from the 30 s preview"
            info: "RAVE fetches the official 30-second preview from Deezer and analyses it right away for style, tempo and colours, then plays that part of the song in sync when it comes up. Only artist and title are sent."
            key: "prelisten"
        }
        SwitchCard {
            glyph: "download"; title: "Pre-learn whole songs (YouTube)"; content: "Learn new songs and prepare missing Play Along hooks"
            info: "RAVE uses yt-dlp to fetch a recording and deletes the audio after analysis. Play Along can also fetch an older song once to add missing vocal and instrumental hooks. The recording must match its saved map. Downloading is against YouTube's terms, so this is off by default."
            key: "prelearn_full"
        }
        SwitchCard {
            glyph: "globe"; title: "Look up genres online"; content: "Asks MusicBrainz what the artist plays"
            info: "Deezer is the backup. Only artist and title are sent, once per artist, and the answer is kept."
            key: "online_genres"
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
            Caption { text: L.st_autostart ? "On" : "Off"; Accessible.ignored: true }
            Switch { checked: L.st_autostart; onToggled: backend.setAutostart(checked); Accessible.name: "Start with Windows" }
        }
        SwitchCard {
            glyph: "minimize"; title: "Close to the tray"
            content: "The close button keeps the lights running in the tray"
            info: "Quit RAVE from the tray icon's menu."
            key: "close_to_tray"
        }
    }

    SettingGroup {
        title: "Song learning"
        SwitchCard {
            glyph: "education"; title: "Learn songs"
            content: "Remember the beats and drops, and recognise returning songs by sound"
            info: "RAVE saves a map, musical estimates and any recognized words on this PC. Browse these in Song data. RAVE matches the sound to the map, even if the player gives no title or the wrong one. Live audio still drives the effects and takes over the beat if the timing slips."
            key: "learn_songs"
        }
        SliderCard {
            glyph: "sync"; title: "Light timing"
            content: "0 = automatic. + = lights later, − = earlier"
            info: "RAVE already makes up for its own delay. Move this to + when the speakers are slow (Bluetooth, a TV), to − when the lights still come late."
            key: "sync_ms"; lo: -150; hi: 300; scale: 1; fmt: "sms"
        }
        SettingCard {
            glyph: "library"; title: "Learned songs"; content: L.st_learned
            AppButton {
                glyph: "delete"; text: "Forget all"
                onClicked: {
                    var n = backend.learnedCount()
                    ApplicationWindow.window.confirm("Forget all learned songs?",
                        "This removes " + n + " saved song map" + (n !== 1 ? "s" : "") +
                        " and their analysis, imported lyrics and saved audio stems. Original files stay on your PC.",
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
        SwitchCard {
            visible: K.packaged
            glyph: "sync"; title: "Automatically check for updates"
            content: "Check GitHub at startup and daily while RAVE is running. You choose when to update."
            key: "check_updates"
        }
        SettingCard {
            visible: K.packaged
            glyph: "download"; title: "App updates"; content: L.update_status
            AppButton {
                enabled: !L.update_busy
                primary: L.update_version !== ""
                text: primary ? "Update and restart" : "Check for updates"
                onClicked: primary ? ApplicationWindow.window.askUpdate() : backend.checkUpdates()
            }
        }
    }
}

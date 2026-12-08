// Pad game: start it, choose how it is played, set its timing and sounds, practise a part of
// a song, and see every learned song with its best scores.
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

PageView {
    title: "Pad game"
    spacing: 14

    Card {
        title: "Play"
        Body { text: L.g_status; wrapMode: Text.WordWrap; Layout.fillWidth: true }
        RowLayout {
            spacing: 10
            Segmented { options: K.gameModes; current: L.g_mode; onPicked: function(key) { game.setMode(key) } }
            Segmented { options: K.diffs; current: L.g_diff; onPicked: function(key) { game.setDiff(key) } }
            Item { Layout.fillWidth: true }
            AppButton {
                primary: true
                text: L.g_on ? "Stop" : "Start"
                implicitWidth: 110
                onClicked: game.toggle()
            }
        }
        RowLayout {
            spacing: 10
            Body { text: "You play" }
            Segmented { options: K.parts; current: L.g_part; onPicked: function(key) { game.setPart(key) } }
            Caption { text: L.g_part_text; wrapMode: Text.WordWrap; Layout.fillWidth: true }
        }
        Body { text: K.gameHow[L.g_mode] || ""; wrapMode: Text.WordWrap; Layout.fillWidth: true }
        Caption { text: K.gameRules; wrapMode: Text.WordWrap; Layout.fillWidth: true; color: Theme.text2 }
    }

    Card {
        title: "Timing"
        RowLayout {
            spacing: 10
            Body {
                text: "If the notes reach the line before or after you hear them, move this until they land on the sound. The timing check does it for you: tap any pad on the beat, 16 times."
                wrapMode: Text.WordWrap
                Layout.fillWidth: true
            }
            Body {
                text: Theme.fmt("sms", offset.value)
                horizontalAlignment: Text.AlignRight
                Layout.preferredWidth: 64
            }
            AppSlider {
                id: offset
                from: -250; to: 250; stepSize: 1
                Layout.preferredWidth: 220
                value: Math.round(S.game_offset_ms)
                onMoved: S.game_offset_ms = value
            }
            AppButton { text: L.g_calib ? "Stop the check" : "Timing check"; onClicked: game.calibrate() }
        }
        RowLayout {
            spacing: 10
            Body { text: "Follow my playing" }
            Switch {
                checked: !!S.game_auto_offset
                onToggled: S.game_auto_offset = checked
                ToolTip.visible: hovered
                ToolTip.text: "Early or late every time is the sound's delay, not you: the timing follows it slowly"
                ToolTip.delay: 500
            }
            Item { Layout.fillWidth: true }
        }
    }

    Card {
        title: "Sound"
        Body {
            text: "A hit plays its note: the tune's own note where RAVE knows it, a drum for a drum hit. A pad with no note under it is a dull thud. Auto picks the instrument that fits the song (guitar for rock, synth for electronic, bass for hip-hop, keys for the rest) and plays drum hits as drums."
            wrapMode: Text.WordWrap
            Layout.fillWidth: true
        }
        RowLayout {
            spacing: 10
            Body { text: "The pads play" }
            KeyCombo { key: "game_sound"; options: K.sounds; fallback: 1; implicitWidth: 130 }
            Body { text: "Volume"; Layout.leftMargin: 18 }
            AppSlider {
                from: 0; to: 100; stepSize: 1
                Layout.preferredWidth: 180
                value: S.game_sound_vol
                onMoved: S.game_sound_vol = value
            }
            Item { Layout.fillWidth: true }
        }
        // Surge XT: its patches play the notes
        RowLayout {
            spacing: 10
            Body { text: "Surge XT plays the notes" }
            Switch {
                checked: !!S.game_surge
                onToggled: S.game_surge = checked
                ToolTip.visible: hovered
                ToolTip.text: "With the free Surge XT synth installed, its patches play the notes: real-sounding drums, guitar, keys and bass. RAVE renders them before they are played, so the timing stays the same"
                ToolTip.delay: 500
            }
            Caption { text: L.g_surge_note; elide: Text.ElideRight; Layout.fillWidth: true }
        }
        RowLayout {
            spacing: 10
            Body { text: "Patch for" }
            ComboBox {
                implicitWidth: 150
                model: K.patchSounds
                currentIndex: L.g_patch_index
                enabled: L.g_patch_usable
                onActivated: function(index) { game.setPatchSound(index) }
            }
            Body { text: L.g_patch_name; elide: Text.ElideRight; Layout.fillWidth: true }
            AppButton { text: "Change…"; enabled: L.g_patch_usable; onClicked: game.pickPatch() }
            AppButton { text: "Default"; enabled: L.g_patch_own; onClicked: game.resetPatch() }
        }
        RowLayout {
            spacing: 10
            Body { text: "The music dips when you miss" }
            Switch {
                checked: !!S.game_duck
                onToggled: S.game_duck = checked
                ToolTip.visible: hovered
                ToolTip.text: "A missed note turns the music player down in Windows' volume mixer (only that program), two in a row nearly all the way; your next hits bring it back. One player only"
                ToolTip.delay: 500
            }
            Caption { text: L.g_duck_note; elide: Text.ElideRight; Layout.fillWidth: true }
        }
    }

    Card {
        title: "Practice"
        RowLayout {
            spacing: 10
            Body { text: L.g_loop_text; wrapMode: Text.WordWrap; Layout.fillWidth: true }
            AppButton { text: L.g_looping ? "Stop looping" : "Loop this part"; onClicked: game.practice() }
        }
        RowLayout {
            spacing: 10
            Body { text: "Let RAVE play" }
            Switch {
                checked: !!S.game_autoplay
                onToggled: S.game_autoplay = checked
                ToolTip.visible: hovered
                ToolTip.text: "RAVE hits every note itself, on time, with the sounds and the lights: hear and see how a song goes before you play it. No best score while it plays"
                ToolTip.delay: 500
            }
            Item { Layout.fillWidth: true }
        }
    }

    Card {
        title: "Songs RAVE knows"
        Caption { text: L.g_songs_note }
        // header
        RowLayout {
            Layout.fillWidth: true
            Layout.leftMargin: 12
            Layout.rightMargin: 24
            spacing: 0
            Caption { text: "Song"; color: Theme.text2; Layout.fillWidth: true }
            Caption { text: "Length"; color: Theme.text2; horizontalAlignment: Text.AlignRight; Layout.preferredWidth: 70 }
            Repeater {
                model: K.diffs
                delegate: Caption {
                    required property var modelData
                    text: modelData.text
                    color: Theme.text2
                    horizontalAlignment: Text.AlignRight
                    Layout.preferredWidth: 130
                }
            }
        }
        Rectangle { Layout.fillWidth: true; implicitHeight: 1; color: Theme.line }
        ListView {
            id: songs
            Layout.fillWidth: true
            Layout.preferredHeight: 340
            clip: true
            model: L.g_songs
            boundsBehavior: Flickable.StopAtBounds
            ScrollBar.vertical: ScrollBar { }
            delegate: Rectangle {
                id: row
                required property int index
                required property var modelData
                width: songs.width - 12
                height: 34
                radius: 4
                color: index % 2 ? Theme.ink(0.025) : "transparent"
                RowLayout {
                    anchors { fill: parent; leftMargin: 12; rightMargin: 12 }
                    spacing: 0
                    Body { text: row.modelData[0]; elide: Text.ElideRight; Layout.fillWidth: true }
                    Num { text: row.modelData[1]; horizontalAlignment: Text.AlignRight; Layout.preferredWidth: 70 }
                    Num { text: row.modelData[2]; horizontalAlignment: Text.AlignRight; Layout.preferredWidth: 130 }
                    Num { text: row.modelData[3]; horizontalAlignment: Text.AlignRight; Layout.preferredWidth: 130 }
                    Num { text: row.modelData[4]; horizontalAlignment: Text.AlignRight; Layout.preferredWidth: 130 }
                }
            }
        }
    }
}

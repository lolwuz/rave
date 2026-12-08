// Play › Pad game: start it, choose how it is played, set its timing and sounds, practise a part of
// a song, and see every learned song with its best scores.
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

PageView {
    spacing: 14

    Card {
        title: "Play"
        Body { text: L.g_status; wrapMode: Text.WordWrap; Layout.fillWidth: true }
        RowLayout {
            spacing: 10
            Segmented { label: "Game mode"; options: K.gameModes; current: L.g_mode; onPicked: function(key) { game.setMode(key) } }
            Segmented { label: "Difficulty"; options: K.diffs; current: L.g_diff; onPicked: function(key) { game.setDiff(key) } }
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
            Segmented { label: "You play"; options: K.parts; current: L.g_part; onPicked: function(key) { game.setPart(key) } }
            Caption { text: L.g_part_text; wrapMode: Text.WordWrap; Layout.fillWidth: true }
        }
        MoreText { text: K.gameHow[L.g_mode] || ""; more: K.gameRules; topic: "the rules" }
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
            Switch {
                text: "Let RAVE play"
                checked: !!S.game_autoplay
                onToggled: S.game_autoplay = checked
                Accessible.description: ToolTip.text
                ToolTip.visible: hovered || visualFocus
                ToolTip.text: "RAVE hits every note itself, on time, with the sounds and the lights: hear and see how a song goes before you play it. No best score while it plays"
                ToolTip.delay: 500
            }
            Item { Layout.fillWidth: true }
        }
    }

    Fold {
        title: "Timing"
        boxed: true
        keys: ["game_offset_ms", "game_auto_offset"]
        MoreText {
            text: "Notes early or late? Move this until they land on the sound, or run the timing check."
            more: "The timing check: tap any pad on the beat of the playing song, 16 times. The delay is set to the middle of your taps. Early or late every time is the sound's delay, not you: Follow my playing adjusts it slowly while you play."
            topic: "timing"
        }
        RowLayout {
            spacing: 10
            AppSlider {
                id: offset
                label: "Game timing"
                valueText: Theme.fmt("sms", value)
                from: -250; to: 250; stepSize: 1
                Layout.preferredWidth: 260
                value: Math.round(S.game_offset_ms)
                onMoved: S.game_offset_ms = value
            }
            Body { text: Theme.fmt("sms", offset.value); Layout.preferredWidth: 64; Accessible.ignored: true }
            AppButton { text: L.g_calib ? "Stop the check" : "Timing check"; onClicked: game.calibrate() }
            Item { Layout.fillWidth: true }
            Switch { text: "Follow my playing"; checked: !!S.game_auto_offset; onToggled: S.game_auto_offset = checked }
        }
    }

    Fold {
        title: "Sound"
        boxed: true
        keys: ["game_sound", "game_sound_vol", "game_surge", "game_duck"]
        MoreText {
            text: "A hit plays its note: the tune's own note, or a drum for a drum hit."
            more: "A pad with no note under it is a dull thud. Auto picks the instrument that fits the song (guitar for rock, synth for electronic, bass for hip-hop, keys for the rest) and plays drum hits as drums."
            topic: "the sound"
        }
        RowLayout {
            spacing: 10
            Body { text: "The pads play" }
            KeyCombo { key: "game_sound"; options: K.sounds; fallback: 1; implicitWidth: 130; label: "The pads play" }
            Body { text: "Volume"; Layout.leftMargin: 18 }
            AppSlider {
                label: "Volume"
                valueText: Math.round(value) + "%"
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
            Switch {
                text: "Surge XT plays the notes"
                checked: !!S.game_surge
                onToggled: S.game_surge = checked
                Accessible.description: ToolTip.text
                ToolTip.visible: hovered || visualFocus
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
                Accessible.name: "Patch for"
            }
            Body { text: L.g_patch_name; elide: Text.ElideRight; Layout.fillWidth: true }
            AppButton { text: "Change…"; enabled: L.g_patch_usable; onClicked: game.pickPatch() }
            AppButton { text: "Default"; enabled: L.g_patch_own; onClicked: game.resetPatch() }
        }
        RowLayout {
            spacing: 10
            Switch {
                text: "The music dips when you miss"
                checked: !!S.game_duck
                onToggled: S.game_duck = checked
                Accessible.description: ToolTip.text
                ToolTip.visible: hovered || visualFocus
                ToolTip.text: "A missed note turns the music player down in Windows' volume mixer (only that program), two in a row nearly all the way; your next hits bring it back. One player only"
                ToolTip.delay: 500
            }
            Caption { text: L.g_duck_note; elide: Text.ElideRight; Layout.fillWidth: true }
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

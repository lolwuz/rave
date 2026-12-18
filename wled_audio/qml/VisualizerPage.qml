// Visualizer: the GPU picture of the light show, its looks, the display for fullscreen, HDR.
// The picture is its own Direct3D window (visualizer.py), embedded here.
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Item {
    id: root
    // the picture takes the keys when the page opens; F11 also works from the controls
    onVisibleChanged: if (visible) focusLater.restart()
    Component.onCompleted: focusLater.restart()
    Timer { id: focusLater; interval: 150; onTriggered: if (root.visible) vis.focus() }
    Shortcut { sequence: "F11"; enabled: root.visible; onActivated: vis.toggle_fullscreen() }

    ColumnLayout {
        anchors { fill: parent; leftMargin: 36; rightMargin: 36; topMargin: 24; bottomMargin: 28 }
        spacing: 10

        RowLayout {
            spacing: 16
            Head { text: L.g_on ? "Game background" : "Visualizer" }
            Caption {
                text: L.v_info
                color: Theme.text2
                elide: Text.ElideLeft
                horizontalAlignment: Text.AlignRight
                Layout.fillWidth: true
                Layout.alignment: Qt.AlignBottom
                Layout.bottomMargin: 6
            }
            AppButton {
                glyph: "game"
                text: L.g_on ? "Stop game" : "Play pads"
                tip: "Choose a mode in Play › Pad game. Play Along follows the melody on pads 1 – 4 or D F J K and lets you improvise between notes. G starts and stops the game in fullscreen."
                onClicked: vis.toggle_game()
            }
            AppButton {
                primary: true; glyph: "fullscreen"
                text: L.v_fs ? "Exit fullscreen" : "Fullscreen"
                enabled: !L.v_failed
                onClicked: vis.toggle_fullscreen()
            }
        }
        Segmented {
            label: L.g_on ? "Pad game background" : "Look"
            options: L.g_on ? K.gameLooks : K.looks
            current: L.g_on ? S.game_look : S.vis_look
            tips: ({
                "mode": "Use Light wall or Bassline based on the game mode",
                "follow": "Use the regular visualizer, including Auto when enabled",
                "stage": "An aurora carries the melody across a lake",
                "wall": "A wraparound room of LED tiles with 16 patterns",
                "tunnel": "Ride a strand of melody through a spiralling current",
                "liquid": "The tune paints a metallic stroke through swirling pigment",
                "curtain": "Snares tear the melody into sliding, mirrored strips",
                "floor": "Notes bend the ridges where waves of light overlap",
                "eq": "The lead lights up a bank of 24 curved bars and their echoes",
                "hive": "Notes spread through a translucent colony of cells",
                "scope": "A single loop opens into a luminous knot as the music fills out",
                "burst": "Notes bend the fault lines and drums scatter the fragments",
                "arena": "Follow the tune along the ridges of a shifting fractal  (−)",
                "prism": "Notes turn the mirrors as the bass opens the glass  (=)",
                "afterimage": "One bright line carries the melody as the other layers fall away  (I)",
                "nebula": "The tune braids a stream of particles and the bass scatters them  (N)",
                "ferrofluid": "Fly towards a rising light across liquid chrome  (R)",
                "horizon": "Sweep through banks of light above a reflective concert floor  (H)",
                "bass": "Ride the bassline as it bends with each note. Live low frequencies fill in on new songs  (B)"
            })
            wrap: true
            Layout.fillWidth: true
            Layout.maximumWidth: implicitWidth
            onPicked: function(key) {
                vis.pick_look(key)
                if (L.g_on) vis.focus()
            }
        }
        Flow {
            Layout.fillWidth: true
            spacing: 10
            KeyCombo {
                options: K.walls
                value: S.vis_wall
                width: 190
                popup.popupType: Popup.Window          // (an in-window popup would sit behind the picture)
                onChosen: function(key) { vis.set_wall(key) }
                label: "What the light wall plays"
                Accessible.description: ToolTip.text
                ToolTip.visible: (hovered || visualFocus) && !popup.visible
                ToolTip.text: "What the light wall plays. The show: every pattern and the strip's own history, one flowing into the next with the song. Or one pattern only"
                ToolTip.delay: 500
            }
            ComboBox {
                width: 290
                model: L.v_displays
                currentIndex: L.v_display_index
                popup.popupType: Popup.Window
                onActivated: function(index) { vis.pick_display(index) }
                Accessible.name: "Fullscreen display"
                ToolTip.visible: (hovered || visualFocus) && !popup.visible
                ToolTip.text: "Where fullscreen opens"
                ToolTip.delay: 500
            }
            Switch {
                text: "Auto"
                checked: !!S.vis_auto && (!L.g_on || S.game_look === "follow")
                onToggled: vis.set_auto(checked)
                Accessible.description: ToolTip.text
                ToolTip.visible: hovered || visualFocus
                ToolTip.text: L.g_on ? "Follow the visualizer and turn on automatic look changes for each song section"
                                     : "Bring back each song’s verse and chorus looks, build in place and switch on the drop"
                ToolTip.delay: 500
            }
            Switch {
                text: "Titles"
                checked: !!S.vis_titles
                onToggled: S.vis_titles = checked
                Accessible.description: ToolTip.text
                ToolTip.visible: hovered || visualFocus
                ToolTip.text: "Show the song title in fullscreen when a song starts"
                ToolTip.delay: 500
            }
            Switch {
                text: "Song map"
                checked: !!S.vis_song_map
                onToggled: S.vis_song_map = checked
                Accessible.description: ToolTip.text
                ToolTip.visible: hovered || visualFocus
                ToolTip.text: "Show a compact timeline and playhead over the visualizer for learned songs, including in fullscreen (M)"
                ToolTip.delay: 500
            }
            Switch {
                text: "HDR"
                checked: !!S.vis_hdr
                onToggled: S.vis_hdr = checked
                Accessible.description: ToolTip.text
                ToolTip.visible: hovered || visualFocus
                ToolTip.text: "Brighter-than-white lamps and flashes on displays with HDR turned on"
                ToolTip.delay: 500
            }
            Switch {
                text: "HDR10+"
                enabled: !!S.vis_hdr
                checked: !!S.vis_hdr10plus
                onToggled: S.vis_hdr10plus = checked
                Accessible.description: ToolTip.text
                ToolTip.visible: hovered || visualFocus
                ToolTip.text: "Try HDR10+ Gaming in fullscreen on supported NVIDIA HDMI displays. Other HDR displays keep regular HDR."
                ToolTip.delay: 500
            }
            Switch {
                text: "Full detail"
                checked: !!S.vis_full_detail
                onToggled: S.vis_full_detail = checked
                Accessible.description: ToolTip.text
                ToolTip.visible: hovered || visualFocus
                ToolTip.text: "Render particles, trails and surfaces at display resolution up to 4K. Turn off to reduce GPU load."
                ToolTip.delay: 500
            }
        }

        Rectangle {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumHeight: 192
            radius: 8
            color: Theme.cardFill
            border.width: 1
            border.color: Theme.cardEdge
            WindowContainer {
                anchors { fill: parent; margins: 6 }
                visible: !L.v_failed
                window: vis.window
            }
            ColumnLayout {
                visible: L.v_failed
                anchors.centerIn: parent
                width: parent.width - 80
                spacing: 6
                Head { text: "The visualizer can't run here"; font.pixelSize: Theme.fs(20); Layout.alignment: Qt.AlignHCenter }
                Body {
                    text: L.v_fail_text
                    wrapMode: Text.WordWrap
                    horizontalAlignment: Text.AlignHCenter
                    Layout.fillWidth: true
                }
            }
        }
        Caption {
            text: L.g_on ? "D F J K to play  ·  ← → to change background  ·  G to stop  ·  F11 for fullscreen  ·  Esc to leave"
                         : "F11 or double-click for fullscreen  ·  Esc to leave  ·  ← → or 1–9, 0, −, =, I, N, R, H, B for looks  ·  W for wall patterns  ·  A for Auto  ·  M for song map"
            elide: Text.ElideRight
            Layout.fillWidth: true
        }
    }
}

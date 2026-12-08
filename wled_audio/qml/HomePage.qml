// Now playing: what RAVE hears and what the lights do with it.
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import Rave

PageView {
    fill: true
    spacing: 14

    // ---- header: style, song, tempo
    Card {
        spacing: 10
        RowLayout {
            spacing: 16
            Badge { }
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 2
                RowLayout {
                    spacing: 8
                    Head { text: L.h_name }
                    Item { implicitWidth: 4 }
                    Pill { text: L.h_scene }
                    Pill { text: L.h_learn; status: L.h_learn_state }
                    Item { Layout.fillWidth: true }
                }
                Caption {
                    id: sub
                    text: L.h_sub
                    elide: Text.ElideRight
                    Layout.fillWidth: true
                    HoverHandler { id: subHover }
                    ToolTip.visible: subHover.hovered && sub.truncated
                    ToolTip.text: L.h_sub
                    ToolTip.delay: 500
                }
            }
            ColumnLayout {
                spacing: 2
                Head { text: L.h_bpm; Layout.alignment: Qt.AlignRight }
                Row {                               // the beat in the bar: one lamp per beat
                    spacing: 6
                    Accessible.ignored: true
                    Layout.alignment: Qt.AlignRight
                    Layout.topMargin: 2
                    Layout.bottomMargin: 2
                    Repeater {
                        model: 4
                        delegate: Led {
                            required property int index
                            width: 8
                            height: 8
                            on: L.h_bar === index
                        }
                    }
                }
                Caption { text: L.h_sec; color: Theme.text2; Layout.alignment: Qt.AlignRight }
            }
        }
        Rectangle {
            Layout.fillWidth: true
            Layout.topMargin: 4
            implicitHeight: 1
            gradient: Gradient {
                orientation: Gradient.Horizontal
                GradientStop { position: 0; color: Qt.rgba(0.5, 0.5, 0.5, 0.22) }
                GradientStop { position: 0.7; color: Qt.rgba(0.5, 0.5, 0.5, 0.12) }
                GradientStop { position: 1; color: Qt.rgba(0.5, 0.5, 0.5, 0) }
            }
        }
        RowLayout {
            spacing: 14
            // what drives the show; Style and Effect each bring their own list
            Segmented {
                visible: L.h_music
                label: "What drives the show"
                options: K.modes
                tips: K.modeHints
                current: S.mode
                onPicked: function(key) { S.mode = key }
            }
            KeyCombo {
                visible: L.h_music && S.mode === "genre"
                key: "lock_genre"; options: K.genres; label: "Style"
                implicitWidth: 220
            }
            KeyCombo {
                visible: L.h_music && S.mode === "effect"
                key: "lock_effect"; options: K.effects; label: "Effect"
                implicitWidth: 220
            }
            Item { Layout.fillWidth: true; implicitHeight: 36 }
            Body { text: "Brightness" }
            AppSlider {
                label: "Brightness"
                valueText: Math.round(value) + "%"
                from: 5; to: 100; stepSize: 1
                Layout.preferredWidth: 200
                value: Math.round(S.brightness * 100)
                onMoved: S.brightness = value / 100
            }
        }
    }

    Card {
        title: "LED strip"
        spacing: 4
        LedStrip { Layout.fillWidth: true }
    }

    // ---- song map: the learned light show of this song
    Card {
        RowLayout {
            Eyebrow { text: "Song map" }
            Item { Layout.fillWidth: true }
            Num { text: L.h_map; color: Theme.text3 }
        }
        SongMap { Layout.fillWidth: true }
    }

    // ---- now showing + style detection
    RowLayout {
        spacing: 14
        uniformCellSizes: true
        Card {
            title: "Now showing"
            spacing: 6
            Layout.fillHeight: true
            Head { text: L.h_fx; font.pixelSize: Theme.fs(20) }
            Body { text: L.h_fx_desc; wrapMode: Text.WordWrap; Layout.fillWidth: true }
            PaletteBar { Layout.fillWidth: true }
            Caption { text: L.h_pal; wrapMode: Text.WordWrap; Layout.fillWidth: true }
            Caption { text: L.h_theme; visible: text !== ""; wrapMode: Text.WordWrap; Layout.fillWidth: true }
            RowLayout {
                Caption { text: "Intensity" }
                MiniBar { value: L.h_intensity; Layout.fillWidth: true }
            }
            RowLayout {
                spacing: 8
                AppButton {
                    primary: true; glyph: "sync"; text: "Next look"
                    tip: "Replace the effect for this part of the song (remembered)"
                    onClicked: backend.nextLook()
                }
                AppButton {
                    glyph: "color"; text: "New colours"
                    tip: "Pick other colours for this song (remembered)"
                    onClicked: backend.nextPalette()
                }
                AppButton {
                    glyph: "brush"; text: "New theme"
                    tip: "Design a completely new show for this song (remembered)"
                    onClicked: backend.newTheme()
                }
                Item { Layout.fillWidth: true }
            }
            Caption { text: L.h_foot; elide: Text.ElideRight; Layout.fillWidth: true }
            Item { Layout.fillHeight: true }
        }
        Card {
            title: "Style detection"
            spacing: 6
            Layout.fillHeight: true
            Repeater {
                model: 5
                delegate: RowLayout {
                    id: row
                    required property int index
                    readonly property var s: index < L.h_scores.length ? L.h_scores[index] : null
                    spacing: 12
                    Body {
                        text: row.s ? row.s.name : ""
                        opacity: row.index === 0 ? 1 : 0.6      // only the leading style is in full contrast
                        elide: Text.ElideRight
                        Layout.preferredWidth: 170
                    }
                    MiniBar {
                        value: row.s ? row.s.v : 0
                        muted: row.index > 0
                        opacity: row.s ? 1 : 0
                        Layout.fillWidth: true
                    }
                    Num {
                        text: row.s ? row.s.pct : ""
                        opacity: 0.5
                        horizontalAlignment: Text.AlignRight
                        Layout.preferredWidth: 34
                    }
                }
            }
            Caption { text: L.h_mood; wrapMode: Text.WordWrap; Layout.fillWidth: true }
            Caption { text: L.h_tags; wrapMode: Text.WordWrap; Layout.fillWidth: true }
            Item { Layout.fillHeight: true }
        }
    }

    // ---- spectrum (bottom of the page, takes the spare height)
    Card {
        spacing: 6
        Layout.fillHeight: true
        Layout.minimumHeight: 220
        RowLayout {
            Eyebrow { text: "Spectrum" }
            Item { Layout.fillWidth: true }
            Num { text: L.h_levels; color: Theme.text3 }
        }
        Spectrum { Layout.fillWidth: true; Layout.fillHeight: true }
    }
}
